package com.dronestitch.stitching

import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import com.dronestitch.R
import com.dronestitch.image.ImageLoader
import com.dronestitch.ml.*
import com.dronestitch.performance.PerformanceMonitor
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

private const val TAG = "RotationStitchingPipeline"

/**
 * Full rotation-based panorama stitching pipeline (Phase 2).
 *
 * Flow:
 * 1. Load images
 * 2. SuperPoint feature extraction (NPU)
 * 3. Pairwise matching (FLANN or LightGlue)
 * 4. RANSAC homography estimation
 * 5. FOV auto-calibration
 * 6. Homography → rotation decomposition
 * 7. Graph construction + stitching order
 * 8. Global rotation estimation (IRLS robust averaging)
 * 9. Loop closure detection + correction
 * 10. Bundle adjustment (quaternion LM)
 * 11. Spherical equirectangular projection
 * 12. Multi-band blending
 *
 * Reference: AutoPano360/autopano/ rotation.py, bundle_adjustment.py, blending.py
 */
class RotationStitchingPipeline(
    private val imageLoader: ImageLoader,
    private val superPoint: SuperPointInference,
    private val postProcessor: SuperPointPostProcessor,
    private val flannMatcher: FlannMatcher,
    private val lightGlue: LightGlueInference?,
    private val monitor: PerformanceMonitor,
) {

    @Volatile
    private var cancelled = false

    fun cancel() {
        cancelled = true
    }

    fun stitch(
        imageUris: List<Uri>,
        mode: StitchingMode,
        ablation: AblationConfig = AblationConfig(),
        outputWidth: Int = 4000,
        outputHeight: Int = 2000,
    ): Flow<StitchingProgress> = flow {
        cancelled = false
        val totalStart = System.nanoTime()
        val n = imageUris.size

        if (n < 2) {
            emit(StitchingProgress.Error(R.string.error_min_images))
            return@flow
        }

        // --- Phase 1: Load images + extract EXIF ---
        val bitmaps = mutableListOf<Bitmap>()
        val exifList = mutableListOf<com.dronestitch.image.ImageExifData>()
        for (i in imageUris.indices) {
            if (cancelled) return@flow
            emit(StitchingProgress.Loading(i + 1, n))
            val bmp = imageLoader.loadForStitching(imageUris[i])
            if (bmp == null) {
                emit(StitchingProgress.Error(R.string.error_load_failed, listOf(i + 1)))
                return@flow
            }
            bitmaps.add(bmp)
            exifList.add(imageLoader.exifExtractor.extract(imageUris[i]))
        }

        // --- Phase 2: Feature extraction (SuperPoint on NPU) ---
        val featureStart = System.nanoTime()
        val allFeatures = mutableListOf<KeypointDescriptors>()
        var totalKeypoints = 0
        var baselineInferMs = 0L  // established from first 3 images

        for (i in bitmaps.indices) {
            if (cancelled) return@flow
            val timer = monitor.startTimer("superpoint_inference")
            val raw = superPoint.infer(bitmaps[i])
            val kd = postProcessor.process(raw)
            val inferMs = timer.stop()

            allFeatures.add(kd)
            totalKeypoints += kd.count
            emit(StitchingProgress.Extracting(i + 1, n, inferMs))
            Log.d(TAG, "Image ${i + 1}: ${kd.count} keypoints in ${inferMs}ms")

            // Establish baseline after warm-up (image 3), then detect thermal throttling
            if (i == 2) {
                baselineInferMs = inferMs
            } else if (i > 2 && baselineInferMs > 0 && inferMs > baselineInferMs * 2) {
                // Throttled: latency doubled — brief cooldown to let NPU recover
                Log.w(TAG, "Thermal throttle detected at image ${i + 1}: ${inferMs}ms vs baseline ${baselineInferMs}ms, cooling down")
                kotlinx.coroutines.delay(1500)
            }
        }

        val featureMs = (System.nanoTime() - featureStart) / 1_000_000

        // --- Phase 3: Pairwise matching + RANSAC ---
        val matchSchedule = if (ablation.useFlightPathOptimization) {
            FlightPathAnalyzer.buildMatchSchedule(exifList)
        } else {
            FlightPathAnalyzer.fullSchedule(n)
        }
        val matchStart = System.nanoTime()
        val pairCount = matchSchedule.pairs.size
        var totalMatches = 0

        val homographies = mutableMapOf<Pair<Int, Int>, Mat>()
        val matchInfos = mutableMapOf<Pair<Int, Int>, MatchInfo>()
        val inlierCounts = mutableMapOf<Pair<Int, Int>, Int>()

        for ((matchIdx, pair) in matchSchedule.pairs.withIndex()) {
            val (i, j) = pair
            if (cancelled) return@flow
            emit(StitchingProgress.Matching(matchIdx + 1, pairCount))

            val result = when (mode) {
                StitchingMode.FAST, StitchingMode.SEMANTIC -> {
                    val timer = monitor.startTimer("flann_match")
                    val r = flannMatcher.match(allFeatures[i], allFeatures[j])
                    timer.stop()
                    r
                }
                StitchingMode.QUALITY -> {
                    if (lightGlue != null) {
                        val timer = monitor.startTimer("lightglue_match")
                        val r = lightGlue.match(allFeatures[i], allFeatures[j])
                        timer.stop()
                        r
                    } else {
                        flannMatcher.match(allFeatures[i], allFeatures[j])
                    }
                }
                StitchingMode.SPHERICAL -> {
                    val timer = monitor.startTimer("flann_match")
                    val r = flannMatcher.match(allFeatures[i], allFeatures[j])
                    timer.stop()
                    r
                }
            }

            if (result.count < 10) continue

            val pts0List = (0 until result.count).map {
                Point(result.matchedPts0[it * 2].toDouble(), result.matchedPts0[it * 2 + 1].toDouble())
            }
            val pts1List = (0 until result.count).map {
                Point(result.matchedPts1[it * 2].toDouble(), result.matchedPts1[it * 2 + 1].toDouble())
            }

            val r = ransacInliers(pts0List, pts1List, minInliers = 10) ?: continue

            totalMatches += r.inliers
            homographies[i to j] = r.H
            matchInfos[i to j] = MatchInfo(r.pts0, r.pts1, r.H, r.inliers)
            inlierCounts[i to j] = r.inliers
        }

        val matchMs = (System.nanoTime() - matchStart) / 1_000_000
        Log.i(TAG, "Matching: ${homographies.size}/$pairCount pairs with valid homographies, $totalMatches total inliers")
        Log.d(TAG, "Valid pairs: ${inlierCounts.entries.sortedByDescending { it.value }.joinToString { "(${it.key.first},${it.key.second}):${it.value}" }}")

        if (homographies.isEmpty()) {
            emit(StitchingProgress.Error(R.string.error_no_matches))
            return@flow
        }

        // --- Phase 4: Rotation pipeline ---
        emit(StitchingProgress.Stitching(R.string.stitch_calibrating_fov))
        val stitchStart = System.nanoTime()

        val imageWidth = bitmaps[0].width
        val imageHeight = bitmaps[0].height

        // Step 5: FOV calibration
        val calibratedFov = if (ablation.useFovCalibration) {
            val timer5 = monitor.startTimer("fov_calibration")
            val fov = FovCalibrator.calibrateFov(
                homographies = homographies.values.toList(),
                imageWidth = imageWidth,
                imageHeight = imageHeight,
            )
            timer5.stop()
            Log.i(TAG, "Calibrated FOV: ${"%.1f".format(fov)} degrees")
            fov
        } else {
            val fallback = exifList.firstOrNull()?.estimateFovH(imageWidth)?.toDouble() ?: 82.0
            Log.i(TAG, "Ablation: fixed FOV ${"%.1f".format(fallback)} degrees")
            fallback
        }

        val K = RotationEstimator.estimateIntrinsics(imageWidth, imageHeight, calibratedFov)

        // Check rotation model fitness — fall back to homography if parallax detected
        val rotationScores = homographies.values.map { H ->
            RotationEstimator.rotationModelFitScore(H, K)
        }
        val avgScore = rotationScores.average()
        Log.i(TAG, "Rotation model fit: avg=${"%.3f".format(avgScore)} " +
                "scores=${rotationScores.map { "%.3f".format(it) }}")

        if (avgScore < 0.7) {
            Log.w(TAG, "Rotation model poor (${"%.3f".format(avgScore)}), falling back to homography stitching")
            K.release()

            val panorama = HomographyStitcher.stitch(bitmaps, matchInfos, n, ablation)
            val stitchMs = (System.nanoTime() - stitchStart) / 1_000_000
            val totalMs = (System.nanoTime() - totalStart) / 1_000_000

            val resultBitmap = Bitmap.createBitmap(panorama.cols(), panorama.rows(), Bitmap.Config.ARGB_8888)
            Utils.matToBitmap(panorama, resultBitmap)
            panorama.release()

            emit(StitchingProgress.Complete(StitchingResult(
                panorama = resultBitmap,
                numImages = n,
                totalTimeMs = totalMs,
                featureExtractionMs = featureMs,
                matchingMs = matchMs,
                stitchingMs = stitchMs,
                totalKeypoints = totalKeypoints,
                totalMatches = totalMatches,
                provider = monitor.currentProvider,
                isEquirectangular = false,
            )))
            return@flow
        }

        // Step 6: Decompose homographies to rotations
        // Only use pairs with ≥ 8 inliers for rotation estimation — sparse matches (4-7 inliers)
        // produce noisy relative rotations that cause large projection errors.
        emit(StitchingProgress.Stitching(R.string.stitch_estimating_rotations))
        val timer6 = monitor.startTimer("rotation_estimation")
        val rotationMatchInfos = matchInfos.filter { it.value.inliers >= 8 }
        var relativeRotations = RotationEstimator.computeRelativeRotations(rotationMatchInfos, K)
        timer6.stop()

        if (relativeRotations.isEmpty()) {
            emit(StitchingProgress.Error(R.string.error_rotation_failed))
            K.release()
            return@flow
        }

        // Step 7: Build graph and find stitching order
        var adjacency = GraphUtils.buildAdjacency(inlierCounts)
        var order = GraphUtils.findStitchingOrder(adjacency)

        if (order.size < 2) {
            emit(StitchingProgress.Error(R.string.error_insufficient_connected))
            K.release()
            return@flow
        }

        // Step 7.5: Check rotation graph connectivity — try connecting fragmented components
        val rotComponents = findRotationComponents(relativeRotations)
        if (rotComponents.size > 1) {
            Log.w(TAG, "Rotation graph has ${rotComponents.size} components: ${rotComponents.map { it.size }}, trying to connect")
            emit(StitchingProgress.Matching(pairCount, pairCount))
            var extraPairs = 0

            // Try matching between components to connect them
            for (ci in 0 until rotComponents.size - 1) {
                for (cj in ci + 1 until rotComponents.size) {
                    var found = false
                    for (imgI in rotComponents[ci]) {
                        if (found) break
                        for (imgJ in rotComponents[cj]) {
                            val pair = minOf(imgI, imgJ) to maxOf(imgI, imgJ)
                            if (pair in inlierCounts) continue

                            val result = flannMatcher.match(allFeatures[imgI], allFeatures[imgJ])
                            if (result.count < 8) continue

                            val pts0List = mutableListOf<Point>()
                            val pts1List = mutableListOf<Point>()
                            for (k in 0 until result.count) {
                                pts0List.add(Point(result.matchedPts0[k * 2].toDouble(), result.matchedPts0[k * 2 + 1].toDouble()))
                                pts1List.add(Point(result.matchedPts1[k * 2].toDouble(), result.matchedPts1[k * 2 + 1].toDouble()))
                            }
                            val (mi, mj, H, cnt) = ransacInliers(pts0List, pts1List, minInliers = 8) ?: continue

                            homographies[pair] = H
                            matchInfos[pair] = MatchInfo(mi, mj, H, cnt)
                            inlierCounts[pair] = cnt
                            extraPairs++
                            found = true
                            Log.d(TAG, "Connected component $ci-$cj via pair ($imgI,$imgJ) with $cnt inliers")
                            break
                        }
                    }
                }
            }

            // Also match unconnected images (not in any component) against connected ones
            // Prioritize index-adjacent images (most likely to overlap), then fall back to all connected
            val allRotNodes = rotComponents.flatten().toSet()
            val unconnected = (0 until n).filter { it !in allRotNodes }
            if (unconnected.isNotEmpty()) {
                Log.d(TAG, "${unconnected.size} images not in any rotation component, trying to connect")
                for (uc in unconnected) {
                    // Build candidate list: index neighbors first, then all other connected images
                    val candidates = mutableListOf<Int>()
                    for (delta in listOf(1, 2, 3, -1, -2, -3)) {
                        val ci = uc + delta
                        if (ci in allRotNodes) candidates.add(ci)
                    }
                    for (ci in allRotNodes) {
                        if (ci !in candidates) candidates.add(ci)
                    }

                    for (ci in candidates) {
                        val pair = minOf(uc, ci) to maxOf(uc, ci)
                        if (pair in inlierCounts) continue

                        val result = flannMatcher.match(allFeatures[uc], allFeatures[ci])
                        if (result.count < 4) continue

                        val pts0List = mutableListOf<Point>()
                        val pts1List = mutableListOf<Point>()
                        for (k in 0 until result.count) {
                            pts0List.add(Point(result.matchedPts0[k * 2].toDouble(), result.matchedPts0[k * 2 + 1].toDouble()))
                            pts1List.add(Point(result.matchedPts1[k * 2].toDouble(), result.matchedPts1[k * 2 + 1].toDouble()))
                        }
                        // Use lower minInliers=4 for sparse nadir images
                        val r = ransacInliers(pts0List, pts1List, minInliers = 4) ?: continue

                        homographies[pair] = r.H
                        matchInfos[pair] = MatchInfo(r.pts0, r.pts1, r.H, r.inliers)
                        inlierCounts[pair] = r.inliers
                        extraPairs++
                        Log.d(TAG, "Connected unconnected img $uc via pair ($uc,$ci) with ${r.inliers} inliers")
                        break // One connection per unconnected image is enough
                    }
                }
            }

            if (extraPairs > 0) {
                Log.i(TAG, "Extra matching added $extraPairs pairs, recomputing rotations")
                // Filter to ≥ 8 inliers: nadir leaf pairs (4-7 inliers) stay in matchInfos for BA
                // but are excluded from rotation estimation to avoid propagating noisy rotations.
                val rotMatchInfos = matchInfos.filter { it.value.inliers >= 8 }
                relativeRotations = RotationEstimator.computeRelativeRotations(rotMatchInfos, K)
                adjacency = GraphUtils.buildAdjacency(inlierCounts)
                order = GraphUtils.findStitchingOrder(adjacency)
            }
        }

        // Step 8: Global rotation estimation
        emit(StitchingProgress.Stitching(R.string.stitch_computing_global_rotations))
        val timer8 = monitor.startTimer("rotation_averaging")
        val simpleRotations = RotationAverager.computeGlobalRotations(
            relativeRotations = relativeRotations,
            order = order,
            adjacency = adjacency,
        )
        var globalRotations = if (ablation.useRobustRotationAveraging && simpleRotations.size >= 3) {
            val robust = RotationAverager.robustRotationAveraging(
                relativeRotations = relativeRotations,
                order = order,
                adjacency = adjacency,
            )
            // Fall back to simple BFS if robust averaging lost too many images
            if (robust.size < simpleRotations.size / 2) {
                Log.w(TAG, "Robust averaging reduced ${simpleRotations.size} -> ${robust.size} images, using simple BFS")
                robust.values.forEach { it.release() }
                simpleRotations
            } else {
                simpleRotations.values.forEach { if (it !in robust.values) it.release() }
                robust
            }
        } else {
            simpleRotations
        }
        timer8.stop()
        Log.i(TAG, "Global rotations: ${globalRotations.size} images")

        // Step 9: Loop closure detection + correction
        if (ablation.useLoopClosure) {
            val timer9 = monitor.startTimer("loop_closure")
            val loopClosures = LoopClosureDetector.detectLoopClosures(adjacency, order)
            if (loopClosures.isNotEmpty()) {
                emit(StitchingProgress.Stitching(R.string.stitch_correcting_loop))
                globalRotations = LoopClosureDetector.enforceLoopClosure(
                    globalRotations = globalRotations,
                    relativeRotations = relativeRotations,
                    loopClosures = loopClosures,
                    order = order,
                )
            }
            timer9.stop()
        }

        // Step 10: Bundle adjustment
        if (ablation.useBundleAdjustment) {
            emit(StitchingProgress.Stitching(R.string.stitch_bundle_adjustment))
            val timer10 = monitor.startTimer("bundle_adjustment")
            globalRotations = BundleAdjuster.optimize(
                globalRotations = globalRotations,
                matchData = matchInfos,
                order = order,
                K = K,
            )
            timer10.stop()
        }

        // Step 11: Gain compensation
        if (ablation.useGainCompensation) {
            val mats = bitmaps.map { bmp ->
                val mat = org.opencv.core.Mat()
                Utils.bitmapToMat(bmp, mat)
                mat
            }
            // Use image 0 as reference for gain
            GainCompensator.compensate(mats, globalRotations, globalRotations.keys.first())
            for ((i, mat) in mats.withIndex()) {
                Utils.matToBitmap(mat, bitmaps[i])
                mat.release()
            }
        }

        // Step 12: Spherical projection (with distance-weighted blending)
        emit(StitchingProgress.Stitching(R.string.stitch_projecting_equirect))
        val timer11 = monitor.startTimer("spherical_projection")
        val (panoramaMat, maskMat) = SphericalProjector.projectAndMerge(
            bitmaps = bitmaps,
            globalRotations = globalRotations,
            K = K,
            outputWidth = outputWidth,
            outputHeight = outputHeight,
        )
        timer11.stop()

        val stitchMs = (System.nanoTime() - stitchStart) / 1_000_000
        val totalMs = (System.nanoTime() - totalStart) / 1_000_000
        Log.i(TAG, "Projection done: ${panoramaMat.cols()}x${panoramaMat.rows()}, stitchMs=$stitchMs, totalMs=$totalMs")

        // Crop to valid region
        val croppedPanorama = cropToContent(panoramaMat, maskMat)
        panoramaMat.release()
        maskMat.release()
        Log.i(TAG, "Cropped to ${croppedPanorama.cols()}x${croppedPanorama.rows()}")

        val resultBitmap = Bitmap.createBitmap(
            croppedPanorama.cols(), croppedPanorama.rows(), Bitmap.Config.ARGB_8888,
        )
        Utils.matToBitmap(croppedPanorama, resultBitmap)
        croppedPanorama.release()
        Log.i(TAG, "Result bitmap created")

        // Cleanup
        K.release()
        globalRotations.values.forEach { it.release() }
        relativeRotations.values.forEach { it.release() }

        emit(StitchingProgress.Complete(
            StitchingResult(
                panorama = resultBitmap,
                numImages = n,
                totalTimeMs = totalMs,
                featureExtractionMs = featureMs,
                matchingMs = matchMs,
                stitchingMs = stitchMs,
                totalKeypoints = totalKeypoints,
                totalMatches = totalMatches,
                provider = monitor.currentProvider,
                isEquirectangular = true,
            )
        ))
    }

    /**
     * Find connected components in the rotation graph.
     */
    private fun findRotationComponents(
        relativeRotations: Map<Pair<Int, Int>, Mat>,
    ): List<Set<Int>> {
        val adj = mutableMapOf<Int, MutableSet<Int>>()
        for ((pair, _) in relativeRotations) {
            adj.getOrPut(pair.first) { mutableSetOf() }.add(pair.second)
            adj.getOrPut(pair.second) { mutableSetOf() }.add(pair.first)
        }
        val remaining = adj.keys.toMutableSet()
        val components = mutableListOf<Set<Int>>()
        while (remaining.isNotEmpty()) {
            val start = remaining.first()
            val component = mutableSetOf<Int>()
            val queue = java.util.ArrayDeque<Int>()
            queue.add(start)
            component.add(start)
            while (queue.isNotEmpty()) {
                val cur = queue.poll()
                for (neighbor in adj[cur] ?: emptySet()) {
                    if (neighbor !in component) {
                        component.add(neighbor)
                        queue.add(neighbor)
                    }
                }
            }
            components.add(component)
            remaining.removeAll(component)
        }
        return components.sortedByDescending { it.size }
    }

    /**
     * Crop the panorama to the bounding box of valid (non-black) content.
     */
    private fun cropToContent(panorama: Mat, mask: Mat): Mat {
        // Find bounding rect of non-zero mask region
        val nonZero = Mat()
        Core.findNonZero(mask, nonZero)

        if (nonZero.empty()) {
            nonZero.release()
            return panorama.clone()
        }

        // findNonZero returns Nx1 CV_32SC2, boundingRect accepts this directly
        val rect = Imgproc.boundingRect(nonZero)
        nonZero.release()

        // Add small margin
        val margin = 2
        val x = (rect.x - margin).coerceAtLeast(0)
        val y = (rect.y - margin).coerceAtLeast(0)
        val w = (rect.width + 2 * margin).coerceAtMost(panorama.cols() - x)
        val h = (rect.height + 2 * margin).coerceAtMost(panorama.rows() - y)

        val cropped = panorama.submat(y, y + h, x, x + w).clone()
        return cropped
    }

    /**
     * Run RANSAC homography on a point list and return only the inlier-filtered points.
     * Returns null if too few inliers.
     */
    private data class RansacResult(
        val pts0: MatOfPoint2f,
        val pts1: MatOfPoint2f,
        val H: Mat,
        val inliers: Int,
    )

    private fun ransacInliers(
        pts0List: List<Point>,
        pts1List: List<Point>,
        minInliers: Int = 10,
    ): RansacResult? {
        val pts0Mat = MatOfPoint2f().apply { fromList(pts0List) }
        val pts1Mat = MatOfPoint2f().apply { fromList(pts1List) }
        val mask = Mat()
        val H = Calib3d.findHomography(pts0Mat, pts1Mat, Calib3d.RANSAC, 4.0, mask)
        if (H.empty()) {
            pts0Mat.release(); pts1Mat.release(); mask.release()
            return null
        }
        val inlierCount = Core.countNonZero(mask)
        if (inlierCount < minInliers) {
            pts0Mat.release(); pts1Mat.release(); H.release(); mask.release()
            return null
        }
        val maskData = ByteArray(mask.rows())
        mask.get(0, 0, maskData)
        mask.release(); pts0Mat.release(); pts1Mat.release()

        val inlier0 = mutableListOf<Point>()
        val inlier1 = mutableListOf<Point>()
        for (k in pts0List.indices) {
            if (k < maskData.size && maskData[k] != 0.toByte()) {
                inlier0.add(pts0List[k])
                inlier1.add(pts1List[k])
            }
        }
        val m0 = MatOfPoint2f().apply { fromList(inlier0) }
        val m1 = MatOfPoint2f().apply { fromList(inlier1) }
        return RansacResult(m0, m1, H, inlierCount)
    }
}
