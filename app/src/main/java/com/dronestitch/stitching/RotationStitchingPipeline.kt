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
        outputWidth: Int = 8000,
        outputHeight: Int = 4000,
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
        }

        val featureMs = (System.nanoTime() - featureStart) / 1_000_000

        // --- Phase 3: Pairwise matching + RANSAC (flight-path optimized) ---
        val matchSchedule = FlightPathAnalyzer.buildMatchSchedule(exifList)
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

            // Build point lists for RANSAC
            val pts0List = mutableListOf<Point>()
            val pts1List = mutableListOf<Point>()
            for (k in 0 until result.count) {
                pts0List.add(Point(
                    result.matchedPts0[k * 2].toDouble(),
                    result.matchedPts0[k * 2 + 1].toDouble(),
                ))
                pts1List.add(Point(
                    result.matchedPts1[k * 2].toDouble(),
                    result.matchedPts1[k * 2 + 1].toDouble(),
                ))
            }
            val pts0Mat = MatOfPoint2f().apply { fromList(pts0List) }
            val pts1Mat = MatOfPoint2f().apply { fromList(pts1List) }

            val mask = Mat()
            val H = Calib3d.findHomography(pts0Mat, pts1Mat, Calib3d.RANSAC, 4.0, mask)
            if (H.empty()) {
                mask.release()
                continue
            }

            val inlierCount = Core.countNonZero(mask)
            mask.release()
            if (inlierCount < 10) {
                H.release()
                continue
            }

            totalMatches += inlierCount
            homographies[i to j] = H
            matchInfos[i to j] = MatchInfo(pts0Mat, pts1Mat, H, inlierCount)
            inlierCounts[i to j] = inlierCount
        }

        val matchMs = (System.nanoTime() - matchStart) / 1_000_000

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
        val timer5 = monitor.startTimer("fov_calibration")
        val calibratedFov = FovCalibrator.calibrateFov(
            homographies = homographies.values.toList(),
            imageWidth = imageWidth,
            imageHeight = imageHeight,
        )
        timer5.stop()
        Log.i(TAG, "Calibrated FOV: ${"%.1f".format(calibratedFov)} degrees")

        val K = RotationEstimator.estimateIntrinsics(imageWidth, imageHeight, calibratedFov)

        // Step 6: Decompose homographies to rotations
        emit(StitchingProgress.Stitching(R.string.stitch_estimating_rotations))
        val timer6 = monitor.startTimer("rotation_estimation")
        val relativeRotations = RotationEstimator.computeRelativeRotations(matchInfos, K)
        timer6.stop()

        if (relativeRotations.isEmpty()) {
            emit(StitchingProgress.Error(R.string.error_rotation_failed))
            K.release()
            return@flow
        }

        // Step 7: Build graph and find stitching order
        val adjacency = GraphUtils.buildAdjacency(inlierCounts)
        val order = GraphUtils.findStitchingOrder(adjacency)

        if (order.size < 2) {
            emit(StitchingProgress.Error(R.string.error_insufficient_connected))
            K.release()
            return@flow
        }

        // Step 8: Global rotation estimation (IRLS robust averaging)
        emit(StitchingProgress.Stitching(R.string.stitch_computing_global_rotations))
        val timer8 = monitor.startTimer("rotation_averaging")
        var globalRotations = RotationAverager.robustRotationAveraging(
            relativeRotations = relativeRotations,
            order = order,
            adjacency = adjacency,
        )
        timer8.stop()

        // Step 9: Loop closure detection + correction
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

        // Step 10: Bundle adjustment
        emit(StitchingProgress.Stitching(R.string.stitch_bundle_adjustment))
        val timer10 = monitor.startTimer("bundle_adjustment")
        globalRotations = BundleAdjuster.optimize(
            globalRotations = globalRotations,
            matchData = matchInfos,
            order = order,
            K = K,
        )
        timer10.stop()

        // Step 11: Spherical projection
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

        // Step 12: Multi-band blending (if we have multiple projected images)
        // The SphericalProjector already does distance-weighted blending internally,
        // but if we want higher quality, we could separate projection from blending.
        // For now, the projector output is the final result.

        val stitchMs = (System.nanoTime() - stitchStart) / 1_000_000
        val totalMs = (System.nanoTime() - totalStart) / 1_000_000

        // Crop to valid region
        val croppedPanorama = cropToContent(panoramaMat, maskMat)
        panoramaMat.release()
        maskMat.release()

        val resultBitmap = Bitmap.createBitmap(
            croppedPanorama.cols(), croppedPanorama.rows(), Bitmap.Config.ARGB_8888,
        )
        Utils.matToBitmap(croppedPanorama, resultBitmap)
        croppedPanorama.release()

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
            )
        ))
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
}
