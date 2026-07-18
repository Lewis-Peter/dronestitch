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

private const val TAG = "SemanticStitchingPipeline"

/**
 * Semantic-aware panorama stitching pipeline.
 *
 * Extends the rotation pipeline with:
 * 1. NPU-accelerated object detection for scene understanding
 * 2. Semantic-constrained feature matching (sky-to-sky, ground-to-ground)
 * 3. View angle classification
 *
 * Flow:
 * 1. Load images
 * 2. SuperPoint feature extraction (NPU)
 * 3. Semantic analysis: detection (NPU) + sky/ground classification
 * 4. Semantic-constrained pairwise matching
 * 5. RANSAC homography estimation
 * 6. FOV calibration -> rotation decomposition
 * 7. Global rotation (IRLS) -> loop closure -> bundle adjustment
 * 8. Spherical projection + blending
 */
class SemanticStitchingPipeline(
    private val imageLoader: ImageLoader,
    private val superPoint: SuperPointInference,
    private val postProcessor: SuperPointPostProcessor,
    private val semanticAnalyzer: SemanticAnalyzer,
    private val semanticMatcher: SemanticMatcher,
    private val monitor: PerformanceMonitor,
) {

    @Volatile
    private var cancelled = false

    fun cancel() {
        cancelled = true
    }

    fun stitch(
        imageUris: List<Uri>,
        ablation: AblationConfig = AblationConfig(),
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

        // --- Phase 3: Semantic analysis (Detection on NPU + sky/ground heuristic) ---
        val allSemantics = mutableListOf<ImageSemantics>()
        if (ablation.useSemanticAnalysis) {
            for (i in bitmaps.indices) {
                if (cancelled) return@flow
                val timer = monitor.startTimer("semantic_analysis")
                val semantics = semanticAnalyzer.analyze(bitmaps[i])
                timer.stop()

                allSemantics.add(semantics)
                emit(StitchingProgress.Analyzing(
                    current = i + 1,
                    total = n,
                    viewAngle = semantics.viewAngle,
                    detections = semantics.detections,
                    skyPercent = (semantics.skyFraction * 100).toInt(),
                    groundPercent = (semantics.groundFraction * 100).toInt(),
                ))
                Log.d(TAG, "Image ${i + 1}: ${semantics.sceneDescription}")
            }
        }

        // --- Phase 4: Pairwise matching ---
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

            // Use semantic matching or fallback to FLANN
            val matchedPts0: FloatArray
            val matchedPts1: FloatArray
            val matchCount: Int

            if (ablation.useSemanticAnalysis && ablation.useSemanticMatching && allSemantics.isNotEmpty()) {
                val timer = monitor.startTimer("semantic_match")
                val semanticResult = semanticMatcher.match(
                    kd0 = allFeatures[i],
                    kd1 = allFeatures[j],
                    semantics0 = allSemantics[i],
                    semantics1 = allSemantics[j],
                    imgW0 = bitmaps[i].width,
                    imgH0 = bitmaps[i].height,
                    imgW1 = bitmaps[j].width,
                    imgH1 = bitmaps[j].height,
                )
                timer.stop()
                matchedPts0 = semanticResult.matchedPts0
                matchedPts1 = semanticResult.matchedPts1
                matchCount = semanticResult.count
            } else {
                val timer = monitor.startTimer("flann_match")
                val result = semanticMatcher.baseMatcher.match(allFeatures[i], allFeatures[j])
                timer.stop()
                matchedPts0 = result.matchedPts0
                matchedPts1 = result.matchedPts1
                matchCount = result.count
            }

            if (matchCount < 10) continue

            // Build point lists for RANSAC
            val pts0List = mutableListOf<Point>()
            val pts1List = mutableListOf<Point>()
            for (k in 0 until matchCount) {
                pts0List.add(Point(
                    matchedPts0[k * 2].toDouble(),
                    matchedPts0[k * 2 + 1].toDouble(),
                ))
                pts1List.add(Point(
                    matchedPts1[k * 2].toDouble(),
                    matchedPts1[k * 2 + 1].toDouble(),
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

        // --- Phase 5: Rotation pipeline ---
        emit(StitchingProgress.Stitching(R.string.stitch_calibrating_fov))
        val stitchStart = System.nanoTime()

        val imageWidth = bitmaps[0].width
        val imageHeight = bitmaps[0].height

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
        Log.i(TAG, "Rotation model fit: avg=${"%.3f".format(avgScore)}")

        if (avgScore < 0.7) {
            Log.w(TAG, "Rotation model poor, falling back to homography stitching")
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

        emit(StitchingProgress.Stitching(R.string.stitch_estimating_rotations))
        val timer6 = monitor.startTimer("rotation_estimation")
        val relativeRotations = RotationEstimator.computeRelativeRotations(matchInfos, K)
        timer6.stop()

        if (relativeRotations.isEmpty()) {
            emit(StitchingProgress.Error(R.string.error_rotation_failed))
            K.release()
            return@flow
        }

        val adjacency = GraphUtils.buildAdjacency(inlierCounts)
        val order = GraphUtils.findStitchingOrder(adjacency)

        if (order.size < 2) {
            emit(StitchingProgress.Error(R.string.error_insufficient_connected))
            K.release()
            return@flow
        }

        emit(StitchingProgress.Stitching(R.string.stitch_computing_global_rotations))
        val timer8 = monitor.startTimer("rotation_averaging")
        var globalRotations = if (ablation.useRobustRotationAveraging) {
            RotationAverager.robustRotationAveraging(
                relativeRotations = relativeRotations,
                order = order,
                adjacency = adjacency,
            )
        } else {
            RotationAverager.computeGlobalRotations(
                relativeRotations = relativeRotations,
                order = order,
                adjacency = adjacency,
            )
        }
        timer8.stop()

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

        // Gain compensation
        if (ablation.useGainCompensation) {
            val mats = bitmaps.map { bmp ->
                val mat = org.opencv.core.Mat()
                org.opencv.android.Utils.bitmapToMat(bmp, mat)
                mat
            }
            GainCompensator.compensate(mats, globalRotations, globalRotations.keys.first())
            for ((i, mat) in mats.withIndex()) {
                org.opencv.android.Utils.matToBitmap(mat, bitmaps[i])
                mat.release()
            }
        }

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
                isEquirectangular = true,
            )
        ))
    }

    private fun cropToContent(panorama: Mat, mask: Mat): Mat {
        val nonZero = Mat()
        Core.findNonZero(mask, nonZero)

        if (nonZero.empty()) {
            nonZero.release()
            return panorama.clone()
        }

        val rect = Imgproc.boundingRect(nonZero)
        nonZero.release()

        val margin = 2
        val x = (rect.x - margin).coerceAtLeast(0)
        val y = (rect.y - margin).coerceAtLeast(0)
        val w = (rect.width + 2 * margin).coerceAtMost(panorama.cols() - x)
        val h = (rect.height + 2 * margin).coerceAtMost(panorama.rows() - y)

        return panorama.submat(y, y + h, x, x + w).clone()
    }
}
