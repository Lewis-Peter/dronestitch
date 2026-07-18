package com.dronestitch.stitching

import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import androidx.annotation.StringRes
import com.dronestitch.R
import com.dronestitch.image.ImageLoader
import com.dronestitch.ml.*
import com.dronestitch.performance.PerformanceMonitor
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.opencv.android.Utils
import org.opencv.calib3d.Calib3d
import org.opencv.core.*

private const val TAG = "StitchingPipeline"

enum class StitchingMode {
    /** SuperPoint (NPU) + FLANN matching — fast */
    FAST,
    /** SuperPoint (NPU) + LightGlue ONNX (CPU) matching — higher quality */
    QUALITY,
    /** Full rotation pipeline with spherical projection + multiband blending */
    SPHERICAL,
    /** Semantic-aware: detection + constrained matching + smart seam + rotation pipeline */
    SEMANTIC,
}

/**
 * Ablation experiment configuration — toggle individual pipeline modules on/off.
 * All defaults = full pipeline (no ablation).
 */
data class AblationConfig(
    /** Use EXIF-based flight path analysis for sparse matching (off = brute force O(n²)) */
    val useFlightPathOptimization: Boolean = true,
    /** Gain/exposure compensation before blending */
    val useGainCompensation: Boolean = true,
    /** Multi-band blending via Laplacian pyramids (off = distance-weighted average) */
    val useMultibandBlending: Boolean = true,
    /** Auto-calibrate FOV from homographies (off = fixed 82° default) */
    val useFovCalibration: Boolean = true,
    /** IRLS robust rotation averaging (off = simple BFS propagation) */
    val useRobustRotationAveraging: Boolean = true,
    /** Loop closure detection and correction */
    val useLoopClosure: Boolean = true,
    /** Levenberg-Marquardt bundle adjustment */
    val useBundleAdjustment: Boolean = true,
    /** Semantic scene analysis: detection + sky/ground + view angle */
    val useSemanticAnalysis: Boolean = true,
    /** Semantic-constrained matching (requires useSemanticAnalysis) */
    val useSemanticMatching: Boolean = true,
)

sealed class StitchingProgress {
    data class Loading(val current: Int, val total: Int) : StitchingProgress()
    data class Extracting(val current: Int, val total: Int, val inferenceMs: Long) : StitchingProgress()
    data class Analyzing(
        val current: Int,
        val total: Int,
        val viewAngle: ViewAngle,
        val detections: List<com.dronestitch.ml.Detection> = emptyList(),
        val skyPercent: Int = 0,
        val groundPercent: Int = 0,
    ) : StitchingProgress()
    data class Matching(val current: Int, val total: Int) : StitchingProgress()
    data class Stitching(@StringRes val messageRes: Int) : StitchingProgress()
    data class Complete(val result: StitchingResult) : StitchingProgress()
    data class Error(@StringRes val messageRes: Int, val formatArgs: List<Any> = emptyList()) : StitchingProgress()
}

data class StitchingResult(
    val panorama: Bitmap,
    val numImages: Int,
    val totalTimeMs: Long,
    val featureExtractionMs: Long,
    val matchingMs: Long,
    val stitchingMs: Long,
    val totalKeypoints: Int,
    val totalMatches: Int,
    val provider: ExecutionProvider,
    /** True for spherical/semantic pipeline output (equirectangular projection). */
    val isEquirectangular: Boolean = false,
)

class StitchingPipeline(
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

        // --- Phase 3: Pairwise matching ---
        val matchSchedule = if (ablation.useFlightPathOptimization) {
            FlightPathAnalyzer.buildMatchSchedule(exifList)
        } else {
            FlightPathAnalyzer.fullSchedule(n)
        }
        val matchStart = System.nanoTime()
        val pairCount = matchSchedule.pairs.size
        var totalMatches = 0
        val matchData = mutableMapOf<Pair<Int, Int>, MatchInfo>()

        for ((matchIdx, pair) in matchSchedule.pairs.withIndex()) {
            val (i, j) = pair
            if (cancelled) return@flow
            emit(StitchingProgress.Matching(matchIdx + 1, pairCount))

            val result = when (mode) {
                StitchingMode.FAST, StitchingMode.SPHERICAL, StitchingMode.SEMANTIC -> {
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
            }

            if (result.count < 10) continue

            // RANSAC homography
            val pts0List = mutableListOf<Point>()
            val pts1List = mutableListOf<Point>()
            for (k in 0 until result.count) {
                pts0List.add(Point(
                    result.matchedPts0[k * 2].toDouble(),
                    result.matchedPts0[k * 2 + 1].toDouble()
                ))
                pts1List.add(Point(
                    result.matchedPts1[k * 2].toDouble(),
                    result.matchedPts1[k * 2 + 1].toDouble()
                ))
            }
            val pts0Mat = MatOfPoint2f().apply { fromList(pts0List) }
            val pts1Mat = MatOfPoint2f().apply { fromList(pts1List) }

            val mask = Mat()
            val H = Calib3d.findHomography(pts0Mat, pts1Mat, Calib3d.RANSAC, 4.0, mask)
            if (H.empty()) continue

            val inlierCount = Core.countNonZero(mask)
            mask.release()
            if (inlierCount < 10) continue

            totalMatches += inlierCount
            matchData[i to j] = MatchInfo(pts0Mat, pts1Mat, H, inlierCount)
            Log.d(TAG, "Pair ($i,$j): ${result.count} matches → $inlierCount inliers")
        }

        val matchMs = (System.nanoTime() - matchStart) / 1_000_000

        if (matchData.isEmpty()) {
            emit(StitchingProgress.Error(R.string.error_no_matches))
            return@flow
        }

        // --- Phase 4: Stitch using homography chain ---
        emit(StitchingProgress.Stitching(R.string.stitch_computing_panorama))
        val stitchStart = System.nanoTime()

        val panorama = try {
            HomographyStitcher.stitch(bitmaps, matchData, n, ablation)
        } catch (e: Exception) {
            Log.e(TAG, "Stitching failed", e)
            emit(StitchingProgress.Error(R.string.error_stitch_failed, listOf(e.message ?: "")))
            return@flow
        }

        val stitchMs = (System.nanoTime() - stitchStart) / 1_000_000
        val totalMs = (System.nanoTime() - totalStart) / 1_000_000

        val resultBitmap = Bitmap.createBitmap(panorama.cols(), panorama.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(panorama, resultBitmap)
        panorama.release()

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

}
