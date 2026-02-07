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
import org.opencv.imgproc.Imgproc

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
)

private data class PairMatchData(
    val pts0: MatOfPoint2f,
    val pts1: MatOfPoint2f,
    val homography: Mat,
    val inliers: Int,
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

        // --- Phase 3: Pairwise matching (flight-path optimized) ---
        val matchSchedule = FlightPathAnalyzer.buildMatchSchedule(exifList)
        val matchStart = System.nanoTime()
        val pairCount = matchSchedule.pairs.size
        var totalMatches = 0
        val matchData = mutableMapOf<Pair<Int, Int>, PairMatchData>()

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
            matchData[i to j] = PairMatchData(pts0Mat, pts1Mat, H, inlierCount)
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
            stitchWithHomographies(bitmaps, matchData, n)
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

    /**
     * Stitch images using a homography chain with distance-weighted blending.
     * Reference image is selected as the one with most connections.
     */
    private fun stitchWithHomographies(
        bitmaps: List<Bitmap>,
        matchData: Map<Pair<Int, Int>, PairMatchData>,
        n: Int,
    ): Mat {
        // Find reference image (most connections)
        val connectionCount = IntArray(n)
        for ((pair, _) in matchData) {
            connectionCount[pair.first]++
            connectionCount[pair.second]++
        }
        val refIdx = connectionCount.indices.maxByOrNull { connectionCount[it] } ?: 0

        // Build homography chain via BFS
        val globalH = mutableMapOf<Int, Mat>()
        globalH[refIdx] = Mat.eye(3, 3, CvType.CV_64F)

        val visited = mutableSetOf(refIdx)
        val queue = ArrayDeque<Int>()
        queue.add(refIdx)

        while (queue.isNotEmpty()) {
            val current = queue.removeFirst()
            for (j in 0 until n) {
                if (j in visited) continue

                val h = findPairHomography(current, j, matchData) ?: continue
                val globalHj = Mat()
                Core.gemm(globalH[current], h, 1.0, Mat(), 0.0, globalHj)
                globalH[j] = globalHj
                visited.add(j)
                queue.add(j)
            }
        }

        // Convert bitmaps to Mats
        val mats = bitmaps.map { bmp ->
            val mat = Mat()
            Utils.bitmapToMat(bmp, mat)
            mat
        }

        // Compute output bounding box
        var minX = 0.0; var minY = 0.0; var maxX = 0.0; var maxY = 0.0

        for ((idx, H) in globalH) {
            val w = mats[idx].cols().toDouble()
            val h = mats[idx].rows().toDouble()
            val corners = MatOfPoint2f(
                Point(0.0, 0.0), Point(w, 0.0), Point(w, h), Point(0.0, h)
            )
            val transformed = MatOfPoint2f()
            Core.perspectiveTransform(corners, transformed, H)

            for (pt in transformed.toArray()) {
                minX = minOf(minX, pt.x)
                minY = minOf(minY, pt.y)
                maxX = maxOf(maxX, pt.x)
                maxY = maxOf(maxY, pt.y)
            }
        }

        val outW = (maxX - minX).toInt().coerceIn(1, 16000)
        val outH = (maxY - minY).toInt().coerceIn(1, 8000)

        val offset = Mat.eye(3, 3, CvType.CV_64F)
        offset.put(0, 2, -minX)
        offset.put(1, 2, -minY)

        // Warp and blend with distance weighting
        val result = Mat.zeros(outH, outW, CvType.CV_32FC3)
        val weightSum = Mat.zeros(outH, outW, CvType.CV_32F)

        for ((idx, H) in globalH) {
            val finalH = Mat()
            Core.gemm(offset, H, 1.0, Mat(), 0.0, finalH)

            val src = Mat()
            mats[idx].convertTo(src, CvType.CV_32FC3)

            val warped = Mat()
            Imgproc.warpPerspective(src, warped, finalH, Size(outW.toDouble(), outH.toDouble()))

            val mask = Mat(mats[idx].rows(), mats[idx].cols(), CvType.CV_8U, Scalar(255.0))
            val warpedMask = Mat()
            Imgproc.warpPerspective(mask, warpedMask, finalH, Size(outW.toDouble(), outH.toDouble()))

            val dist = Mat()
            Imgproc.distanceTransform(warpedMask, dist, Imgproc.DIST_L2, 5)
            Core.normalize(dist, dist, 0.0, 1.0, Core.NORM_MINMAX)

            val channels = mutableListOf<Mat>()
            Core.split(warped, channels)
            for (c in channels) {
                Core.multiply(c, dist, c)
            }
            val weightedWarped = Mat()
            Core.merge(channels, weightedWarped)

            Core.add(result, weightedWarped, result)
            Core.add(weightSum, dist, weightSum)

            src.release(); warped.release(); mask.release(); warpedMask.release()
            dist.release(); weightedWarped.release(); channels.forEach { it.release() }
            finalH.release()
        }

        // Normalize
        val weight3 = Mat()
        Core.merge(listOf(weightSum, weightSum, weightSum), weight3)
        Core.add(weight3, Scalar(1e-6, 1e-6, 1e-6), weight3)
        Core.divide(result, weight3, result)

        val output = Mat()
        result.convertTo(output, CvType.CV_8UC3)

        result.release(); weightSum.release(); weight3.release()
        mats.forEach { it.release() }
        globalH.values.forEach { it.release() }
        offset.release()

        return output
    }

    private fun findPairHomography(
        i: Int,
        j: Int,
        matchData: Map<Pair<Int, Int>, PairMatchData>,
    ): Mat? {
        matchData[i to j]?.let { return it.homography }
        matchData[j to i]?.let {
            val inv = Mat()
            Core.invert(it.homography, inv)
            return inv
        }
        return null
    }
}
