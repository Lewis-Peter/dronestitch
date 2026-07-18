package com.dronestitch.stitching

import android.graphics.Bitmap
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc


private const val TAG = "HomographyStitcher"

/**
 * Shared homography-based stitching logic used by all pipeline modes.
 *
 * Builds a BFS homography chain from the reference image, warps all images,
 * and blends with either multiband or distance-weighted blending.
 */
object HomographyStitcher {

    /**
     * Stitch images using a homography chain with distance-weighted or multiband blending.
     * Reference image is selected as the one with most connections.
     *
     * @param bitmaps Source images
     * @param matchData Pairwise match info with homographies (H maps FROM i TO j)
     * @param n Total number of images
     * @param ablation Ablation configuration
     * @return Stitched panorama Mat (CV_8UC3)
     */
    fun stitch(
        bitmaps: List<Bitmap>,
        matchData: Map<Pair<Int, Int>, MatchInfo>,
        n: Int,
        ablation: AblationConfig,
    ): Mat {
        // Find reference image (most connections)
        val connectionCount = IntArray(n)
        for ((pair, _) in matchData) {
            connectionCount[pair.first]++
            connectionCount[pair.second]++
        }
        val refIdx = connectionCount.indices.maxByOrNull { connectionCount[it] } ?: 0
        Log.d(TAG, "Reference image: $refIdx (${connectionCount[refIdx]} connections)")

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
                // h maps current → j; invert to get j → current
                val hInv = Mat()
                Core.invert(h, hInv)
                // globalH[current] maps current → ref; compose: j → current → ref
                val globalHj = Mat()
                Core.gemm(globalH[current]!!, hInv, 1.0, Mat(), 0.0, globalHj)
                hInv.release()
                globalH[j] = globalHj
                visited.add(j)
                queue.add(j)
            }
        }

        Log.d(TAG, "BFS result: ${globalH.size}/$n images connected")

        // Convert bitmaps to Mats (RGBA → RGB for OpenCV arithmetic)
        val mats = bitmaps.map { bmp ->
            val rgba = Mat()
            Utils.bitmapToMat(bmp, rgba)
            val rgb = Mat()
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB)
            rgba.release()
            rgb
        }

        // Gain compensation: equalize mean brightness across overlapping images
        if (ablation.useGainCompensation) {
            GainCompensator.compensate(mats, globalH, refIdx)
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

        // Warp all images
        val warpedImages = mutableListOf<Mat>()
        val warpedMasks = mutableListOf<Mat>()

        for ((idx, H) in globalH.entries.sortedBy { it.key }) {
            val finalH = Mat()
            Core.gemm(offset, H, 1.0, Mat(), 0.0, finalH)

            val warped = Mat()
            Imgproc.warpPerspective(
                mats[idx], warped, finalH, Size(outW.toDouble(), outH.toDouble()),
                Imgproc.INTER_LANCZOS4,
            )

            val mask = Mat(mats[idx].rows(), mats[idx].cols(), CvType.CV_8U, Scalar(255.0))
            val warpedMask = Mat()
            Imgproc.warpPerspective(mask, warpedMask, finalH, Size(outW.toDouble(), outH.toDouble()))

            warpedImages.add(warped)
            warpedMasks.add(warpedMask)

            mask.release()
            finalH.release()
        }

        val output = if (ablation.useMultibandBlending) {
            MultibandBlender.blend(warpedImages, warpedMasks)
        } else {
            distanceWeightedBlend(warpedImages, warpedMasks, outW, outH)
        }

        warpedImages.forEach { it.release() }
        warpedMasks.forEach { it.release() }
        mats.forEach { it.release() }
        globalH.values.forEach { it.release() }
        offset.release()

        return output
    }

    /**
     * Find a homography that maps FROM i TO j.
     */
    private fun findPairHomography(
        i: Int,
        j: Int,
        matchData: Map<Pair<Int, Int>, MatchInfo>,
    ): Mat? {
        matchData[i to j]?.let { return it.homography }
        matchData[j to i]?.let {
            val inv = Mat()
            Core.invert(it.homography, inv)
            return inv
        }
        return null
    }

    /**
     * Distance-weighted blending fallback.
     */
    private fun distanceWeightedBlend(
        warpedImages: List<Mat>,
        warpedMasks: List<Mat>,
        outW: Int,
        outH: Int,
    ): Mat {
        val result = Mat.zeros(outH, outW, CvType.CV_32FC3)
        val weightSum = Mat.zeros(outH, outW, CvType.CV_32F)

        for (i in warpedImages.indices) {
            val src = Mat()
            warpedImages[i].convertTo(src, CvType.CV_32F)

            val dist = Mat()
            Imgproc.distanceTransform(warpedMasks[i], dist, Imgproc.DIST_L2, 5)
            Core.normalize(dist, dist, 0.0, 1.0, Core.NORM_MINMAX)

            val channels = mutableListOf<Mat>()
            Core.split(src, channels)
            for (c in channels) {
                Core.multiply(c, dist, c)
            }
            val weightedWarped = Mat()
            Core.merge(channels, weightedWarped)

            Core.add(result, weightedWarped, result)
            Core.add(weightSum, dist, weightSum)

            src.release(); dist.release(); weightedWarped.release()
            channels.forEach { it.release() }
        }

        val weight3 = Mat()
        Core.merge(listOf(weightSum, weightSum, weightSum), weight3)
        Core.add(weight3, Scalar(1e-6, 1e-6, 1e-6), weight3)
        Core.divide(result, weight3, result)

        val output = Mat()
        result.convertTo(output, CvType.CV_8UC3)

        result.release(); weightSum.release(); weight3.release()
        return output
    }
}
