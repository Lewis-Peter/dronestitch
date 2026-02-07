package com.dronestitch.stitching

import android.util.Log
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

private const val TAG = "MultibandBlender"

/**
 * Multi-band blending using Laplacian pyramids for seamless image fusion.
 *
 * 1. Build Laplacian pyramid for each source image
 * 2. Build Gaussian pyramid for each weight mask (from distance transform)
 * 3. Blend each pyramid level using the weight pyramids
 * 4. Collapse the blended pyramid to get the final result
 *
 * Reference: AutoPano360/autopano/blending.py blend_multiband()
 */
object MultibandBlender {

    /**
     * Blend multiple warped images using multi-band blending.
     *
     * @param images List of warped images (same size, CV_8UC3 or CV_32FC3)
     * @param masks List of valid-region masks (CV_8U, 0 or 255)
     * @param numBands Number of pyramid levels (default 5)
     * @return Blended result image (CV_8UC3)
     */
    fun blend(
        images: List<Mat>,
        masks: List<Mat>,
        numBands: Int = 5,
    ): Mat {
        if (images.isEmpty()) return Mat()
        if (images.size == 1) return images[0].clone()

        val outH = images[0].rows()
        val outW = images[0].cols()

        // Ensure dimensions are multiples of 2^numBands
        val pad = 1 shl numBands
        val targetH = ((outH + pad - 1) / pad) * pad
        val targetW = ((outW + pad - 1) / pad) * pad

        val resizedImages = if (targetH != outH || targetW != outW) {
            images.map { img ->
                val resized = Mat()
                Imgproc.resize(img, resized, Size(targetW.toDouble(), targetH.toDouble()))
                resized
            }
        } else {
            images
        }

        val resizedMasks = if (targetH != outH || targetW != outW) {
            masks.map { m ->
                val resized = Mat()
                Imgproc.resize(m, resized, Size(targetW.toDouble(), targetH.toDouble()))
                resized
            }
        } else {
            masks
        }

        // Build pyramids for each image
        val allLaplacians = mutableListOf<List<Mat>>()
        val allWeightPyramids = mutableListOf<List<Mat>>()

        // Compute transition width from image dimensions
        val transitionWidth = maxOf(50, minOf(outW, outH) * 3 / 100)

        for (i in resizedImages.indices) {
            val imgF = Mat()
            resizedImages[i].convertTo(imgF, CvType.CV_32FC3)
            allLaplacians.add(buildLaplacianPyramid(imgF, numBands))
            imgF.release()

            // Weight from distance transform
            val dist = Mat()
            Imgproc.distanceTransform(resizedMasks[i], dist, Imgproc.DIST_L2, 5)

            // Normalize weight to [0, 1]
            val weight = Mat()
            Core.divide(dist, Scalar(transitionWidth.toDouble()), weight)
            Core.min(weight, Scalar(1.0), weight)
            dist.release()

            allWeightPyramids.add(buildGaussianPyramid(weight, numBands))
            weight.release()
        }

        // Blend at each pyramid level
        val blendedPyramid = mutableListOf<Mat>()

        for (level in 0 until numBands) {
            val blended = Mat.zeros(
                allLaplacians[0][level].rows(),
                allLaplacians[0][level].cols(),
                CvType.CV_32FC3
            )
            val wSum = Mat.zeros(
                blended.rows(),
                blended.cols(),
                CvType.CV_32F
            )

            for (i in resizedImages.indices) {
                val lap = allLaplacians[i][level]
                val w = allWeightPyramids[i][level]

                // Weighted accumulation: blended += lap * w
                val channels = mutableListOf<Mat>()
                Core.split(lap, channels)
                for (ch in channels) {
                    Core.multiply(ch, w, ch)
                }
                val weighted = Mat()
                Core.merge(channels, weighted)

                Core.add(blended, weighted, blended)
                Core.add(wSum, w, wSum)

                weighted.release()
                channels.forEach { it.release() }
            }

            // Normalize by weight sum
            Core.add(wSum, Scalar(1e-6), wSum)
            val wSum3Channels = listOf(wSum, wSum, wSum)
            val wSum3 = Mat()
            Core.merge(wSum3Channels, wSum3)
            Core.divide(blended, wSum3, blended)
            wSum3.release()
            wSum.release()

            blendedPyramid.add(blended)
        }

        // Collapse pyramid
        var result = blendedPyramid.last()
        for (i in numBands - 2 downTo 0) {
            val upsampled = Mat()
            Imgproc.pyrUp(result, upsampled, Size(
                blendedPyramid[i].cols().toDouble(),
                blendedPyramid[i].rows().toDouble()
            ))
            Core.add(upsampled, blendedPyramid[i], result)
            upsampled.release()
            if (i < numBands - 2) blendedPyramid[i].release()
        }

        // Resize back if needed
        if (targetH != outH || targetW != outW) {
            val finalResult = Mat()
            Imgproc.resize(result, finalResult, Size(outW.toDouble(), outH.toDouble()))
            result.release()
            result = finalResult
        }

        // Convert to 8-bit
        val output = Mat()
        result.convertTo(output, CvType.CV_8UC3)
        result.release()

        // Cleanup pyramids
        allLaplacians.forEach { pyr -> pyr.forEach { it.release() } }
        allWeightPyramids.forEach { pyr -> pyr.forEach { it.release() } }
        if (targetH != outH || targetW != outW) {
            resizedImages.forEach { it.release() }
            resizedMasks.forEach { it.release() }
        }

        return output
    }

    /**
     * Build a Laplacian pyramid from a float image.
     */
    private fun buildLaplacianPyramid(img: Mat, levels: Int): List<Mat> {
        val pyramid = mutableListOf<Mat>()
        var current = img.clone()

        for (i in 0 until levels - 1) {
            val down = Mat()
            Imgproc.pyrDown(current, down)

            val up = Mat()
            Imgproc.pyrUp(down, up, Size(current.cols().toDouble(), current.rows().toDouble()))

            val laplacian = Mat()
            Core.subtract(current, up, laplacian)
            pyramid.add(laplacian)

            up.release()
            current.release()
            current = down
        }

        pyramid.add(current) // Coarsest level is just the Gaussian
        return pyramid
    }

    /**
     * Build a Gaussian pyramid from a single-channel float image.
     */
    private fun buildGaussianPyramid(img: Mat, levels: Int): List<Mat> {
        val pyramid = mutableListOf<Mat>()
        var current = img.clone()
        pyramid.add(current)

        for (i in 0 until levels - 1) {
            val down = Mat()
            Imgproc.pyrDown(current, down)
            pyramid.add(down)
            current = down
        }

        return pyramid
    }
}
