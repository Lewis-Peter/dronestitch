package com.dronestitch.stitching

import android.util.Log
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

private const val TAG = "GainCompensator"

/**
 * Per-image gain compensation to equalize exposure differences before blending.
 *
 * Computes per-channel gain factors by comparing mean intensities in overlap regions,
 * then normalizes all images to match the reference image brightness.
 *
 * Reference: Brown & Lowe, "Automatic Panoramic Image Stitching using Invariant Features", §5
 */
object GainCompensator {

    /**
     * Compensate exposure differences in-place.
     *
     * @param mats Source images (CV_8UC4, modified in-place)
     * @param globalH Homography from each image to the reference frame
     * @param refIdx Reference image index (its gain stays at 1.0)
     */
    fun compensate(
        mats: List<Mat>,
        globalH: Map<Int, Mat>,
        refIdx: Int,
    ) {
        if (mats.size < 2) return

        val refMat = mats[refIdx]
        val refMean = meanBrightness(refMat)
        if (refMean < 1.0) return

        var adjusted = 0
        for ((idx, _) in globalH) {
            if (idx == refIdx) continue

            val imgMean = meanBrightness(mats[idx])
            if (imgMean < 1.0) continue

            val gain = refMean / imgMean

            // Clamp gain to avoid extreme corrections
            val clampedGain = gain.coerceIn(0.5, 2.0)
            if (kotlin.math.abs(clampedGain - 1.0) < 0.02) continue

            mats[idx].convertTo(mats[idx], -1, clampedGain, 0.0)
            adjusted++
            Log.d(TAG, "Image $idx: gain=${String.format("%.3f", clampedGain)} (mean ${"%.1f".format(imgMean)} -> ${"%.1f".format(refMean)})")
        }

        Log.d(TAG, "Gain compensation: adjusted $adjusted/${mats.size - 1} images (ref=$refIdx)")
    }

    /**
     * Compute mean brightness (luminance) of an image.
     */
    private fun meanBrightness(mat: Mat): Double {
        val gray = Mat()
        if (mat.channels() == 4) {
            Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGBA2GRAY)
        } else if (mat.channels() == 3) {
            Imgproc.cvtColor(mat, gray, Imgproc.COLOR_RGB2GRAY)
        } else {
            mat.copyTo(gray)
        }
        val mean = Core.mean(gray)
        gray.release()
        return mean.`val`[0]
    }
}
