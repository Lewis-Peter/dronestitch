package com.dronestitch.stitching

import android.util.Log
import org.opencv.core.*
import kotlin.math.abs

private const val TAG = "FovCalibrator"

/**
 * Automatic FOV calibration from feature matches.
 *
 * Finds the FOV that minimizes orthogonality error when decomposing
 * homographies into rotation matrices: R = K^(-1) * H * K.
 * For the correct FOV, R should be a valid rotation matrix (R * R^T = I).
 *
 * Reference: AutoPano360/autopano/rotation.py calibrate_fov_from_matches()
 */
object FovCalibrator {

    /**
     * Search for optimal FOV by minimizing orthogonality error.
     *
     * @param homographies List of high-confidence homography matrices
     * @param imageWidth Image width in pixels
     * @param imageHeight Image height in pixels
     * @param fovRange FOV search range in degrees (min, max)
     * @param numSamples Number of coarse search samples
     * @return Optimal FOV estimate in degrees
     */
    fun calibrateFov(
        homographies: List<Mat>,
        imageWidth: Int,
        imageHeight: Int,
        fovRange: Pair<Double, Double> = 50.0 to 120.0,
        numSamples: Int = 15,
    ): Double {
        if (homographies.size < 5) {
            Log.w(TAG, "Insufficient homographies (${homographies.size}), using default FOV=82")
            return 82.0
        }

        val (fovMin, fovMax) = fovRange

        // Coarse search
        var bestFov = 82.0
        var bestError = Double.MAX_VALUE

        val step = (fovMax - fovMin) / (numSamples - 1)
        for (i in 0 until numSamples) {
            val fov = fovMin + i * step
            val error = computeOrthogonalityError(homographies, imageWidth, imageHeight, fov)
            if (error < bestError) {
                bestError = error
                bestFov = fov
            }
        }

        // Fine search around best candidate (golden section style)
        var lo = (bestFov - step).coerceAtLeast(fovMin)
        var hi = (bestFov + step).coerceAtMost(fovMax)

        for (iter in 0 until 20) {
            val mid1 = lo + (hi - lo) * 0.382
            val mid2 = lo + (hi - lo) * 0.618

            val e1 = computeOrthogonalityError(homographies, imageWidth, imageHeight, mid1)
            val e2 = computeOrthogonalityError(homographies, imageWidth, imageHeight, mid2)

            if (e1 < e2) {
                hi = mid2
                if (e1 < bestError) {
                    bestError = e1
                    bestFov = mid1
                }
            } else {
                lo = mid1
                if (e2 < bestError) {
                    bestError = e2
                    bestFov = mid2
                }
            }

            if (hi - lo < 0.5) break
        }

        Log.i(TAG, "FOV calibrated: %.1f degrees (error=%.4f)".format(bestFov, bestError))
        return bestFov
    }

    /**
     * Compute average orthogonality error for a given FOV.
     * Error = ||R * R^T - I||_F + 2 * |det(R) - 1|
     */
    private fun computeOrthogonalityError(
        homographies: List<Mat>,
        width: Int,
        height: Int,
        fov: Double,
    ): Double {
        val K = RotationEstimator.estimateIntrinsics(width, height, fov)
        val Kinv = Mat()
        Core.invert(K, Kinv)

        var totalError = 0.0
        var validCount = 0

        val identity = Mat.eye(3, 3, CvType.CV_64F)

        for (H in homographies) {
            try {
                val temp = Mat()
                Core.gemm(Kinv, H, 1.0, Mat(), 0.0, temp)
                val R = Mat()
                Core.gemm(temp, K, 1.0, Mat(), 0.0, R)

                // R * R^T should be identity
                val Rt = Mat()
                Core.transpose(R, Rt)
                val RRt = Mat()
                Core.gemm(R, Rt, 1.0, Mat(), 0.0, RRt)

                val diff = Mat()
                Core.subtract(RRt, identity, diff)
                val frobError = Core.norm(diff)

                // det(R) should be 1
                val detError = abs(Core.determinant(R) - 1.0)

                totalError += frobError + detError * 2.0
                validCount++

                temp.release()
                R.release()
                Rt.release()
                RRt.release()
                diff.release()
            } catch (_: Exception) {
                continue
            }
        }

        K.release()
        Kinv.release()
        identity.release()

        return if (validCount > 0) totalError / validCount else Double.MAX_VALUE
    }
}
