package com.dronestitch.stitching

import android.util.Log
import org.opencv.calib3d.Calib3d
import org.opencv.core.*

private const val TAG = "RotationEstimator"

/**
 * Decomposes a homography H into a rotation R assuming pure camera rotation (no translation).
 *
 * Theory: H = K * R * K^(-1)  =>  R = K^(-1) * H * K
 *
 * Reference: AutoPano360/autopano/rotation.py decompose_homography_to_rotation()
 */
object RotationEstimator {

    /**
     * Estimate camera intrinsics matrix K from image dimensions and horizontal FOV.
     */
    fun estimateIntrinsics(imageWidth: Int, imageHeight: Int, fovH: Double = 82.0): Mat {
        val fx = imageWidth / (2 * Math.tan(Math.toRadians(fovH) / 2))
        val fy = fx
        val cx = imageWidth / 2.0
        val cy = imageHeight / 2.0

        val K = Mat.eye(3, 3, CvType.CV_64F)
        K.put(0, 0, fx)
        K.put(1, 1, fy)
        K.put(0, 2, cx)
        K.put(1, 2, cy)
        return K
    }

    /**
     * Decompose homography H into rotation R, assuming pure rotation.
     * R = K^(-1) * H * K, then SVD-orthogonalize.
     */
    fun decomposeHomographyToRotation(H: Mat, K: Mat): Mat? {
        return try {
            val Kinv = Mat()
            Core.invert(K, Kinv)

            val temp = Mat()
            Core.gemm(Kinv, H, 1.0, Mat(), 0.0, temp)
            val R = Mat()
            Core.gemm(temp, K, 1.0, Mat(), 0.0, R)

            val orthogonalized = orthogonalizeRotation(R)

            Kinv.release()
            temp.release()
            R.release()

            orthogonalized
        } catch (e: Exception) {
            Log.w(TAG, "Homography decomposition failed: ${e.message}")
            null
        }
    }

    /**
     * SVD orthogonalization to ensure R is a valid rotation matrix.
     * R_ortho = U * V^T, with det(R_ortho) = +1
     */
    fun orthogonalizeRotation(R: Mat): Mat {
        val w = Mat()
        val u = Mat()
        val vt = Mat()
        Core.SVDecomp(R, w, u, vt)

        val result = Mat()
        Core.gemm(u, vt, 1.0, Mat(), 0.0, result)

        // Ensure det(R) = +1 (rotation, not reflection)
        val det = Core.determinant(result)
        if (det < 0) {
            Core.multiply(result, Scalar(-1.0), result)
        }

        w.release()
        u.release()
        vt.release()

        return result
    }

    /**
     * Check how well a homography fits the pure-rotation model.
     * Returns a score in [0, 1]: 1.0 = perfect rotation, lower = translation/parallax present.
     *
     * Method: decompose H → R via K^(-1)*H*K, then check SVD singular value ratio.
     * For a pure rotation matrix, all singular values ≈ 1.0 (ratio ≈ 1.0).
     */
    fun rotationModelFitScore(H: Mat, K: Mat): Double {
        return try {
            val Kinv = Mat()
            Core.invert(K, Kinv)
            val temp = Mat()
            Core.gemm(Kinv, H, 1.0, Mat(), 0.0, temp)
            val R = Mat()
            Core.gemm(temp, K, 1.0, Mat(), 0.0, R)

            val w = Mat()
            val u = Mat()
            val vt = Mat()
            Core.SVDecomp(R, w, u, vt)

            val svData = DoubleArray(3)
            w.get(0, 0, svData)

            Kinv.release(); temp.release(); R.release()
            w.release(); u.release(); vt.release()

            val minSv = svData.minOrNull() ?: return 0.0
            val maxSv = svData.maxOrNull() ?: return 0.0
            if (maxSv < 1e-6) return 0.0
            minSv / maxSv
        } catch (e: Exception) {
            0.0
        }
    }

    /**
     * Compute relative rotations from all matched image pairs.
     * Returns map of (i, j) -> R_ij where R_ij = R_j^T * R_i
     */
    fun computeRelativeRotations(
        matchData: Map<Pair<Int, Int>, MatchInfo>,
        K: Mat,
    ): Map<Pair<Int, Int>, Mat> {
        val result = mutableMapOf<Pair<Int, Int>, Mat>()

        for ((pair, info) in matchData) {
            val (i, j) = pair
            if (i >= j) continue // Only process one direction

            val R = decomposeHomographyToRotation(info.homography, K) ?: continue
            result[i to j] = R

            // Store inverse direction
            val Rt = Mat()
            Core.transpose(R, Rt)
            result[j to i] = Rt
        }

        Log.i(TAG, "Computed ${result.size / 2} relative rotations")
        return result
    }
}

data class MatchInfo(
    val ptsI: MatOfPoint2f,
    val ptsJ: MatOfPoint2f,
    val homography: Mat,
    val inliers: Int,
)
