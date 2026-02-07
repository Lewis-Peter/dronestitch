package com.dronestitch.ml

import android.util.Log
import org.opencv.core.CvType
import org.opencv.core.DMatch
import org.opencv.core.Mat
import org.opencv.core.MatOfDMatch
import org.opencv.features2d.FlannBasedMatcher

private const val TAG = "FlannMatcher"

data class MatchResult(
    val matchedPts0: FloatArray, // [N, 2] flattened
    val matchedPts1: FloatArray, // [N, 2] flattened
    val count: Int,
)

/**
 * FLANN-based KDTree matcher with Lowe's ratio test and optional cross-check.
 *
 * Reference: AutoPano360/autopano/coreml_features.py match_flann()
 */
class FlannMatcher(
    private val ratioThreshold: Float = 0.75f,
    private val crossCheck: Boolean = true,
) {

    fun match(kd0: KeypointDescriptors, kd1: KeypointDescriptors): MatchResult {
        if (kd0.count < 2 || kd1.count < 2) {
            return MatchResult(FloatArray(0), FloatArray(0), 0)
        }

        val desc0Mat = toMat(kd0.descriptors, kd0.count, 256)
        val desc1Mat = toMat(kd1.descriptors, kd1.count, 256)

        // FLANN KDTree index
        val indexParams = Mat(1, 1, CvType.CV_32SC1)
        // algorithm=FLANN_INDEX_KDTREE=1, trees=5
        val flann = FlannBasedMatcher.create()

        // KNN match (k=2)
        val knnMatches01 = mutableListOf<MatOfDMatch>()
        try {
            flann.knnMatch(desc0Mat, desc1Mat, knnMatches01, 2)
        } catch (e: Exception) {
            Log.w(TAG, "FLANN knnMatch failed: ${e.message}")
            return MatchResult(FloatArray(0), FloatArray(0), 0)
        }

        // Lowe's ratio test
        val goodMatches = mutableListOf<DMatch>()
        for (matchPair in knnMatches01) {
            val arr = matchPair.toArray()
            if (arr.size == 2 && arr[0].distance < ratioThreshold * arr[1].distance) {
                goodMatches.add(arr[0])
            }
        }

        if (goodMatches.size < 4) {
            return MatchResult(FloatArray(0), FloatArray(0), 0)
        }

        // Optional cross-check
        val verified = if (crossCheck) {
            val knnMatches10 = mutableListOf<MatOfDMatch>()
            try {
                flann.knnMatch(desc1Mat, desc0Mat, knnMatches10, 2)
            } catch (e: Exception) {
                Log.w(TAG, "Reverse FLANN match failed, skipping cross-check")
                goodMatches
            }

            if (knnMatches10.isNotEmpty()) {
                // Build reverse match map: trainIdx -> queryIdx
                val reverseMap = mutableMapOf<Int, Int>()
                for (matchPair in knnMatches10) {
                    val arr = matchPair.toArray()
                    if (arr.size == 2 && arr[0].distance < ratioThreshold * arr[1].distance) {
                        reverseMap[arr[0].queryIdx] = arr[0].trainIdx
                    }
                }

                // Keep only mutually consistent matches
                goodMatches.filter { m ->
                    reverseMap[m.trainIdx] == m.queryIdx
                }
            } else {
                goodMatches
            }
        } else {
            goodMatches
        }

        if (verified.size < 4) {
            return MatchResult(FloatArray(0), FloatArray(0), 0)
        }

        // Extract matched keypoint coordinates
        val pts0 = FloatArray(verified.size * 2)
        val pts1 = FloatArray(verified.size * 2)
        for (i in verified.indices) {
            val m = verified[i]
            pts0[i * 2] = kd0.keypoints[m.queryIdx * 2]
            pts0[i * 2 + 1] = kd0.keypoints[m.queryIdx * 2 + 1]
            pts1[i * 2] = kd1.keypoints[m.trainIdx * 2]
            pts1[i * 2 + 1] = kd1.keypoints[m.trainIdx * 2 + 1]
        }

        Log.d(TAG, "FLANN match: ${kd0.count} x ${kd1.count} -> ${verified.size} matches")
        return MatchResult(pts0, pts1, verified.size)
    }

    private fun toMat(data: FloatArray, rows: Int, cols: Int): Mat {
        val mat = Mat(rows, cols, CvType.CV_32F)
        mat.put(0, 0, data)
        return mat
    }
}
