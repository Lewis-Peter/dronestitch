package com.dronestitch.stitching

import android.util.Log
import org.opencv.core.*
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.min

private const val TAG = "LoopClosureDetector"

/**
 * Detects loop closures in 360-degree panoramas and distributes accumulated
 * drift errors along the loop path.
 *
 * Reference: AutoPano360/autopano/rotation.py detect_loop_closures() and enforce_loop_closure()
 */
object LoopClosureDetector {

    /**
     * Detect loop closure constraints.
     * A loop closure occurs when two images are far apart in traversal order
     * but actually overlap (have good feature matches).
     *
     * @param adjacency Adjacency list: node -> [(neighbor, inlierCount)]
     * @param order Traversal order
     * @param minSeparation Minimum separation in order to count as loop closure
     * @return List of loop closure pairs (i, j)
     */
    fun detectLoopClosures(
        adjacency: Map<Int, List<Pair<Int, Int>>>,
        order: List<Int>,
        minSeparation: Int = 5,
    ): List<Pair<Int, Int>> {
        val position = order.withIndex().associate { (pos, img) -> img to pos }
        val closures = mutableSetOf<Pair<Int, Int>>()

        for ((node, neighbors) in adjacency) {
            val posI = position[node] ?: continue

            for ((neighbor, inliers) in neighbors) {
                val posJ = position[neighbor] ?: continue

                val separation = abs(posI - posJ)
                val wrapSeparation = min(separation, order.size - separation)

                if (wrapSeparation >= minSeparation && inliers >= 20) {
                    val key = if (node < neighbor) node to neighbor else neighbor to node
                    closures.add(key)
                }
            }
        }

        Log.i(TAG, "Detected ${closures.size} loop closure constraints")
        return closures.toList()
    }

    /**
     * Distribute loop closure errors along the traversal path.
     *
     * For each loop closure (i, j), computes the rotation error between
     * the predicted and observed relative rotation, then distributes
     * a fraction of this error to intermediate nodes.
     *
     * @param globalRotations Current global rotation estimates
     * @param relativeRotations Pairwise relative rotations
     * @param loopClosures List of loop closure pairs
     * @param order Traversal order
     * @param iterations Number of correction iterations
     * @return Corrected global rotations
     */
    fun enforceLoopClosure(
        globalRotations: Map<Int, Mat>,
        relativeRotations: Map<Pair<Int, Int>, Mat>,
        loopClosures: List<Pair<Int, Int>>,
        order: List<Int>,
        iterations: Int = 3,
    ): Map<Int, Mat> {
        if (loopClosures.isEmpty()) return globalRotations

        val corrected = globalRotations.mapValues { it.value.clone() }.toMutableMap()
        val position = order.withIndex().associate { (pos, img) -> img to pos }

        repeat(iterations) {
            for ((i, j) in loopClosures) {
                val Ri = corrected[i] ?: continue
                val Rj = corrected[j] ?: continue

                // Get relative rotation constraint
                val Rrel = relativeRotations[i to j]
                    ?: relativeRotations[j to i]?.let { mat ->
                        val t = Mat()
                        Core.transpose(mat, t)
                        t
                    } ?: continue

                // Predicted relative rotation: R_pred = R_j^T * R_i
                val RjT = Mat()
                Core.transpose(Rj, RjT)
                val Rpred = Mat()
                Core.gemm(RjT, Ri, 1.0, Mat(), 0.0, Rpred)

                // Error rotation: R_err = R_pred * R_rel^T
                val RrelT = Mat()
                Core.transpose(Rrel, RrelT)
                val Rerr = Mat()
                Core.gemm(Rpred, RrelT, 1.0, Mat(), 0.0, Rerr)

                // Compute error angle
                val trace = Core.trace(Rerr).`val`[0]
                val angle = acos(((trace - 1.0) / 2.0).coerceIn(-1.0, 1.0))

                if (angle < Math.toRadians(0.5)) {
                    RjT.release(); Rpred.release(); RrelT.release(); Rerr.release()
                    continue
                }

                // Convert error to axis-angle (Rodrigues)
                val axisAngle = Mat()
                org.opencv.calib3d.Calib3d.Rodrigues(Rerr, axisAngle)
                val aa = DoubleArray(3)
                axisAngle.get(0, 0, aa)

                // Distribute error along path
                var posI = position[i] ?: continue
                var posJ = position[j] ?: continue
                if (posI > posJ) { posI = posJ.also { posJ = posI } }

                val pathLen = posJ - posI
                if (pathLen <= 0) continue

                for (k in posI + 1..posJ) {
                    val idx = order[k]
                    if (idx !in corrected) continue

                    val dist = k - posI
                    val weight = dist.toDouble() / pathLen * 0.3 // Max 30% correction

                    val partialAA = Mat(3, 1, CvType.CV_64F)
                    partialAA.put(0, 0, aa[0] * weight, aa[1] * weight, aa[2] * weight)

                    val Rpartial = Mat()
                    org.opencv.calib3d.Calib3d.Rodrigues(partialAA, Rpartial)

                    val correctedR = Mat()
                    Core.gemm(Rpartial, corrected[idx], 1.0, Mat(), 0.0, correctedR)
                    corrected[idx]!!.release()
                    corrected[idx] = correctedR

                    partialAA.release()
                    Rpartial.release()
                }

                RjT.release()
                Rpred.release()
                RrelT.release()
                Rerr.release()
                axisAngle.release()
            }
        }

        return corrected
    }
}
