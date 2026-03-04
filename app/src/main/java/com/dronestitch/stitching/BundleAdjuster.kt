package com.dronestitch.stitching

import android.util.Log
import org.opencv.core.*
import kotlin.math.*

private const val TAG = "BundleAdjuster"

private data class BAConstraint(
    val i: Int,
    val j: Int,
    val raysI: Array<DoubleArray>,
    val raysJ: Array<DoubleArray>,
    val confidence: Double,
)

/**
 * Bundle Adjustment for rotation-only panorama stitching.
 *
 * Uses quaternion parameterization and Levenberg-Marquardt optimization
 * to minimize angular reprojection errors across all matched image pairs.
 *
 * Reference: AutoPano360/autopano/bundle_adjustment.py bundle_adjustment_rotation()
 */
object BundleAdjuster {

    private const val MAX_SAMPLE_PTS = 80

    fun optimize(
        globalRotations: Map<Int, Mat>,
        matchData: Map<Pair<Int, Int>, MatchInfo>,
        order: List<Int>,
        K: Mat,
        maxIterations: Int = 50,
    ): Map<Int, Mat> {
        if (globalRotations.size < 3) return globalRotations

        val idxList = order.filter { it in globalRotations }
        val refIdx = idxList[0]

        val Kinv = Mat()
        Core.invert(K, Kinv)
        val kInvData = DoubleArray(9)
        Kinv.get(0, 0, kInvData)
        Kinv.release()

        // Collect constraints
        val constraints = mutableListOf<BAConstraint>()

        for ((pair, info) in matchData) {
            val (i, j) = pair
            if (i >= j) continue
            if (i !in globalRotations || j !in globalRotations) continue

            val ptsI = info.ptsI.toArray()
            val ptsJ = info.ptsJ.toArray()
            val n = ptsI.size

            val indices = if (n > MAX_SAMPLE_PTS) {
                (0 until n).shuffled().take(MAX_SAMPLE_PTS)
            } else {
                (0 until n).toList()
            }

            val raysI = indices.map { idx ->
                normalizeRay(ptsI[idx].x, ptsI[idx].y, kInvData)
            }.toTypedArray()

            val raysJ = indices.map { idx ->
                normalizeRay(ptsJ[idx].x, ptsJ[idx].y, kInvData)
            }.toTypedArray()

            val confidence = (info.inliers.toDouble() / 100.0).coerceAtMost(1.0)
            constraints.add(BAConstraint(i, j, raysI, raysJ, confidence))
        }

        if (constraints.size < 2) {
            Log.w(TAG, "Insufficient constraints for BA")
            return globalRotations
        }

        // Parameter indexing (skip reference)
        val paramToIdx = mutableMapOf<Int, Int>()
        var paramOffset = 0
        for (idx in idxList) {
            if (idx != refIdx) {
                paramToIdx[idx] = paramOffset
                paramOffset += 4
            }
        }

        // Initialize quaternion parameters
        val x = DoubleArray(paramOffset)
        for (idx in idxList) {
            if (idx == refIdx) continue
            val offset = paramToIdx[idx]!!
            val q = matToQuaternion(globalRotations[idx]!!)
            System.arraycopy(q, 0, x, offset, 4)
        }

        // Levenberg-Marquardt with inner retry loop
        // Cost uses radians² for better numerical conditioning
        var lambda = 1e-2
        var prevCost = computeAngularCost(x, refIdx, idxList, paramToIdx, constraints)

        Log.i(TAG, "BA: ${idxList.size} images, ${constraints.size} constraints, initial cost=${"%.4f".format(prevCost)}")

        for (iter in 0 until maxIterations) {
            val gradient = computeGradient(x, refIdx, idxList, paramToIdx, constraints)
            val gradNorm = sqrt(gradient.sumOf { it * it })
            if (gradNorm < 1e-9) break

            // Inner LM retry: try increasingly damped steps until cost decreases
            var innerLambda = lambda
            var accepted = false
            repeat(8) retry@{
                if (accepted) return@retry
                val step = DoubleArray(x.size) { -gradient[it] / (innerLambda + 1e-8) }

                // Cap step norm to 0.1 (10× larger than before, radians scale)
                val stepNorm = sqrt(step.sumOf { it * it })
                if (stepNorm > 0.1) {
                    val scale = 0.1 / stepNorm
                    for (k in step.indices) step[k] *= scale
                }

                val xNew = DoubleArray(x.size) { x[it] + step[it] }

                // Re-normalize quaternions
                for (idx in idxList) {
                    if (idx == refIdx) continue
                    val offset = paramToIdx[idx]!!
                    val norm = sqrt(
                        xNew[offset] * xNew[offset] + xNew[offset + 1] * xNew[offset + 1] +
                                xNew[offset + 2] * xNew[offset + 2] + xNew[offset + 3] * xNew[offset + 3]
                    )
                    if (norm > 1e-10) {
                        for (k in 0..3) xNew[offset + k] /= norm
                    }
                }

                val newCost = computeAngularCost(xNew, refIdx, idxList, paramToIdx, constraints)
                if (newCost < prevCost) {
                    System.arraycopy(xNew, 0, x, 0, x.size)
                    prevCost = newCost
                    lambda = innerLambda * 0.5
                    accepted = true
                } else {
                    innerLambda *= 4.0
                }
            }

            if (!accepted) break  // Can't improve — local minimum or too small gradient
        }

        Log.i(TAG, "BA complete: final cost=${"%.4f".format(prevCost)}")

        // Rebuild rotation matrices
        val result = mutableMapOf<Int, Mat>()
        result[refIdx] = Mat.eye(3, 3, CvType.CV_64F)

        for (idx in idxList) {
            if (idx == refIdx) continue
            val offset = paramToIdx[idx]!!
            val q = doubleArrayOf(x[offset], x[offset + 1], x[offset + 2], x[offset + 3])
            result[idx] = quaternionToMat(q)
        }

        return result
    }

    private fun computeAngularCost(
        x: DoubleArray,
        refIdx: Int,
        idxList: List<Int>,
        paramToIdx: Map<Int, Int>,
        constraints: List<BAConstraint>,
    ): Double {
        // Build rotation data arrays (avoid creating/destroying Mat objects)
        val rotationData = mutableMapOf<Int, DoubleArray>()
        rotationData[refIdx] = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

        for (idx in idxList) {
            if (idx == refIdx) continue
            val offset = paramToIdx[idx] ?: continue
            val q = doubleArrayOf(x[offset], x[offset + 1], x[offset + 2], x[offset + 3])
            rotationData[idx] = quaternionToArray(q)
        }

        var totalError = 0.0

        for (c in constraints) {
            val ri = rotationData[c.i] ?: continue
            val rj = rotationData[c.j] ?: continue

            for (k in c.raysI.indices) {
                val rayI = c.raysI[k]
                val rayJ = c.raysJ[k]

                val wiX = ri[0] * rayI[0] + ri[1] * rayI[1] + ri[2] * rayI[2]
                val wiY = ri[3] * rayI[0] + ri[4] * rayI[1] + ri[5] * rayI[2]
                val wiZ = ri[6] * rayI[0] + ri[7] * rayI[1] + ri[8] * rayI[2]

                val wjX = rj[0] * rayJ[0] + rj[1] * rayJ[1] + rj[2] * rayJ[2]
                val wjY = rj[3] * rayJ[0] + rj[4] * rayJ[1] + rj[5] * rayJ[2]
                val wjZ = rj[6] * rayJ[0] + rj[7] * rayJ[1] + rj[8] * rayJ[2]

                val dot = (wiX * wjX + wiY * wjY + wiZ * wjZ).coerceIn(-1.0, 1.0)
                val angle = acos(dot)  // radians
                totalError += angle * angle * c.confidence
            }
        }

        return totalError
    }

    private fun computeGradient(
        x: DoubleArray,
        refIdx: Int,
        idxList: List<Int>,
        paramToIdx: Map<Int, Int>,
        constraints: List<BAConstraint>,
    ): DoubleArray {
        val eps = 1e-5
        val grad = DoubleArray(x.size)
        val cost0 = computeAngularCost(x, refIdx, idxList, paramToIdx, constraints)

        for (k in x.indices) {
            val xPlus = x.clone()
            xPlus[k] += eps
            val costPlus = computeAngularCost(xPlus, refIdx, idxList, paramToIdx, constraints)
            grad[k] = (costPlus - cost0) / eps
        }

        return grad
    }

    /** Convert quaternion [w,x,y,z] to flat 3x3 rotation matrix array (row-major). */
    private fun quaternionToArray(q: DoubleArray): DoubleArray {
        val n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        val w = q[0] / n; val x = q[1] / n; val y = q[2] / n; val z = q[3] / n
        return doubleArrayOf(
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        )
    }

    private fun normalizeRay(px: Double, py: Double, kInvData: DoubleArray): DoubleArray {
        val x = kInvData[0] * px + kInvData[1] * py + kInvData[2]
        val y = kInvData[3] * px + kInvData[4] * py + kInvData[5]
        val z = kInvData[6] * px + kInvData[7] * py + kInvData[8]
        val norm = sqrt(x * x + y * y + z * z)
        return doubleArrayOf(x / norm, y / norm, z / norm)
    }

    private fun matToQuaternion(R: Mat): DoubleArray {
        val r = DoubleArray(9)
        R.get(0, 0, r)

        val trace = r[0] + r[4] + r[8]
        val q = DoubleArray(4)

        if (trace > 0) {
            val s = 0.5 / sqrt(trace + 1.0)
            q[0] = 0.25 / s
            q[1] = (r[7] - r[5]) * s
            q[2] = (r[2] - r[6]) * s
            q[3] = (r[3] - r[1]) * s
        } else if (r[0] > r[4] && r[0] > r[8]) {
            val s = 2.0 * sqrt(1.0 + r[0] - r[4] - r[8])
            q[0] = (r[7] - r[5]) / s
            q[1] = 0.25 * s
            q[2] = (r[1] + r[3]) / s
            q[3] = (r[2] + r[6]) / s
        } else if (r[4] > r[8]) {
            val s = 2.0 * sqrt(1.0 + r[4] - r[0] - r[8])
            q[0] = (r[2] - r[6]) / s
            q[1] = (r[1] + r[3]) / s
            q[2] = 0.25 * s
            q[3] = (r[5] + r[7]) / s
        } else {
            val s = 2.0 * sqrt(1.0 + r[8] - r[0] - r[4])
            q[0] = (r[3] - r[1]) / s
            q[1] = (r[2] + r[6]) / s
            q[2] = (r[5] + r[7]) / s
            q[3] = 0.25 * s
        }

        return q
    }

    private fun quaternionToMat(q: DoubleArray): Mat {
        val data = quaternionToArray(q)
        val R = Mat(3, 3, CvType.CV_64F)
        R.put(0, 0, *data)
        return R
    }
}
