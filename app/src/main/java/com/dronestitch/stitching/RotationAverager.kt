package com.dronestitch.stitching

import android.util.Log
import org.opencv.core.*
import java.util.ArrayDeque
import kotlin.math.abs
import kotlin.math.acos

private const val TAG = "RotationAverager"

/**
 * Estimates global rotations from pairwise relative rotations using BFS traversal
 * and iterative reweighted least squares (IRLS) for outlier robustness.
 *
 * Reference: AutoPano360/autopano/rotation.py rotation_averaging() and robust_rotation_averaging()
 */
object RotationAverager {

    /**
     * BFS-based rotation averaging to estimate global rotations.
     *
     * Given relative rotations R_rel where R_rel = R_j^T * R_i:
     *   R_j = R_i * R_rel^T
     *
     * Builds the BFS graph directly from relativeRotations keys (not adjacency)
     * to avoid missing connections where RANSAC passed but rotation decomposition
     * uses different filtering. Finds all connected components and uses the largest.
     *
     * @param relativeRotations Map of (i, j) -> relative rotation R_ij
     * @param order Stitching order (first element is reference)
     * @param adjacency Adjacency list: node -> [(neighbor, inlierCount)]
     * @return Map of image index -> global rotation matrix
     */
    fun computeGlobalRotations(
        relativeRotations: Map<Pair<Int, Int>, Mat>,
        order: List<Int>,
        adjacency: Map<Int, List<Pair<Int, Int>>>,
    ): Map<Int, Mat> {
        if (order.size < 2) return emptyMap()

        // Build adjacency directly from relativeRotations keys
        val rotAdj = mutableMapOf<Int, MutableSet<Int>>()
        for ((pair, _) in relativeRotations) {
            val (i, j) = pair
            rotAdj.getOrPut(i) { mutableSetOf() }.add(j)
            rotAdj.getOrPut(j) { mutableSetOf() }.add(i)
        }

        Log.d(TAG, "Rotation graph: ${rotAdj.size} nodes, ${relativeRotations.size / 2} unique edges")

        // Find all connected components via BFS on the rotation graph
        val allNodes = rotAdj.keys.toMutableSet()
        val components = mutableListOf<Set<Int>>()

        while (allNodes.isNotEmpty()) {
            val start = allNodes.first()
            val component = mutableSetOf<Int>()
            val q = ArrayDeque<Int>()
            q.add(start)
            component.add(start)

            while (q.isNotEmpty()) {
                val cur = q.poll()
                for (neighbor in rotAdj[cur] ?: emptySet()) {
                    if (neighbor !in component) {
                        component.add(neighbor)
                        q.add(neighbor)
                    }
                }
            }

            components.add(component)
            allNodes.removeAll(component)
        }

        Log.i(TAG, "Found ${components.size} connected component(s): ${components.map { it.size }}")

        // Use the largest component
        val bestComponent = components.maxByOrNull { it.size } ?: return emptyMap()

        // Choose reference: use the most-connected node in the rotation graph.
        // This is stable regardless of leaf nodes added later (avoids graph center shifting
        // to sky-facing transition images when nadir leaf nodes extend the graph arms).
        val refIdx = bestComponent.maxByOrNull { node ->
            rotAdj[node]?.count { it in bestComponent } ?: 0
        } ?: bestComponent.first()

        // BFS from refIdx within the component
        val globalRotations = mutableMapOf<Int, Mat>()
        globalRotations[refIdx] = Mat.eye(3, 3, CvType.CV_64F)

        val visited = mutableSetOf(refIdx)
        val queue = ArrayDeque<Int>()
        queue.add(refIdx)

        while (queue.isNotEmpty()) {
            val current = queue.poll()

            for (neighbor in rotAdj[current] ?: emptySet()) {
                if (neighbor in visited) continue
                if (neighbor !in bestComponent) continue

                val key = current to neighbor
                val keyRev = neighbor to current

                val Rn = when {
                    relativeRotations.containsKey(key) -> {
                        val Rrel = relativeRotations[key]!!
                        val RrelT = Mat()
                        Core.transpose(Rrel, RrelT)
                        val result = Mat()
                        Core.gemm(globalRotations[current], RrelT, 1.0, Mat(), 0.0, result)
                        RrelT.release()
                        result
                    }
                    relativeRotations.containsKey(keyRev) -> {
                        val Rrel = relativeRotations[keyRev]!!
                        val result = Mat()
                        Core.gemm(globalRotations[current], Rrel, 1.0, Mat(), 0.0, result)
                        result
                    }
                    else -> continue
                }

                globalRotations[neighbor] = Rn
                visited.add(neighbor)
                queue.add(neighbor)
            }
        }

        Log.i(TAG, "BFS rotation averaging: ${globalRotations.size} global rotations from ${relativeRotations.size / 2} pairs (ref=$refIdx)")
        return globalRotations
    }

    /**
     * Robust rotation averaging with IRLS (Iterative Reweighted Least Squares).
     *
     * Detects outlier relative rotations and down-weights them, iterating
     * until convergence.
     *
     * Reference: AutoPano360/autopano/rotation.py robust_rotation_averaging()
     */
    fun robustRotationAveraging(
        relativeRotations: Map<Pair<Int, Int>, Mat>,
        order: List<Int>,
        adjacency: Map<Int, List<Pair<Int, Int>>>,
        maxIterations: Int = 10,
    ): Map<Int, Mat> {
        // Start with simple BFS estimate
        var globalRotations = computeGlobalRotations(relativeRotations, order, adjacency)
        if (globalRotations.size < 3) return globalRotations

        // Compute the same reference node used by computeGlobalRotations (most-connected)
        val rotAdjDegree = mutableMapOf<Int, Int>()
        for ((pair, _) in relativeRotations) {
            rotAdjDegree[pair.first] = (rotAdjDegree[pair.first] ?: 0) + 1
            rotAdjDegree[pair.second] = (rotAdjDegree[pair.second] ?: 0) + 1
        }
        val consistentRefIdx = globalRotations.keys.maxByOrNull { rotAdjDegree[it] ?: 0 } ?: order[0]

        for (iteration in 0 until maxIterations) {
            // Compute errors for each relative rotation
            val errors = mutableMapOf<Pair<Int, Int>, Double>()

            for ((pair, Rrel) in relativeRotations) {
                val (i, j) = pair
                if (i >= j) continue
                val Ri = globalRotations[i] ?: continue
                val Rj = globalRotations[j] ?: continue

                // Predicted relative: R_pred = R_j^T * R_i
                val RjT = Mat()
                Core.transpose(Rj, RjT)
                val Rpred = Mat()
                Core.gemm(RjT, Ri, 1.0, Mat(), 0.0, Rpred)

                // Error rotation: R_err = R_pred * R_rel^T
                val RrelT = Mat()
                Core.transpose(Rrel, RrelT)
                val Rerr = Mat()
                Core.gemm(Rpred, RrelT, 1.0, Mat(), 0.0, Rerr)

                // Rotation angle from trace: angle = arccos((trace(R)-1)/2)
                val trace = Core.trace(Rerr).`val`[0]
                val angle = Math.toDegrees(acos(((trace - 1.0) / 2.0).coerceIn(-1.0, 1.0)))
                errors[i to j] = angle

                RjT.release()
                Rpred.release()
                RrelT.release()
                Rerr.release()
            }

            if (errors.isEmpty()) break

            // MAD-based outlier detection
            val errorValues = errors.values.toDoubleArray()
            errorValues.sort()
            val median = errorValues[errorValues.size / 2]
            val deviations = errorValues.map { abs(it - median) }.toDoubleArray()
            deviations.sort()
            val mad = deviations[deviations.size / 2]

            val threshold = median + 2.5 * mad
            val outlierCount = errors.count { it.value > threshold }

            if (outlierCount == 0) break

            Log.d(TAG, "IRLS iter ${iteration + 1}: median=${median.format(2)} outliers=$outlierCount")

            // Compute weights (Huber-style)
            val weights = errors.mapValues { (_, err) ->
                if (err > threshold) threshold / (err + 1e-6) else 1.0
            }

            // Rebuild global rotations using weighted quaternion averaging
            val refIdx = consistentRefIdx
            val newRotations = mutableMapOf<Int, Mat>()
            newRotations[refIdx] = Mat.eye(3, 3, CvType.CV_64F)

            for (idx in order.drop(1)) {
                if (idx !in globalRotations) continue

                // Collect all neighboring estimates
                val estimates = mutableListOf<Pair<Mat, Double>>()
                for ((neighbor, _) in adjacency[idx] ?: emptyList()) {
                    if (neighbor !in newRotations) continue

                    val key = minOf(idx, neighbor) to maxOf(idx, neighbor)
                    val w = weights[key] ?: 1.0

                    val Rn = when {
                        relativeRotations.containsKey(neighbor to idx) -> {
                            val Rrel = relativeRotations[neighbor to idx]!!
                            val result = Mat()
                            Core.gemm(newRotations[neighbor], Rrel, 1.0, Mat(), 0.0, result)
                            result
                        }
                        relativeRotations.containsKey(idx to neighbor) -> {
                            val Rrel = relativeRotations[idx to neighbor]!!
                            val RrelT = Mat()
                            Core.transpose(Rrel, RrelT)
                            val result = Mat()
                            Core.gemm(newRotations[neighbor], RrelT, 1.0, Mat(), 0.0, result)
                            RrelT.release()
                            result
                        }
                        else -> continue
                    }

                    estimates.add(Rn to w)
                }

                if (estimates.isNotEmpty()) {
                    // Weighted average via quaternion interpolation
                    newRotations[idx] = weightedRotationAverage(estimates)
                    estimates.forEach { it.first.release() }
                } else {
                    newRotations[idx] = globalRotations[idx]!!.clone()
                }
            }

            // Release old rotations
            for ((key, mat) in globalRotations) {
                if (key !in newRotations || newRotations[key] !== mat) {
                    mat.release()
                }
            }
            globalRotations = newRotations
        }

        return globalRotations
    }

    /**
     * Weighted average of rotation matrices using quaternion representation.
     */
    private fun weightedRotationAverage(estimates: List<Pair<Mat, Double>>): Mat {
        // Convert to quaternions and weighted-average
        val qSum = DoubleArray(4) // w, x, y, z

        for ((R, weight) in estimates) {
            val q = rotationToQuaternion(R)
            // Ensure consistent quaternion sign
            if (qSum[0] * q[0] + qSum[1] * q[1] + qSum[2] * q[2] + qSum[3] * q[3] < 0) {
                for (k in 0..3) qSum[k] -= weight * q[k]
            } else {
                for (k in 0..3) qSum[k] += weight * q[k]
            }
        }

        // Normalize
        val norm = Math.sqrt(qSum[0] * qSum[0] + qSum[1] * qSum[1] + qSum[2] * qSum[2] + qSum[3] * qSum[3])
        if (norm > 1e-10) {
            for (k in 0..3) qSum[k] /= norm
        }

        return quaternionToRotation(qSum)
    }

    /** Convert 3x3 rotation matrix to quaternion [w, x, y, z]. */
    private fun rotationToQuaternion(R: Mat): DoubleArray {
        val r = DoubleArray(9)
        R.get(0, 0, r)

        val trace = r[0] + r[4] + r[8]
        val q = DoubleArray(4)

        if (trace > 0) {
            val s = 0.5 / Math.sqrt(trace + 1.0)
            q[0] = 0.25 / s
            q[1] = (r[7] - r[5]) * s
            q[2] = (r[2] - r[6]) * s
            q[3] = (r[3] - r[1]) * s
        } else if (r[0] > r[4] && r[0] > r[8]) {
            val s = 2.0 * Math.sqrt(1.0 + r[0] - r[4] - r[8])
            q[0] = (r[7] - r[5]) / s
            q[1] = 0.25 * s
            q[2] = (r[1] + r[3]) / s
            q[3] = (r[2] + r[6]) / s
        } else if (r[4] > r[8]) {
            val s = 2.0 * Math.sqrt(1.0 + r[4] - r[0] - r[8])
            q[0] = (r[2] - r[6]) / s
            q[1] = (r[1] + r[3]) / s
            q[2] = 0.25 * s
            q[3] = (r[5] + r[7]) / s
        } else {
            val s = 2.0 * Math.sqrt(1.0 + r[8] - r[0] - r[4])
            q[0] = (r[3] - r[1]) / s
            q[1] = (r[2] + r[6]) / s
            q[2] = (r[5] + r[7]) / s
            q[3] = 0.25 * s
        }

        return q
    }

    /** Convert quaternion [w, x, y, z] to 3x3 rotation matrix. */
    private fun quaternionToRotation(q: DoubleArray): Mat {
        val w = q[0]; val x = q[1]; val y = q[2]; val z = q[3]

        val R = Mat(3, 3, CvType.CV_64F)
        R.put(0, 0,
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        )
        return R
    }

    private fun Double.format(decimals: Int) = "%.${decimals}f".format(this)
}
