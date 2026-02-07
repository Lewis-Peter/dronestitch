package com.dronestitch.ml

import ai.onnxruntime.OrtSession
import android.util.Log

private const val TAG = "LightGlueInference"

/**
 * LightGlue ONNX inference for high-quality feature matching.
 *
 * Runs on CPU only (Transformer ops not supported by NNAPI).
 * Input: Two sets of keypoints + descriptors from SuperPoint.
 * Output: Match indices + confidence scores.
 *
 * Reference: AutoPano360/autopano/features.py match_lightglue()
 */
class LightGlueInference(
    private val sessionManager: OnnxSessionManager,
    private val modelName: String = "lightglue.onnx",
    private val maxKeypoints: Int = 1024,
) {

    private var session: OrtSession? = null

    fun ensureLoaded() {
        if (session == null) {
            session = sessionManager.createCpuSession(modelName)
            Log.i(TAG, "LightGlue session loaded (CPU only)")
        }
    }

    fun match(kd0: KeypointDescriptors, kd1: KeypointDescriptors): MatchResult {
        val sess = session ?: throw IllegalStateException("Session not loaded, call ensureLoaded()")

        // Pad or truncate to maxKeypoints
        val kpts0 = padKeypoints(kd0.keypoints, kd0.count, maxKeypoints)
        val desc0 = padDescriptors(kd0.descriptors, kd0.count, maxKeypoints)
        val kpts1 = padKeypoints(kd1.keypoints, kd1.count, maxKeypoints)
        val desc1 = padDescriptors(kd1.descriptors, kd1.count, maxKeypoints)

        // Create tensors [1, N, 2] and [1, N, 256]
        val kptsTensor0 = sessionManager.createTensor(kpts0, longArrayOf(1, maxKeypoints.toLong(), 2))
        val descTensor0 = sessionManager.createTensor(desc0, longArrayOf(1, maxKeypoints.toLong(), 256))
        val kptsTensor1 = sessionManager.createTensor(kpts1, longArrayOf(1, maxKeypoints.toLong(), 2))
        val descTensor1 = sessionManager.createTensor(desc1, longArrayOf(1, maxKeypoints.toLong(), 256))

        val inputs = mapOf(
            "kpts0" to kptsTensor0,
            "desc0" to descTensor0,
            "kpts1" to kptsTensor1,
            "desc1" to descTensor1,
        )

        return try {
            val results = sess.run(inputs)

            // Parse matches output [K, 2] and scores [K]
            val matchesRaw = results[0].value
            val scoresRaw = results[1].value

            val matchIndices = parseMatchIndices(matchesRaw)
            val count0 = kd0.count
            val count1 = kd1.count

            // Filter out padded matches and extract coordinates
            val validMatches = mutableListOf<Pair<Int, Int>>()
            if (matchIndices != null) {
                for (i in matchIndices.indices step 2) {
                    val idx0 = matchIndices[i]
                    val idx1 = matchIndices[i + 1]
                    if (idx0 < count0 && idx1 < count1) {
                        validMatches.add(idx0 to idx1)
                    }
                }
            }

            val pts0Out = FloatArray(validMatches.size * 2)
            val pts1Out = FloatArray(validMatches.size * 2)
            for (i in validMatches.indices) {
                val (i0, i1) = validMatches[i]
                pts0Out[i * 2] = kd0.keypoints[i0 * 2]
                pts0Out[i * 2 + 1] = kd0.keypoints[i0 * 2 + 1]
                pts1Out[i * 2] = kd1.keypoints[i1 * 2]
                pts1Out[i * 2 + 1] = kd1.keypoints[i1 * 2 + 1]
            }

            results.close()
            Log.d(TAG, "LightGlue: ${validMatches.size} matches from ${count0}x${count1} keypoints")
            MatchResult(pts0Out, pts1Out, validMatches.size)
        } catch (e: Exception) {
            Log.e(TAG, "LightGlue inference failed: ${e.message}")
            MatchResult(FloatArray(0), FloatArray(0), 0)
        } finally {
            kptsTensor0.close()
            descTensor0.close()
            kptsTensor1.close()
            descTensor1.close()
        }
    }

    fun close() {
        session = null
    }

    private fun padKeypoints(kpts: FloatArray, count: Int, target: Int): FloatArray {
        val result = FloatArray(target * 2)
        val copyLen = minOf(count * 2, target * 2)
        kpts.copyInto(result, 0, 0, copyLen)
        return result
    }

    private fun padDescriptors(desc: FloatArray, count: Int, target: Int): FloatArray {
        val result = FloatArray(target * 256)
        val copyLen = minOf(count * 256, target * 256)
        desc.copyInto(result, 0, 0, copyLen)
        return result
    }

    private fun parseMatchIndices(raw: Any?): IntArray? {
        return when (raw) {
            is Array<*> -> {
                val flat = mutableListOf<Int>()
                fun recurse(obj: Any?) {
                    when (obj) {
                        is Array<*> -> obj.forEach { recurse(it) }
                        is IntArray -> flat.addAll(obj.toList())
                        is LongArray -> flat.addAll(obj.map { it.toInt() })
                        is Number -> flat.add(obj.toInt())
                    }
                }
                recurse(raw)
                flat.toIntArray()
            }
            is LongArray -> raw.map { it.toInt() }.toIntArray()
            is IntArray -> raw
            else -> null
        }
    }
}
