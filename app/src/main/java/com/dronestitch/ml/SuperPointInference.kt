package com.dronestitch.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log

private const val TAG = "SuperPointInference"
private const val MODEL_H = 480
private const val MODEL_W = 640

data class RawSuperPointOutput(
    val scores: FloatArray,      // [1, 65, H/8, W/8] = [1, 65, 60, 80]
    val descriptors: FloatArray, // [1, 256, H/8, W/8] = [1, 256, 60, 80]
    val scoresShape: LongArray,
    val descriptorsShape: LongArray,
    val scaleX: Float,
    val scaleY: Float,
)

class SuperPointInference(
    private val sessionManager: OnnxSessionManager,
    private val modelName: String = "superpoint_int8.onnx",
) {

    private var session: OrtSession? = null

    fun ensureLoaded(useNnapi: Boolean = true) {
        if (session == null) {
            session = sessionManager.createSession(modelName, useNnapi)
            Log.i(TAG, "SuperPoint session loaded (NNAPI=$useNnapi)")
        }
    }

    fun infer(bitmap: Bitmap): RawSuperPointOutput {
        val sess = session ?: throw IllegalStateException("Session not loaded, call ensureLoaded()")

        val origW = bitmap.width
        val origH = bitmap.height
        val scaleX = origW.toFloat() / MODEL_W
        val scaleY = origH.toFloat() / MODEL_H

        // Preprocess: Bitmap -> grayscale -> resize -> normalize [0,1]
        val resized = Bitmap.createScaledBitmap(bitmap, MODEL_W, MODEL_H, true)
        val inputData = FloatArray(MODEL_H * MODEL_W)
        val pixels = IntArray(MODEL_W * MODEL_H)
        resized.getPixels(pixels, 0, MODEL_W, 0, 0, MODEL_W, MODEL_H)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = Color.red(pixel)
            val g = Color.green(pixel)
            val b = Color.blue(pixel)
            // ITU-R BT.601 grayscale conversion
            inputData[i] = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
        }

        if (resized !== bitmap) {
            resized.recycle()
        }

        // Create tensor [1, 1, 480, 640]
        val inputShape = longArrayOf(1, 1, MODEL_H.toLong(), MODEL_W.toLong())
        val tensor = sessionManager.createTensor(inputData, inputShape)

        // Run inference
        val results = sess.run(mapOf("image" to tensor))
        tensor.close()

        // Extract outputs — bulk copy avoids slow recursive traversal
        val scoresResult = results[0] as OnnxTensor
        val descriptorsResult = results[1] as OnnxTensor

        val scoresData = flattenTensor4D(scoresResult)
        val descriptorsData = flattenTensor4D(descriptorsResult)

        val output = RawSuperPointOutput(
            scores = scoresData,
            descriptors = descriptorsData,
            scoresShape = scoresResult.info.shape,
            descriptorsShape = descriptorsResult.info.shape,
            scaleX = scaleX,
            scaleY = scaleY,
        )

        results.close()
        return output
    }

    fun close() {
        session = null
    }
}

/**
 * Fast 4D tensor extraction using typed casts and System.arraycopy.
 * Avoids recursive traversal with instanceof checks (~10x faster for SuperPoint outputs).
 */
@Suppress("UNCHECKED_CAST")
private fun flattenTensor4D(tensor: OnnxTensor): FloatArray {
    val shape = tensor.info.shape
    val totalSize = shape.fold(1L) { acc, v -> acc * v }.toInt()
    val result = FloatArray(totalSize)

    val data = tensor.value
    var idx = 0

    when {
        data is Array<*> && shape.size == 4 -> {
            val arr4d = data as Array<Array<Array<FloatArray>>>
            for (a in arr4d) {
                for (b in a) {
                    for (c in b) {
                        System.arraycopy(c, 0, result, idx, c.size)
                        idx += c.size
                    }
                }
            }
        }
        data is Array<*> && shape.size == 3 -> {
            val arr3d = data as Array<Array<FloatArray>>
            for (a in arr3d) {
                for (b in a) {
                    System.arraycopy(b, 0, result, idx, b.size)
                    idx += b.size
                }
            }
        }
        else -> {
            // Fallback: recursive flatten
            fun recurse(obj: Any?) {
                when (obj) {
                    is Array<*> -> obj.forEach { recurse(it) }
                    is FloatArray -> { obj.copyInto(result, idx); idx += obj.size }
                    is Float -> result[idx++] = obj
                    is Number -> result[idx++] = obj.toFloat()
                }
            }
            recurse(data)
        }
    }

    return result
}
