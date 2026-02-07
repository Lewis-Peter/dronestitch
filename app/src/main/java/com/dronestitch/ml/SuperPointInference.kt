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

        // Extract outputs
        val scoresResult = results[0] as OnnxTensor
        val descriptorsResult = results[1] as OnnxTensor

        val scoresData = (scoresResult.value as Array<*>).flatten(scoresResult.info.shape)
        val descriptorsData = (descriptorsResult.value as Array<*>).flatten(descriptorsResult.info.shape)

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
 * Recursively flatten a nested array from ONNX output to a flat FloatArray.
 */
private fun Any?.flatten(shape: LongArray): FloatArray {
    val totalSize = shape.fold(1L) { acc, v -> acc * v }.toInt()
    val result = FloatArray(totalSize)
    var index = 0

    fun recurse(obj: Any?) {
        when (obj) {
            is Array<*> -> obj.forEach { recurse(it) }
            is FloatArray -> {
                obj.copyInto(result, index)
                index += obj.size
            }
            is Float -> {
                result[index++] = obj
            }
            is Number -> {
                result[index++] = obj.toFloat()
            }
        }
    }

    recurse(this)
    return result
}
