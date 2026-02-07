package com.dronestitch.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import android.util.Log

private const val TAG = "DetectionInference"
private const val MODEL_SIZE = 320

/**
 * A single object detection result.
 */
data class Detection(
    val label: String,
    val labelIndex: Int,
    val confidence: Float,
    val bbox: RectF,    // normalized [0,1] coordinates (left, top, right, bottom)
)

/**
 * MobileNet-SSDLite object detection inference on NPU via ONNX Runtime.
 *
 * Input: [1, 3, 320, 320] RGB normalized to [0, 1]
 * Output: boxes [N, 4] (xyxy), scores [N], labels [N]
 *
 * Used for:
 * - View angle classification (sky/ground position)
 * - Semantic-constrained feature matching
 * - Smart seam line selection
 */
class DetectionInference(
    private val sessionManager: OnnxSessionManager,
    private val modelName: String = "mobilenet_ssd_int8.onnx",
    private val confidenceThreshold: Float = 0.4f,
    private val nmsIouThreshold: Float = 0.45f,
) {

    private var session: OrtSession? = null

    fun ensureLoaded(useNnapi: Boolean = true) {
        if (session == null) {
            session = sessionManager.createSession(modelName, useNnapi)
            Log.i(TAG, "Detection session loaded (NNAPI=$useNnapi)")
        }
    }

    /**
     * Run object detection on a bitmap.
     *
     * @return List of detections sorted by confidence (descending)
     */
    fun detect(bitmap: Bitmap): List<Detection> {
        val sess = session ?: throw IllegalStateException("Session not loaded, call ensureLoaded()")

        val origW = bitmap.width
        val origH = bitmap.height

        // Preprocess: resize to 320x320, normalize to [0,1], CHW format
        val resized = Bitmap.createScaledBitmap(bitmap, MODEL_SIZE, MODEL_SIZE, true)
        val inputData = FloatArray(3 * MODEL_SIZE * MODEL_SIZE)
        val pixels = IntArray(MODEL_SIZE * MODEL_SIZE)
        resized.getPixels(pixels, 0, MODEL_SIZE, 0, 0, MODEL_SIZE, MODEL_SIZE)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            val r = Color.red(pixel) / 255f
            val g = Color.green(pixel) / 255f
            val b = Color.blue(pixel) / 255f
            // CHW layout: [R plane, G plane, B plane]
            inputData[i] = r
            inputData[MODEL_SIZE * MODEL_SIZE + i] = g
            inputData[2 * MODEL_SIZE * MODEL_SIZE + i] = b
        }

        if (resized !== bitmap) {
            resized.recycle()
        }

        // Create tensor [1, 3, 320, 320]
        val inputShape = longArrayOf(1, 3, MODEL_SIZE.toLong(), MODEL_SIZE.toLong())
        val tensor = sessionManager.createTensor(inputData, inputShape)

        // Run inference
        val results = sess.run(mapOf("images" to tensor))
        tensor.close()

        // Parse outputs
        val detections = try {
            parseDetections(results, origW, origH)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to parse detection results: ${e.message}")
            emptyList()
        }

        results.close()

        Log.d(TAG, "Detected ${detections.size} objects (threshold=$confidenceThreshold)")
        return detections.sortedByDescending { it.confidence }
    }

    fun close() {
        session = null
    }

    private fun parseDetections(
        results: ai.onnxruntime.OrtSession.Result,
        origW: Int,
        origH: Int,
    ): List<Detection> {
        // SSDLite outputs: boxes [N, 4], scores [N], labels [N]
        val boxesRaw = flattenOutput(results[0].value, (results[0] as OnnxTensor).info.shape)
        val scoresRaw = flattenFloatOutput(results[1].value)
        val labelsRaw = flattenLongOutput(results[2].value)

        val n = scoresRaw.size
        val detections = mutableListOf<Detection>()

        for (i in 0 until n) {
            val score = scoresRaw[i]
            if (score < confidenceThreshold) continue

            val labelIdx = labelsRaw[i].toInt()
            val labelName = if (labelIdx in COCO_LABELS.indices) COCO_LABELS[labelIdx] else "unknown"

            // Boxes are in pixel coordinates [x1, y1, x2, y2] relative to 320x320
            // Normalize to [0, 1]
            val x1 = (boxesRaw[i * 4] / MODEL_SIZE).coerceIn(0f, 1f)
            val y1 = (boxesRaw[i * 4 + 1] / MODEL_SIZE).coerceIn(0f, 1f)
            val x2 = (boxesRaw[i * 4 + 2] / MODEL_SIZE).coerceIn(0f, 1f)
            val y2 = (boxesRaw[i * 4 + 3] / MODEL_SIZE).coerceIn(0f, 1f)

            if (x2 > x1 && y2 > y1) {
                detections.add(Detection(
                    label = labelName,
                    labelIndex = labelIdx,
                    confidence = score,
                    bbox = RectF(x1, y1, x2, y2),
                ))
            }
        }

        // NMS per class
        return nmsPerClass(detections)
    }

    private fun nmsPerClass(detections: List<Detection>): List<Detection> {
        val byClass = detections.groupBy { it.labelIndex }
        val kept = mutableListOf<Detection>()

        for ((_, classDets) in byClass) {
            val sorted = classDets.sortedByDescending { it.confidence }.toMutableList()
            val selected = mutableListOf<Detection>()

            while (sorted.isNotEmpty()) {
                val best = sorted.removeAt(0)
                selected.add(best)
                sorted.removeAll { iou(best.bbox, it.bbox) > nmsIouThreshold }
            }
            kept.addAll(selected)
        }

        return kept.sortedByDescending { it.confidence }
    }

    private fun iou(a: RectF, b: RectF): Float {
        val interLeft = maxOf(a.left, b.left)
        val interTop = maxOf(a.top, b.top)
        val interRight = minOf(a.right, b.right)
        val interBottom = minOf(a.bottom, b.bottom)

        if (interLeft >= interRight || interTop >= interBottom) return 0f

        val interArea = (interRight - interLeft) * (interBottom - interTop)
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)

        return interArea / (areaA + areaB - interArea + 1e-6f)
    }

    private fun flattenOutput(value: Any?, shape: LongArray): FloatArray {
        val totalSize = shape.fold(1L) { acc, v -> acc * v }.toInt()
        val result = FloatArray(totalSize)
        var index = 0
        fun recurse(obj: Any?) {
            when (obj) {
                is Array<*> -> obj.forEach { recurse(it) }
                is FloatArray -> { obj.copyInto(result, index); index += obj.size }
                is Float -> result[index++] = obj
                is Number -> result[index++] = obj.toFloat()
            }
        }
        recurse(value)
        return result
    }

    private fun flattenFloatOutput(value: Any?): FloatArray {
        val flat = mutableListOf<Float>()
        fun recurse(obj: Any?) {
            when (obj) {
                is Array<*> -> obj.forEach { recurse(it) }
                is FloatArray -> flat.addAll(obj.toList())
                is Float -> flat.add(obj)
                is Number -> flat.add(obj.toFloat())
            }
        }
        recurse(value)
        return flat.toFloatArray()
    }

    private fun flattenLongOutput(value: Any?): LongArray {
        val flat = mutableListOf<Long>()
        fun recurse(obj: Any?) {
            when (obj) {
                is Array<*> -> obj.forEach { recurse(it) }
                is LongArray -> flat.addAll(obj.toList())
                is IntArray -> flat.addAll(obj.map { it.toLong() })
                is Long -> flat.add(obj)
                is Number -> flat.add(obj.toLong())
            }
        }
        recurse(value)
        return flat.toLongArray()
    }

    companion object {
        /** COCO category labels (index 0 = background). */
        val COCO_LABELS = arrayOf(
            "__background__",
            "person", "bicycle", "car", "motorcycle", "airplane",
            "bus", "train", "truck", "boat", "traffic_light",
            "fire_hydrant", "N/A", "stop_sign", "parking_meter", "bench",
            "bird", "cat", "dog", "horse", "sheep",
            "cow", "elephant", "bear", "zebra", "giraffe",
            "N/A", "backpack", "umbrella", "N/A", "N/A",
            "handbag", "tie", "suitcase", "frisbee", "skis",
            "snowboard", "sports_ball", "kite", "baseball_bat", "baseball_glove",
            "skateboard", "surfboard", "tennis_racket", "bottle", "N/A",
            "wine_glass", "cup", "fork", "knife", "spoon",
            "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot_dog", "pizza", "donut",
            "cake", "chair", "couch", "potted_plant", "bed",
            "N/A", "dining_table", "N/A", "N/A", "toilet",
            "N/A", "tv", "laptop", "mouse", "remote",
            "keyboard", "cell_phone", "microwave", "oven", "toaster",
            "sink", "refrigerator", "N/A", "book", "clock",
            "vase", "scissors", "teddy_bear", "hair_drier", "toothbrush",
        )

        /** Labels that represent important foreground objects (avoid seam cutting). */
        val IMPORTANT_LABELS = setOf(
            "person", "car", "motorcycle", "bus", "truck", "bicycle",
            "cat", "dog", "horse", "bird",
        )

        /** Labels that typically appear at ground level. */
        val GROUND_LABELS = setOf(
            "car", "motorcycle", "bus", "truck", "bicycle",
            "bench", "fire_hydrant", "stop_sign", "parking_meter",
        )

        /** Labels that typically appear at or above eye level. */
        val ELEVATED_LABELS = setOf(
            "airplane", "kite", "traffic_light", "clock",
        )
    }
}
