package com.dronestitch.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max

private const val TAG = "DetectionInference"
private const val MODEL_SIZE = 320
private const val NUM_ANCHORS = 3234
private const val NUM_CLASSES = 91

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
 * Output:
 *   - cls_logits: [1, NUM_ANCHORS, 91] raw classification scores
 *   - bbox_regression: [1, NUM_ANCHORS, 4] box regression deltas
 *
 * Anchor decoding and NMS are performed on-device in Kotlin.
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

    /** Pre-loaded anchor boxes [NUM_ANCHORS * 4] in xyxy pixel coordinates (320x320). */
    private var anchors: FloatArray? = null

    fun ensureLoaded(useNnapi: Boolean = true) {
        if (session == null) {
            session = sessionManager.createSession(modelName, useNnapi)
            Log.i(TAG, "Detection session loaded (NNAPI=$useNnapi)")
        }
    }

    /**
     * Load anchor boxes from assets. Must be called before detect().
     */
    fun loadAnchors(context: Context) {
        if (anchors != null) return
        val anchorBytes = context.assets.open("models/ssd_anchors.bin").use { it.readBytes() }
        val buf = ByteBuffer.wrap(anchorBytes).order(ByteOrder.LITTLE_ENDIAN)
        val floats = FloatArray(anchorBytes.size / 4)
        buf.asFloatBuffer().get(floats)
        anchors = floats
        Log.i(TAG, "Loaded ${floats.size / 4} anchors from ssd_anchors.bin")
    }

    /**
     * Run object detection on a bitmap.
     *
     * @return List of detections sorted by confidence (descending)
     */
    fun detect(bitmap: Bitmap): List<Detection> {
        val sess = session ?: throw IllegalStateException("Session not loaded, call ensureLoaded()")
        val anch = anchors ?: throw IllegalStateException("Anchors not loaded, call loadAnchors()")

        // Preprocess: resize to 320x320, normalize to [0,1], CHW format
        val resized = Bitmap.createScaledBitmap(bitmap, MODEL_SIZE, MODEL_SIZE, true)
        val inputData = FloatArray(3 * MODEL_SIZE * MODEL_SIZE)
        val pixels = IntArray(MODEL_SIZE * MODEL_SIZE)
        resized.getPixels(pixels, 0, MODEL_SIZE, 0, 0, MODEL_SIZE, MODEL_SIZE)

        for (i in pixels.indices) {
            val pixel = pixels[i]
            inputData[i] = Color.red(pixel) / 255f
            inputData[MODEL_SIZE * MODEL_SIZE + i] = Color.green(pixel) / 255f
            inputData[2 * MODEL_SIZE * MODEL_SIZE + i] = Color.blue(pixel) / 255f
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
            parseDetections(results, anch)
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

    /**
     * Parse raw model outputs: decode box regressions with anchors, apply softmax, filter + NMS.
     */
    private fun parseDetections(
        results: OrtSession.Result,
        anchors: FloatArray,
    ): List<Detection> {
        // cls_logits: [1, NUM_ANCHORS, 91]
        val clsRaw = flattenOutput(results[0].value, (results[0] as OnnxTensor).info.shape)
        // bbox_regression: [1, NUM_ANCHORS, 4]
        val boxRaw = flattenOutput(results[1].value, (results[1] as OnnxTensor).info.shape)

        val detections = mutableListOf<Detection>()

        for (a in 0 until NUM_ANCHORS) {
            // Find best non-background class via max logit (skip index 0 = background)
            var bestClass = -1
            var bestLogit = Float.NEGATIVE_INFINITY
            val logitOffset = a * NUM_CLASSES
            for (c in 1 until NUM_CLASSES) {
                val logit = clsRaw[logitOffset + c]
                if (logit > bestLogit) {
                    bestLogit = logit
                    bestClass = c
                }
            }

            // Quick sigmoid-like check: if best logit is very negative, skip softmax
            // For softmax, P(best) ≈ exp(best) / (sum of exp), skip if clearly low
            val bgLogit = clsRaw[logitOffset]
            if (bestLogit < bgLogit - 3f) continue // background dominates, skip

            // Compute softmax score for best class vs background (two-class approx for speed)
            val maxLogit = max(bestLogit, bgLogit)
            val expBest = exp((bestLogit - maxLogit).toDouble()).toFloat()
            val expBg = exp((bgLogit - maxLogit).toDouble()).toFloat()
            // Include a rough sum of other classes (approximate with just these two for speed)
            val score = expBest / (expBest + expBg + 1e-6f)

            if (score < confidenceThreshold) continue

            // Decode box regression using SSD box coding
            // Anchors are xyxy in pixel coords (320x320)
            val ai = a * 4
            val anchorX1 = anchors[ai]
            val anchorY1 = anchors[ai + 1]
            val anchorX2 = anchors[ai + 2]
            val anchorY2 = anchors[ai + 3]

            val anchorW = anchorX2 - anchorX1
            val anchorH = anchorY2 - anchorY1
            val anchorCx = anchorX1 + 0.5f * anchorW
            val anchorCy = anchorY1 + 0.5f * anchorH

            // SSD box coding weights: (10, 10, 5, 5)
            val bi = a * 4
            val dx = boxRaw[bi] / 10f
            val dy = boxRaw[bi + 1] / 10f
            val dw = boxRaw[bi + 2] / 5f
            val dh = boxRaw[bi + 3] / 5f

            val predCx = dx * anchorW + anchorCx
            val predCy = dy * anchorH + anchorCy
            val predW = exp(dw.toDouble()).toFloat() * anchorW
            val predH = exp(dh.toDouble()).toFloat() * anchorH

            // Convert to normalized [0,1] coordinates
            val x1 = ((predCx - 0.5f * predW) / MODEL_SIZE).coerceIn(0f, 1f)
            val y1 = ((predCy - 0.5f * predH) / MODEL_SIZE).coerceIn(0f, 1f)
            val x2 = ((predCx + 0.5f * predW) / MODEL_SIZE).coerceIn(0f, 1f)
            val y2 = ((predCy + 0.5f * predH) / MODEL_SIZE).coerceIn(0f, 1f)

            if (x2 > x1 && y2 > y1) {
                val labelName = if (bestClass in COCO_LABELS.indices) COCO_LABELS[bestClass] else "unknown"
                detections.add(Detection(
                    label = labelName,
                    labelIndex = bestClass,
                    confidence = score,
                    bbox = RectF(x1, y1, x2, y2),
                ))
            }
        }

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
