package com.dronestitch.stitching

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import android.util.Log
import com.dronestitch.ml.Detection
import com.dronestitch.ml.DetectionInference
import kotlin.math.abs
import kotlin.math.max

private const val TAG = "SemanticAnalyzer"

/**
 * Camera view angle determined by semantic content analysis.
 */
enum class ViewAngle {
    /** Normal horizontal shooting — sky above, ground below. */
    HORIZONTAL,
    /** Looking upward — sky dominates center/lower regions. */
    UPWARD,
    /** Looking downward — ground dominates center/upper regions. */
    DOWNWARD,
    /** Cannot determine orientation. */
    UNKNOWN,
}

/**
 * Semantic region label for a keypoint or image region.
 */
enum class SemanticRegion {
    SKY,
    GROUND,
    BUILDING,
    VEGETATION,
    WATER,
    FOREGROUND_OBJECT,  // person, car, etc.
    BACKGROUND,
}

/**
 * Complete semantic analysis result for a single image.
 */
data class ImageSemantics(
    val viewAngle: ViewAngle,
    val detections: List<Detection>,
    val skyFraction: Float,         // fraction of image that is sky (0-1)
    val groundFraction: Float,      // fraction of image that is ground (0-1)
    val skyRegion: RectF?,          // bounding box of sky region (normalized)
    val groundRegion: RectF?,       // bounding box of ground region (normalized)
    val hasImportantObjects: Boolean,
    val sceneDescription: String,
)

/**
 * Semantic analysis engine combining:
 * 1. Object detection (MobileNet-SSD on NPU) for foreground objects
 * 2. Color/brightness-based sky and ground detection (lightweight, no extra model)
 * 3. View angle classification from combined evidence
 *
 * This enables:
 * - Automatic image orientation for stitching order
 * - Semantic-constrained feature matching (reduce mismatches)
 * - Smart seam line placement (avoid cutting important objects)
 */
class SemanticAnalyzer(
    private val detector: DetectionInference,
) {

    /**
     * Perform full semantic analysis on a single image.
     */
    fun analyze(bitmap: Bitmap): ImageSemantics {
        // Step 1: Object detection (NPU)
        val detections = try {
            detector.detect(bitmap)
        } catch (e: Exception) {
            Log.w(TAG, "Detection failed: ${e.message}")
            emptyList()
        }

        // Step 2: Sky/ground detection (color-based heuristic)
        val skyInfo = detectSkyRegion(bitmap)
        val groundInfo = detectGroundRegion(bitmap)

        // Step 3: View angle classification
        val viewAngle = classifyViewAngle(detections, skyInfo, groundInfo)

        // Step 4: Build scene description
        val hasImportant = detections.any { it.label in DetectionInference.IMPORTANT_LABELS }
        val topLabels = detections.take(5).joinToString(", ") { "${it.label}(${(it.confidence * 100).toInt()}%)" }

        val description = buildString {
            append(when (viewAngle) {
                ViewAngle.HORIZONTAL -> "Horizontal"
                ViewAngle.UPWARD -> "Looking up"
                ViewAngle.DOWNWARD -> "Looking down"
                ViewAngle.UNKNOWN -> "Unknown angle"
            })
            if (skyInfo.first > 0.05f) append(", sky ${(skyInfo.first * 100).toInt()}%")
            if (groundInfo.first > 0.05f) append(", ground ${(groundInfo.first * 100).toInt()}%")
            if (detections.isNotEmpty()) append(", objects: $topLabels")
        }

        Log.d(TAG, "Image analysis: $description")

        return ImageSemantics(
            viewAngle = viewAngle,
            detections = detections,
            skyFraction = skyInfo.first,
            groundFraction = groundInfo.first,
            skyRegion = skyInfo.second,
            groundRegion = groundInfo.second,
            hasImportantObjects = hasImportant,
            sceneDescription = description,
        )
    }

    /**
     * Assign a semantic region label to a keypoint based on image semantics.
     *
     * @param kpX Normalized keypoint X coordinate (0-1)
     * @param kpY Normalized keypoint Y coordinate (0-1)
     * @param semantics Pre-computed image semantics
     * @return Semantic region label
     */
    fun labelKeypoint(kpX: Float, kpY: Float, semantics: ImageSemantics): SemanticRegion {
        // Check if keypoint falls inside any detected object
        for (det in semantics.detections) {
            if (det.bbox.contains(kpX, kpY)) {
                return when {
                    det.label in DetectionInference.IMPORTANT_LABELS -> SemanticRegion.FOREGROUND_OBJECT
                    det.label in setOf("potted_plant") -> SemanticRegion.VEGETATION
                    else -> SemanticRegion.FOREGROUND_OBJECT
                }
            }
        }

        // Check sky region
        semantics.skyRegion?.let { sky ->
            if (sky.contains(kpX, kpY)) return SemanticRegion.SKY
        }

        // Check ground region
        semantics.groundRegion?.let { ground ->
            if (ground.contains(kpX, kpY)) return SemanticRegion.GROUND
        }

        // Fallback: use vertical position heuristic
        return when {
            kpY < 0.25f && semantics.viewAngle == ViewAngle.HORIZONTAL -> SemanticRegion.SKY
            kpY > 0.75f && semantics.viewAngle == ViewAngle.HORIZONTAL -> SemanticRegion.GROUND
            else -> SemanticRegion.BACKGROUND
        }
    }

    /**
     * Batch-label all keypoints for an image.
     *
     * @param keypoints FloatArray of [N*2] (x, y pairs in pixel coordinates)
     * @param count Number of keypoints
     * @param imageWidth Source image width
     * @param imageHeight Source image height
     * @param semantics Pre-computed semantics
     * @return Array of SemanticRegion labels, one per keypoint
     */
    fun labelAllKeypoints(
        keypoints: FloatArray,
        count: Int,
        imageWidth: Int,
        imageHeight: Int,
        semantics: ImageSemantics,
    ): Array<SemanticRegion> {
        return Array(count) { i ->
            val kpX = keypoints[i * 2] / imageWidth
            val kpY = keypoints[i * 2 + 1] / imageHeight
            labelKeypoint(kpX, kpY, semantics)
        }
    }

    // --- View Angle Classification ---

    private fun classifyViewAngle(
        detections: List<Detection>,
        skyInfo: Pair<Float, RectF?>,
        groundInfo: Pair<Float, RectF?>,
    ): ViewAngle {
        val (skyFraction, skyRegion) = skyInfo
        val (groundFraction, groundRegion) = groundInfo

        // Evidence from sky position
        if (skyRegion != null && skyFraction > 0.1f) {
            val skyCenterY = skyRegion.centerY()
            return when {
                // Sky in upper third → horizontal shot
                skyCenterY < 0.35f -> ViewAngle.HORIZONTAL
                // Sky in middle → looking up (tilted camera)
                skyCenterY in 0.35f..0.65f -> ViewAngle.UPWARD
                // Sky in lower region → very tilted upward
                skyCenterY > 0.65f -> ViewAngle.UPWARD
                else -> ViewAngle.UNKNOWN
            }
        }

        // Evidence from ground-level objects
        if (groundRegion != null && groundFraction > 0.1f) {
            val groundCenterY = groundRegion.centerY()
            return when {
                // Ground in lower third → horizontal
                groundCenterY > 0.65f -> ViewAngle.HORIZONTAL
                // Ground in middle → looking down
                groundCenterY in 0.35f..0.65f -> ViewAngle.DOWNWARD
                // Ground in upper region → very tilted downward
                groundCenterY < 0.35f -> ViewAngle.DOWNWARD
                else -> ViewAngle.UNKNOWN
            }
        }

        // Evidence from detected objects' vertical distribution
        if (detections.size >= 3) {
            val avgObjY = detections.map { it.bbox.centerY() }.average().toFloat()

            // Ground-level objects should appear in lower half for horizontal shots
            val groundLevelObjs = detections.filter { it.label in DetectionInference.GROUND_LABELS }
            if (groundLevelObjs.isNotEmpty()) {
                val avgGroundY = groundLevelObjs.map { it.bbox.centerY() }.average().toFloat()
                return when {
                    avgGroundY > 0.6f -> ViewAngle.HORIZONTAL
                    avgGroundY < 0.4f -> ViewAngle.DOWNWARD
                    else -> ViewAngle.HORIZONTAL
                }
            }

            // Elevated objects should appear in upper half for horizontal shots
            val elevatedObjs = detections.filter { it.label in DetectionInference.ELEVATED_LABELS }
            if (elevatedObjs.isNotEmpty()) {
                val avgElevY = elevatedObjs.map { it.bbox.centerY() }.average().toFloat()
                return when {
                    avgElevY < 0.4f -> ViewAngle.HORIZONTAL
                    avgElevY > 0.6f -> ViewAngle.UPWARD
                    else -> ViewAngle.HORIZONTAL
                }
            }
        }

        // No strong evidence
        return ViewAngle.UNKNOWN
    }

    // --- Sky/Ground Color-Based Detection ---

    /**
     * Detect sky region using color analysis (HSV blue/white detection).
     * Returns (fraction, bounding box) of sky pixels.
     */
    private fun detectSkyRegion(bitmap: Bitmap): Pair<Float, RectF?> {
        val sampleSize = 8 // Sample every 8th pixel for speed
        val w = bitmap.width
        val h = bitmap.height
        val totalSamples = (w / sampleSize) * (h / sampleSize)

        var skyPixels = 0
        var minX = w; var maxX = 0; var minY = h; var maxY = 0

        for (y in 0 until h step sampleSize) {
            for (x in 0 until w step sampleSize) {
                val pixel = bitmap.getPixel(x, y)
                if (isSkyPixel(pixel)) {
                    skyPixels++
                    minX = minOf(minX, x)
                    maxX = maxOf(maxX, x)
                    minY = minOf(minY, y)
                    maxY = maxOf(maxY, y)
                }
            }
        }

        val fraction = skyPixels.toFloat() / totalSamples
        if (fraction < 0.03f || minX >= maxX || minY >= maxY) {
            return 0f to null
        }

        val bbox = RectF(
            minX.toFloat() / w, minY.toFloat() / h,
            maxX.toFloat() / w, maxY.toFloat() / h,
        )

        return fraction to bbox
    }

    /**
     * Detect ground region using color analysis (brown/gray/green in lower regions).
     */
    private fun detectGroundRegion(bitmap: Bitmap): Pair<Float, RectF?> {
        val sampleSize = 8
        val w = bitmap.width
        val h = bitmap.height
        // Only check lower 70% of image for ground
        val startY = (h * 0.3).toInt()
        val totalSamples = (w / sampleSize) * ((h - startY) / sampleSize)

        var groundPixels = 0
        var minX = w; var maxX = 0; var minY = h; var maxY = 0

        for (y in startY until h step sampleSize) {
            for (x in 0 until w step sampleSize) {
                val pixel = bitmap.getPixel(x, y)
                if (isGroundPixel(pixel)) {
                    groundPixels++
                    minX = minOf(minX, x)
                    maxX = maxOf(maxX, x)
                    minY = minOf(minY, y)
                    maxY = maxOf(maxY, y)
                }
            }
        }

        val fraction = if (totalSamples > 0) groundPixels.toFloat() / totalSamples else 0f
        if (fraction < 0.05f || minX >= maxX || minY >= maxY) {
            return 0f to null
        }

        val bbox = RectF(
            minX.toFloat() / w, minY.toFloat() / h,
            maxX.toFloat() / w, maxY.toFloat() / h,
        )

        return fraction to bbox
    }

    private fun isSkyPixel(pixel: Int): Boolean {
        val r = Color.red(pixel)
        val g = Color.green(pixel)
        val b = Color.blue(pixel)

        // Convert to HSV
        val hsv = FloatArray(3)
        Color.RGBToHSV(r, g, b, hsv)
        val hue = hsv[0]
        val sat = hsv[1]
        val value = hsv[2]

        // Sky: blue hue (180-240°) with moderate saturation, or very bright/white
        val isBlue = hue in 180f..250f && sat in 0.1f..0.8f && value > 0.4f
        // White/overcast sky: low saturation, high brightness
        val isWhiteSky = sat < 0.15f && value > 0.7f
        // Light blue/gray sky
        val isLightBlue = hue in 180f..230f && sat < 0.3f && value > 0.6f

        return isBlue || isWhiteSky || isLightBlue
    }

    private fun isGroundPixel(pixel: Int): Boolean {
        val r = Color.red(pixel)
        val g = Color.green(pixel)
        val b = Color.blue(pixel)

        val hsv = FloatArray(3)
        Color.RGBToHSV(r, g, b, hsv)
        val hue = hsv[0]
        val sat = hsv[1]
        val value = hsv[2]

        // Brown/earth tones: hue 20-50°, moderate saturation
        val isBrown = hue in 15f..55f && sat in 0.15f..0.7f && value in 0.15f..0.7f
        // Gray concrete/asphalt: low saturation, medium brightness
        val isGray = sat < 0.15f && value in 0.2f..0.55f
        // Green vegetation (grass/fields)
        val isGreen = hue in 60f..160f && sat in 0.15f..0.8f && value in 0.15f..0.7f

        return isBrown || isGray || isGreen
    }
}
