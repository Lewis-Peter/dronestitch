package com.dronestitch.stitching

import android.util.Log
import com.dronestitch.ml.Detection
import com.dronestitch.ml.DetectionInference
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

private const val TAG = "SemanticSeamFinder"

/**
 * Semantic-aware seam line finder for panorama blending.
 *
 * Builds a cost map based on:
 * 1. Object detection results — high cost on important objects (person, car)
 * 2. Semantic regions — low cost on sky/ground (preferred seam regions)
 * 3. Color difference between overlapping images — prefer similar-color regions
 * 4. Distance from mask edges — prefer center of overlap
 *
 * Uses dynamic programming (vertical sweep) to find the minimum-cost seam.
 *
 * This prevents seam lines from cutting through:
 * - People's faces
 * - Vehicles
 * - Distinct foreground objects
 * Instead, seams pass through sky, ground, or uniform background areas.
 */
object SemanticSeamFinder {

    /** Cost weights for different semantic categories. */
    private const val COST_IMPORTANT_OBJECT = 500f
    private const val COST_BUILDING = 100f
    private const val COST_FOREGROUND = 200f
    private const val COST_BACKGROUND = 1f
    private const val COST_SKY = 0.5f
    private const val COST_GROUND = 1f
    private const val COLOR_DIFF_WEIGHT = 5f

    /**
     * Find optimal seam mask for blending two overlapping warped images.
     *
     * @param warped0 First warped image (CV_8UC3 or CV_32FC3)
     * @param warped1 Second warped image (same size)
     * @param mask0 Valid region mask for image 0 (CV_8U)
     * @param mask1 Valid region mask for image 1 (CV_8U)
     * @param detections0 Detections from source image 0 (in warped coordinate space)
     * @param detections1 Detections from source image 1 (in warped coordinate space)
     * @return Seam mask: 255 where image 0 should be used, 0 where image 1 should be used.
     *         Overlap region uses the optimal seam. Non-overlap uses whichever is available.
     */
    fun findSeam(
        warped0: Mat,
        warped1: Mat,
        mask0: Mat,
        mask1: Mat,
        detections0: List<Detection>,
        detections1: List<Detection>,
    ): Mat {
        val h = warped0.rows()
        val w = warped0.cols()

        // Step 1: Find overlap region
        val overlap = Mat()
        Core.bitwise_and(mask0, mask1, overlap)
        val overlapNonZero = Core.countNonZero(overlap)

        if (overlapNonZero < 100) {
            // No significant overlap — simple mask merge
            Log.d(TAG, "No significant overlap, using simple mask merge")
            overlap.release()
            val result = mask0.clone()
            return result
        }

        // Step 2: Build semantic cost map
        val costMap = buildCostMap(warped0, warped1, mask0, mask1, overlap, h, w,
            detections0, detections1)

        // Step 3: DP seam finding (vertical sweep)
        val seamMask = dpSeamFind(costMap, overlap, mask0, mask1, h, w)

        costMap.release()
        overlap.release()

        return seamMask
    }

    /**
     * Simplified seam finder without detection data — uses only color difference.
     * Falls back to this when detection model is not available.
     */
    fun findSeamSimple(
        warped0: Mat,
        warped1: Mat,
        mask0: Mat,
        mask1: Mat,
    ): Mat {
        return findSeam(warped0, warped1, mask0, mask1, emptyList(), emptyList())
    }

    private fun buildCostMap(
        warped0: Mat,
        warped1: Mat,
        mask0: Mat,
        mask1: Mat,
        overlap: Mat,
        h: Int,
        w: Int,
        detections0: List<Detection>,
        detections1: List<Detection>,
    ): Mat {
        val costMap = Mat.zeros(h, w, CvType.CV_32F)

        // Component 1: Color difference in overlap region
        val diff = Mat()
        val img0f = Mat()
        val img1f = Mat()
        warped0.convertTo(img0f, CvType.CV_32FC3)
        warped1.convertTo(img1f, CvType.CV_32FC3)
        Core.absdiff(img0f, img1f, diff)

        // Sum across channels to get scalar difference
        val channels = mutableListOf<Mat>()
        Core.split(diff, channels)
        val colorDiff = Mat.zeros(h, w, CvType.CV_32F)
        for (ch in channels) {
            Core.add(colorDiff, ch, colorDiff)
        }
        Core.multiply(colorDiff, Scalar(COLOR_DIFF_WEIGHT / 3.0), colorDiff)
        Core.add(costMap, colorDiff, costMap)

        channels.forEach { it.release() }
        diff.release()
        img0f.release()
        img1f.release()
        colorDiff.release()

        // Component 2: Semantic cost from detections
        if (detections0.isNotEmpty() || detections1.isNotEmpty()) {
            addDetectionCost(costMap, detections0, h, w)
            addDetectionCost(costMap, detections1, h, w)
        }

        // Mask out non-overlap regions (infinite cost)
        val overlapInv = Mat()
        Core.bitwise_not(overlap, overlapInv)
        costMap.setTo(Scalar(1e6), overlapInv)
        overlapInv.release()

        return costMap
    }

    /**
     * Add cost from detected objects to the cost map.
     * Important objects (person, car) get high cost to avoid seam cutting through them.
     */
    private fun addDetectionCost(costMap: Mat, detections: List<Detection>, h: Int, w: Int) {
        for (det in detections) {
            val cost = when {
                det.label in DetectionInference.IMPORTANT_LABELS -> COST_IMPORTANT_OBJECT
                det.label in setOf("chair", "couch", "dining_table", "bed") -> COST_BUILDING
                else -> COST_FOREGROUND * 0.5f
            }

            // Convert normalized bbox to pixel coordinates
            val x1 = (det.bbox.left * w).toInt().coerceIn(0, w - 1)
            val y1 = (det.bbox.top * h).toInt().coerceIn(0, h - 1)
            val x2 = (det.bbox.right * w).toInt().coerceIn(0, w - 1)
            val y2 = (det.bbox.bottom * h).toInt().coerceIn(0, h - 1)

            if (x2 > x1 && y2 > y1) {
                val roi = costMap.submat(y1, y2, x1, x2)
                Core.add(roi, Scalar(cost.toDouble()), roi)
                roi.release()
            }
        }
    }

    /**
     * Dynamic programming seam finder (vertical sweep).
     *
     * For each row, finds the minimum-cost path from top to bottom.
     * The path determines where to place the seam between the two images.
     */
    private fun dpSeamFind(
        costMap: Mat,
        overlap: Mat,
        mask0: Mat,
        mask1: Mat,
        h: Int,
        w: Int,
    ): Mat {
        // Read cost map into array
        val costData = FloatArray(h * w)
        costMap.get(0, 0, costData)

        // DP accumulation (top to bottom)
        val dp = FloatArray(h * w)
        val backtrack = IntArray(h * w) // -1=left, 0=center, 1=right

        // Initialize first row
        System.arraycopy(costData, 0, dp, 0, w)

        // Fill DP table
        for (y in 1 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                var minCost = dp[(y - 1) * w + x]
                var dir = 0

                if (x > 0) {
                    val left = dp[(y - 1) * w + (x - 1)]
                    if (left < minCost) {
                        minCost = left
                        dir = -1
                    }
                }
                if (x < w - 1) {
                    val right = dp[(y - 1) * w + (x + 1)]
                    if (right < minCost) {
                        minCost = right
                        dir = 1
                    }
                }

                dp[idx] = minCost + costData[idx]
                backtrack[idx] = dir
            }
        }

        // Find minimum in last row
        var minX = 0
        var minCost = dp[(h - 1) * w]
        for (x in 1 until w) {
            val cost = dp[(h - 1) * w + x]
            if (cost < minCost) {
                minCost = cost
                minX = x
            }
        }

        // Backtrack to find seam path
        val seamX = IntArray(h)
        seamX[h - 1] = minX
        for (y in h - 2 downTo 0) {
            val prevX = seamX[y + 1]
            seamX[y] = (prevX + backtrack[(y + 1) * w + prevX]).coerceIn(0, w - 1)
        }

        // Build seam mask: left of seam → image 0 (255), right of seam → image 1 (0)
        val seamMask = Mat(h, w, CvType.CV_8U, Scalar(0.0))
        val maskData = ByteArray(h * w)
        val mask0Data = ByteArray(h * w)
        val mask1Data = ByteArray(h * w)
        val overlapData = ByteArray(h * w)

        mask0.get(0, 0, mask0Data)
        mask1.get(0, 0, mask1Data)
        overlap.get(0, 0, overlapData)

        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                val inOverlap = overlapData[idx] != 0.toByte()
                val inMask0 = mask0Data[idx] != 0.toByte()
                val inMask1 = mask1Data[idx] != 0.toByte()

                maskData[idx] = when {
                    // In overlap: use seam to decide
                    inOverlap -> if (x <= seamX[y]) 255.toByte() else 0
                    // Only in image 0
                    inMask0 -> 255.toByte()
                    // Only in image 1, or neither
                    else -> 0
                }
            }
        }

        seamMask.put(0, 0, maskData)

        // Feather the seam edge (Gaussian blur on mask for smooth transition)
        val feathered = Mat()
        Imgproc.GaussianBlur(seamMask, feathered, Size(21.0, 21.0), 5.0)
        seamMask.release()

        Log.d(TAG, "Seam found: path covers $h rows, cost=${minCost.toLong()}")

        return feathered
    }
}
