package com.dronestitch.ml

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class KeypointDescriptors(
    val keypoints: FloatArray,   // [N, 2] flattened (x, y pairs)
    val descriptors: FloatArray, // [N, 256] flattened
    val scores: FloatArray,      // [N]
    val count: Int,
)

/**
 * Post-processes raw SuperPoint CNN output into keypoints + descriptors.
 *
 * Steps:
 * 1. Softmax over 65 channels (64 cells + 1 dustbin)
 * 2. Remove dustbin, pixel-shuffle to full resolution heatmap
 * 3. NMS with configurable radius
 * 4. Extract top-K keypoints
 * 5. Bilinear interpolation to sample descriptors at keypoint locations
 * 6. L2 normalize descriptors
 *
 * Reference: AutoPano360/autopano/coreml_features.py
 */
class SuperPointPostProcessor(
    private val threshold: Float = 0.005f,
    private val nmsRadius: Int = 4,
    private val maxKeypoints: Int = 1024,
) {

    fun process(raw: RawSuperPointOutput): KeypointDescriptors {
        val scores = raw.scores
        val descriptors = raw.descriptors
        val scoresShape = raw.scoresShape  // [1, 65, H8, W8]
        val descShape = raw.descriptorsShape // [1, 256, H8, W8]

        val h8 = scoresShape[2].toInt()
        val w8 = scoresShape[3].toInt()
        val fullH = h8 * 8
        val fullW = w8 * 8

        // Step 1: Softmax over 65 channels
        val heatmap = softmaxAndShuffle(scores, h8, w8)

        // Step 2: NMS
        val maxFiltered = maxFilter(heatmap, fullH, fullW, nmsRadius)

        // Step 3: Extract keypoints above threshold
        val kpList = mutableListOf<Triple<Float, Float, Float>>() // x, y, score
        for (y in 0 until fullH) {
            for (x in 0 until fullW) {
                val idx = y * fullW + x
                val score = heatmap[idx]
                if (score > threshold && score == maxFiltered[idx]) {
                    kpList.add(Triple(x.toFloat(), y.toFloat(), score))
                }
            }
        }

        // Step 4: Sort by score and take top-K
        kpList.sortByDescending { it.third }
        val selected = if (kpList.size > maxKeypoints) kpList.subList(0, maxKeypoints) else kpList
        val count = selected.size

        if (count == 0) {
            return KeypointDescriptors(FloatArray(0), FloatArray(0), FloatArray(0), 0)
        }

        // Step 5: Sample descriptors via bilinear interpolation
        val kpArray = FloatArray(count * 2)
        val scoreArray = FloatArray(count)
        val descArray = FloatArray(count * 256)

        val descChannels = descShape[1].toInt() // 256
        val descH = descShape[2].toInt()
        val descW = descShape[3].toInt()

        for (i in selected.indices) {
            val (kx, ky, ks) = selected[i]
            // Scale keypoints back to original image coordinates
            kpArray[i * 2] = kx * raw.scaleX
            kpArray[i * 2 + 1] = ky * raw.scaleY
            scoreArray[i] = ks

            // Bilinear interpolation in descriptor map
            val dxf = kx / fullW * descW
            val dyf = ky / fullH * descH

            val x0 = dxf.toInt().coerceIn(0, descW - 1)
            val y0 = dyf.toInt().coerceIn(0, descH - 1)
            val x1 = min(x0 + 1, descW - 1)
            val y1 = min(y0 + 1, descH - 1)

            val wx = dxf - x0
            val wy = dyf - y0

            // Sample 256 descriptor channels
            var normSq = 0f
            for (c in 0 until descChannels) {
                // descriptors layout: [1, C, H, W] -> offset = c * descH * descW + y * descW + x
                val d00 = descriptors[c * descH * descW + y0 * descW + x0]
                val d01 = descriptors[c * descH * descW + y0 * descW + x1]
                val d10 = descriptors[c * descH * descW + y1 * descW + x0]
                val d11 = descriptors[c * descH * descW + y1 * descW + x1]

                val value = d00 * (1 - wx) * (1 - wy) +
                        d01 * wx * (1 - wy) +
                        d10 * (1 - wx) * wy +
                        d11 * wx * wy

                descArray[i * descChannels + c] = value
                normSq += value * value
            }

            // L2 normalize
            val norm = sqrt(normSq) + 1e-8f
            for (c in 0 until descChannels) {
                descArray[i * descChannels + c] /= norm
            }
        }

        return KeypointDescriptors(kpArray, descArray, scoreArray, count)
    }

    /**
     * Softmax over 65 channels, remove dustbin, pixel shuffle to full resolution.
     * Input: [1, 65, H/8, W/8] flattened
     * Output: [H, W] heatmap
     */
    private fun softmaxAndShuffle(scores: FloatArray, h8: Int, w8: Int): FloatArray {
        val fullH = h8 * 8
        val fullW = w8 * 8
        val heatmap = FloatArray(fullH * fullW)

        // For each spatial position, compute softmax over 65 channels
        for (y in 0 until h8) {
            for (x in 0 until w8) {
                // Gather 65 scores at this position
                val channelScores = FloatArray(65)
                var maxVal = Float.NEGATIVE_INFINITY
                for (c in 0 until 65) {
                    val idx = c * h8 * w8 + y * w8 + x
                    channelScores[c] = scores[idx]
                    if (channelScores[c] > maxVal) maxVal = channelScores[c]
                }

                // Softmax with numerical stability
                var sumExp = 0f
                for (c in 0 until 65) {
                    channelScores[c] = exp(channelScores[c] - maxVal)
                    sumExp += channelScores[c]
                }
                for (c in 0 until 65) {
                    channelScores[c] /= sumExp
                }

                // Pixel shuffle: distribute 64 channels (8x8) to full resolution
                // Channel index c maps to local position (c / 8, c % 8)
                for (c in 0 until 64) {
                    val localY = c / 8
                    val localX = c % 8
                    val outY = y * 8 + localY
                    val outX = x * 8 + localX
                    heatmap[outY * fullW + outX] = channelScores[c]
                }
            }
        }

        return heatmap
    }

    /**
     * Max filter (NMS). For each pixel, compute max in (2*radius+1) x (2*radius+1) neighborhood.
     */
    private fun maxFilter(input: FloatArray, h: Int, w: Int, radius: Int): FloatArray {
        val output = FloatArray(h * w)

        // Separable max filter for efficiency
        val temp = FloatArray(h * w)

        // Horizontal pass
        for (y in 0 until h) {
            for (x in 0 until w) {
                var maxVal = Float.NEGATIVE_INFINITY
                for (dx in -radius..radius) {
                    val nx = x + dx
                    if (nx in 0 until w) {
                        maxVal = max(maxVal, input[y * w + nx])
                    }
                }
                temp[y * w + x] = maxVal
            }
        }

        // Vertical pass
        for (y in 0 until h) {
            for (x in 0 until w) {
                var maxVal = Float.NEGATIVE_INFINITY
                for (dy in -radius..radius) {
                    val ny = y + dy
                    if (ny in 0 until h) {
                        maxVal = max(maxVal, temp[ny * w + x])
                    }
                }
                output[y * w + x] = maxVal
            }
        }

        return output
    }
}
