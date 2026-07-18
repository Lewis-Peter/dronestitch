package com.dronestitch.stitching

import android.graphics.Bitmap
import android.util.Log
import org.opencv.android.Utils
import org.opencv.core.*
import org.opencv.imgproc.Imgproc
import kotlin.math.*

private const val TAG = "SphericalProjector"

/**
 * Projects images onto an equirectangular (spherical) panorama.
 *
 * For each pixel in the output equirectangular image:
 * 1. Convert (lon, lat) -> unit sphere point (x, y, z)
 * 2. Rotate into camera frame: xyz_cam = R * xyz (R is world-to-camera)
 * 3. Check if point is in front of camera (z > 0)
 * 4. Project to pixel: u = fx * x/z + cx, v = fy * y/z + cy
 * 5. Sample from source image using Lanczos interpolation
 *
 * Optimizations:
 * - Pre-computed trig lookup tables (cos/sin for lat/lon) shared across all images
 * - Float arithmetic in the inner loop for NEON SIMD
 * - Row-by-row map construction to minimize JVM heap usage
 * - Configurable tile size to trade memory for speed
 *
 * Reference: AutoPano360/autopano/rotation.py project_image_spherical()
 */
object SphericalProjector {

    /**
     * Project all images to equirectangular panorama and merge.
     *
     * @param bitmaps Source images
     * @param globalRotations Global rotation for each image (world-to-camera)
     * @param K Camera intrinsics
     * @param outputWidth Output panorama width
     * @param outputHeight Output panorama height
     * @param tileSize Tile size for chunked processing (larger = faster but more memory)
     * @return Pair of (panorama Mat, combined mask Mat)
     */
    fun projectAndMerge(
        bitmaps: List<Bitmap>,
        globalRotations: Map<Int, Mat>,
        K: Mat,
        outputWidth: Int = 8000,
        outputHeight: Int = 4000,
        tileSize: Int = 4000,
    ): Pair<Mat, Mat> {
        val t0 = System.nanoTime()

        val panorama = Mat.zeros(outputHeight, outputWidth, CvType.CV_32FC3)
        val weightSum = Mat.zeros(outputHeight, outputWidth, CvType.CV_32F)

        val kData = DoubleArray(9)
        K.get(0, 0, kData)
        val fxF = kData[0].toFloat(); val fyF = kData[4].toFloat()
        val cxF = kData[2].toFloat(); val cyF = kData[5].toFloat()

        // Pre-compute trig lookup tables (once, shared across all images)
        // lat varies with y only; lon varies with x only
        val cosLat = FloatArray(outputHeight) { y ->
            cos(PI / 2 - y.toDouble() / outputHeight * PI).toFloat()
        }
        val sinLat = FloatArray(outputHeight) { y ->
            sin(PI / 2 - y.toDouble() / outputHeight * PI).toFloat()
        }
        val sinLon = FloatArray(outputWidth) { x ->
            sin(x.toDouble() / outputWidth * 2 * PI - PI).toFloat()
        }
        val cosLon = FloatArray(outputWidth) { x ->
            cos(x.toDouble() / outputWidth * 2 * PI - PI).toFloat()
        }

        val trigMs = (System.nanoTime() - t0) / 1_000_000
        Log.d(TAG, "Trig tables: ${outputHeight}+${outputWidth} values in ${trigMs}ms")

        // Per-image pixel budget: a normal ~68° FOV image covers ~7% of the equirectangular.
        // Skip if valid pixel count exceeds 30% of output (bad rotation covering entire sphere).
        val maxValidPixels = (outputWidth.toLong() * outputHeight * 30 / 100)

        for ((idx, R) in globalRotations) {
            if (idx >= bitmaps.size) continue
            val imgStart = System.nanoTime()

            val rgba = Mat()
            Utils.bitmapToMat(bitmaps[idx], rgba)
            val src = Mat()
            Imgproc.cvtColor(rgba, src, Imgproc.COLOR_RGBA2RGB)
            rgba.release()
            val srcF = Mat()
            src.convertTo(srcF, CvType.CV_32F)
            src.release()

            val imgH = srcF.rows()
            val imgW = srcF.cols()
            val imgWf = imgW.toFloat()
            val imgHf = imgH.toFloat()

            // R is world-to-camera; extract as Float for fast inner loop
            val rd = DoubleArray(9)
            R.get(0, 0, rd)
            val r0 = rd[0].toFloat(); val r1 = rd[1].toFloat(); val r2 = rd[2].toFloat()
            val r3 = rd[3].toFloat(); val r4 = rd[4].toFloat(); val r5 = rd[5].toFloat()
            val r6 = rd[6].toFloat(); val r7 = rd[7].toFloat(); val r8 = rd[8].toFloat()

            // Process in tiles
            var validPixelCount = 0L
            var skippedImage = false

            for (tileY in 0 until outputHeight step tileSize) {
                if (skippedImage) break
                val tileH = min(tileSize, outputHeight - tileY)

                for (tileX in 0 until outputWidth step tileSize) {
                    if (skippedImage) break
                    val tileW = min(tileSize, outputWidth - tileX)

                    val mapX = Mat(tileH, tileW, CvType.CV_32F)
                    val mapY = Mat(tileH, tileW, CvType.CV_32F)
                    val validMask = Mat(tileH, tileW, CvType.CV_8U)

                    // Build remap tables row-by-row (small JVM arrays)
                    val rowMapX = FloatArray(tileW)
                    val rowMapY = FloatArray(tileW)
                    val rowMask = ByteArray(tileW)
                    var hasAnyValid = false

                    for (dy in 0 until tileH) {
                        val y = tileY + dy
                        val cl = cosLat[y]
                        val sl = sinLat[y]

                        for (dx in 0 until tileW) {
                            val x = tileX + dx
                            val slon = sinLon[x]
                            val clon = cosLon[x]

                            // Spherical to Cartesian (pre-computed trig)
                            val sx = cl * slon
                            val sz = cl * clon
                            // sy = sl (sinLat is independent of x)

                            // World-to-camera rotation
                            val camX = r0 * sx + r1 * sl + r2 * sz
                            val camY = r3 * sx + r4 * sl + r5 * sz
                            val camZ = r6 * sx + r7 * sl + r8 * sz

                            if (camZ > 0.01f) {
                                val invZ = 1.0f / camZ
                                val u = fxF * camX * invZ + cxF
                                val v = fyF * camY * invZ + cyF

                                if (u >= 0f && u < imgWf && v >= 0f && v < imgHf) {
                                    rowMapX[dx] = u
                                    rowMapY[dx] = v
                                    rowMask[dx] = -1 // 0xFF
                                    hasAnyValid = true
                                    continue
                                }
                            }

                            rowMapX[dx] = 0f
                            rowMapY[dx] = 0f
                            rowMask[dx] = 0
                        }

                        mapX.put(dy, 0, rowMapX)
                        mapY.put(dy, 0, rowMapY)
                        validMask.put(dy, 0, rowMask)
                    }

                    // Skip tile if this image has no contribution
                    if (!hasAnyValid) {
                        mapX.release()
                        mapY.release()
                        validMask.release()
                        continue
                    }

                    validPixelCount += Core.countNonZero(validMask)
                    if (validPixelCount > maxValidPixels) {
                        Log.w(TAG, "Image $idx covers too many pixels ($validPixelCount/${outputWidth.toLong() * outputHeight}), skipping (bad rotation)")
                        mapX.release()
                        mapY.release()
                        validMask.release()
                        skippedImage = true
                        break
                    }

                    // Remap
                    val warped = Mat()
                    Imgproc.remap(srcF, warped, mapX, mapY, Imgproc.INTER_LANCZOS4, Core.BORDER_CONSTANT)

                    // Distance-based weight
                    val dist = Mat()
                    Imgproc.distanceTransform(validMask, dist, Imgproc.DIST_L2, 5)
                    Core.normalize(dist, dist, 0.0, 1.0, Core.NORM_MINMAX)

                    // Accumulate into panorama tile region
                    val panoROI = panorama.submat(tileY, tileY + tileH, tileX, tileX + tileW)
                    val weightROI = weightSum.submat(tileY, tileY + tileH, tileX, tileX + tileW)

                    val channels = mutableListOf<Mat>()
                    Core.split(warped, channels)
                    for (ch in channels) {
                        Core.multiply(ch, dist, ch)
                    }
                    val weighted = Mat()
                    Core.merge(channels, weighted)

                    Core.add(panoROI, weighted, panoROI)
                    Core.add(weightROI, dist, weightROI)

                    // Cleanup tile resources
                    mapX.release()
                    mapY.release()
                    validMask.release()
                    warped.release()
                    dist.release()
                    weighted.release()
                    channels.forEach { it.release() }
                    panoROI.release()
                    weightROI.release()
                }
            }

            srcF.release()
            val imgMs = (System.nanoTime() - imgStart) / 1_000_000
            Log.d(TAG, "Image $idx projected in ${imgMs}ms")
        }

        // Normalize by weight
        val weight3Channels = listOf(weightSum, weightSum, weightSum)
        val weight3 = Mat()
        Core.merge(weight3Channels, weight3)
        Core.add(weight3, Scalar(1e-6, 1e-6, 1e-6), weight3)
        Core.divide(panorama, weight3, panorama)
        weight3.release()

        val result = Mat()
        panorama.convertTo(result, CvType.CV_8UC3)
        panorama.release()

        // Create combined mask
        val mask = Mat()
        val threshold = Mat()
        Imgproc.threshold(weightSum, threshold, 0.001, 255.0, Imgproc.THRESH_BINARY)
        threshold.convertTo(mask, CvType.CV_8U)
        threshold.release()
        weightSum.release()

        val totalMs = (System.nanoTime() - t0) / 1_000_000
        Log.d(TAG, "Total projection: ${totalMs}ms for ${globalRotations.size} images")

        return result to mask
    }
}
