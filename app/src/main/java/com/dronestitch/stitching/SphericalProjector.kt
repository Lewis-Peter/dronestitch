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
 * 2. Inverse-rotate into camera frame: xyz_cam = R^T * xyz
 * 3. Check if point is in front of camera (z > 0)
 * 4. Project to pixel: u = fx * x/z + cx, v = fy * y/z + cy
 * 5. Sample from source image using bilinear interpolation
 *
 * Reference: AutoPano360/autopano/rotation.py project_image_spherical()
 */
object SphericalProjector {

    /**
     * Project all images to equirectangular panorama and merge.
     *
     * @param bitmaps Source images
     * @param globalRotations Global rotation for each image
     * @param K Camera intrinsics
     * @param outputWidth Output panorama width
     * @param outputHeight Output panorama height
     * @param tileSize Tile size for chunked processing to avoid OOM
     * @return Pair of (panorama Mat, combined mask Mat)
     */
    fun projectAndMerge(
        bitmaps: List<Bitmap>,
        globalRotations: Map<Int, Mat>,
        K: Mat,
        outputWidth: Int = 8000,
        outputHeight: Int = 4000,
        tileSize: Int = 2000,
    ): Pair<Mat, Mat> {
        val panorama = Mat.zeros(outputHeight, outputWidth, CvType.CV_32FC3)
        val weightSum = Mat.zeros(outputHeight, outputWidth, CvType.CV_32F)

        val kData = DoubleArray(9)
        K.get(0, 0, kData)
        val fx = kData[0]; val fy = kData[4]
        val cx = kData[2]; val cy = kData[5]

        for ((idx, R) in globalRotations) {
            if (idx >= bitmaps.size) continue

            Log.d(TAG, "Projecting image $idx")

            val src = Mat()
            Utils.bitmapToMat(bitmaps[idx], src)
            val srcF = Mat()
            src.convertTo(srcF, CvType.CV_32FC3)
            src.release()

            val imgH = srcF.rows()
            val imgW = srcF.cols()

            // Inverse rotation
            val Rinv = Mat()
            Core.transpose(R, Rinv)
            val rInvData = DoubleArray(9)
            Rinv.get(0, 0, rInvData)

            // Process in tiles to avoid OOM
            for (tileY in 0 until outputHeight step tileSize) {
                val tileH = min(tileSize, outputHeight - tileY)

                for (tileX in 0 until outputWidth step tileSize) {
                    val tileW = min(tileSize, outputWidth - tileX)

                    val mapX = Mat(tileH, tileW, CvType.CV_32F)
                    val mapY = Mat(tileH, tileW, CvType.CV_32F)
                    val validMask = Mat(tileH, tileW, CvType.CV_8U)

                    val mapXData = FloatArray(tileH * tileW)
                    val mapYData = FloatArray(tileH * tileW)
                    val maskData = ByteArray(tileH * tileW)

                    for (dy in 0 until tileH) {
                        val y = tileY + dy
                        val lat = PI / 2 - y.toDouble() / outputHeight * PI

                        for (dx in 0 until tileW) {
                            val x = tileX + dx
                            val lon = x.toDouble() / outputWidth * 2 * PI - PI

                            // Spherical to Cartesian
                            val cosLat = cos(lat)
                            val sx = cosLat * sin(lon)
                            val sy = sin(lat)
                            val sz = cosLat * cos(lon)

                            // Inverse rotation to camera frame
                            val camX = rInvData[0] * sx + rInvData[1] * sy + rInvData[2] * sz
                            val camY = rInvData[3] * sx + rInvData[4] * sy + rInvData[5] * sz
                            val camZ = rInvData[6] * sx + rInvData[7] * sy + rInvData[8] * sz

                            val pixel = dy * tileW + dx

                            if (camZ > 0.01) {
                                val u = (fx * camX / camZ + cx).toFloat()
                                val v = (fy * camY / camZ + cy).toFloat()

                                if (u >= 0 && u < imgW && v >= 0 && v < imgH) {
                                    mapXData[pixel] = u
                                    mapYData[pixel] = v
                                    maskData[pixel] = 255.toByte()
                                    continue
                                }
                            }

                            mapXData[pixel] = 0f
                            mapYData[pixel] = 0f
                            maskData[pixel] = 0
                        }
                    }

                    mapX.put(0, 0, mapXData)
                    mapY.put(0, 0, mapYData)
                    validMask.put(0, 0, maskData)

                    // Remap
                    val warped = Mat()
                    Imgproc.remap(srcF, warped, mapX, mapY, Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT)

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
            Rinv.release()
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

        return result to mask
    }
}
