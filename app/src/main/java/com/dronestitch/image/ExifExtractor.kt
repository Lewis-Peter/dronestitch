package com.dronestitch.image

import android.content.ContentResolver
import android.net.Uri
import android.util.Log
import androidx.exifinterface.media.ExifInterface

private const val TAG = "ExifExtractor"

data class ImageExifData(
    val focalLength: Float?,
    val focalLength35mm: Int?,
    val gpsLatitude: Double?,
    val gpsLongitude: Double?,
    val gpsAltitude: Double?,
    val orientation: Int,
    val make: String?,
    val model: String?,
    val dateTime: String?,
    val imageWidth: Int?,
    val imageHeight: Int?,
    val iso: Int?,
    val exposureTime: String?,
    val aperture: Float?,
) {
    val hasGps: Boolean get() = gpsLatitude != null && gpsLongitude != null

    /**
     * Estimate horizontal field of view from focal length and sensor data.
     * Falls back to typical drone FOV (82 degrees) if data is insufficient.
     */
    fun estimateFovH(imageWidth: Int): Float {
        // Use 35mm equivalent focal length if available
        focalLength35mm?.let { fl35 ->
            if (fl35 > 0) {
                // 35mm sensor width = 36mm
                return Math.toDegrees(2 * kotlin.math.atan(36.0 / (2.0 * fl35))).toFloat()
            }
        }

        // Heuristic: common drone cameras
        val modelLower = model?.lowercase() ?: ""
        return when {
            modelLower.contains("dji") || modelLower.contains("mavic") -> 82f
            modelLower.contains("phantom") -> 84f
            // Default for unknown cameras
            else -> 70f
        }
    }
}

class ExifExtractor(private val contentResolver: ContentResolver) {

    fun extract(uri: Uri): ImageExifData {
        return try {
            contentResolver.openInputStream(uri)?.use { stream ->
                val exif = ExifInterface(stream)
                ImageExifData(
                    focalLength = exif.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH, 0.0)
                        .takeIf { it > 0 }?.toFloat(),
                    focalLength35mm = exif.getAttributeInt(
                        ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM, 0
                    ).takeIf { it > 0 },
                    gpsLatitude = exif.latLong?.get(0),
                    gpsLongitude = exif.latLong?.get(1),
                    gpsAltitude = exif.getAltitude(Double.NaN).takeIf { !it.isNaN() },
                    orientation = exif.getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    ),
                    make = exif.getAttribute(ExifInterface.TAG_MAKE),
                    model = exif.getAttribute(ExifInterface.TAG_MODEL),
                    dateTime = exif.getAttribute(ExifInterface.TAG_DATETIME),
                    imageWidth = exif.getAttributeInt(ExifInterface.TAG_IMAGE_WIDTH, 0)
                        .takeIf { it > 0 },
                    imageHeight = exif.getAttributeInt(ExifInterface.TAG_IMAGE_LENGTH, 0)
                        .takeIf { it > 0 },
                    iso = exif.getAttributeInt(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, 0)
                        .takeIf { it > 0 },
                    exposureTime = exif.getAttribute(ExifInterface.TAG_EXPOSURE_TIME),
                    aperture = exif.getAttributeDouble(ExifInterface.TAG_F_NUMBER, 0.0)
                        .takeIf { it > 0 }?.toFloat(),
                )
            } ?: defaultExifData()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to extract EXIF from $uri: ${e.message}")
            defaultExifData()
        }
    }

    private fun defaultExifData() = ImageExifData(
        focalLength = null,
        focalLength35mm = null,
        gpsLatitude = null,
        gpsLongitude = null,
        gpsAltitude = null,
        orientation = ExifInterface.ORIENTATION_NORMAL,
        make = null,
        model = null,
        dateTime = null,
        imageWidth = null,
        imageHeight = null,
        iso = null,
        exposureTime = null,
        aperture = null,
    )
}
