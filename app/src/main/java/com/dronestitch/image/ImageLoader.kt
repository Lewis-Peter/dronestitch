package com.dronestitch.image

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.util.Log
import androidx.exifinterface.media.ExifInterface
import kotlin.math.max
import kotlin.math.min

private const val TAG = "ImageLoader"

/** Maximum edge length for stitching resolution. */
private const val STITCH_MAX_EDGE = 4000

/** Feature extraction resolution (matches ONNX model input aspect ratio). */
const val FEATURE_WIDTH = 640
const val FEATURE_HEIGHT = 480

class ImageLoader(private val contentResolver: ContentResolver) {

    val exifExtractor = ExifExtractor(contentResolver)

    /**
     * Load a bitmap from a content URI at stitching resolution.
     * Applies EXIF rotation and downsamples to fit within [STITCH_MAX_EDGE].
     */
    fun loadForStitching(uri: Uri): Bitmap? {
        return try {
            val (width, height) = getImageDimensions(uri) ?: return null
            val maxEdge = max(width, height)
            val sampleSize = calculateInSampleSize(maxEdge, STITCH_MAX_EDGE)

            val opts = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }

            val bitmap = contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, opts)
            } ?: return null

            applyExifRotation(uri, bitmap)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load image for stitching: $uri", e)
            null
        }
    }

    /**
     * Load a bitmap at feature extraction resolution (640x480).
     */
    fun loadForFeatures(uri: Uri): Bitmap? {
        return try {
            val full = loadForStitching(uri) ?: return null
            val result = Bitmap.createScaledBitmap(full, FEATURE_WIDTH, FEATURE_HEIGHT, true)
            if (result !== full) full.recycle()
            result
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load image for features: $uri", e)
            null
        }
    }

    /**
     * Load a thumbnail for UI display.
     */
    fun loadThumbnail(uri: Uri, targetSize: Int = 256): Bitmap? {
        return try {
            val (width, height) = getImageDimensions(uri) ?: return null
            val maxEdge = max(width, height)
            val sampleSize = calculateInSampleSize(maxEdge, targetSize)

            val opts = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }

            val bitmap = contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, opts)
            } ?: return null

            applyExifRotation(uri, bitmap)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load thumbnail: $uri", e)
            null
        }
    }

    private fun getImageDimensions(uri: Uri): Pair<Int, Int>? {
        val opts = BitmapFactory.Options().apply {
            inJustDecodeBounds = true
        }
        contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, opts)
        }
        if (opts.outWidth <= 0 || opts.outHeight <= 0) return null
        return opts.outWidth to opts.outHeight
    }

    private fun calculateInSampleSize(currentMaxEdge: Int, targetMaxEdge: Int): Int {
        var sampleSize = 1
        while (currentMaxEdge / (sampleSize * 2) >= targetMaxEdge) {
            sampleSize *= 2
        }
        return sampleSize
    }

    private fun applyExifRotation(uri: Uri, bitmap: Bitmap): Bitmap {
        val orientation = try {
            contentResolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }

        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f); matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f); matrix.postScale(-1f, 1f)
            }
            else -> return bitmap
        }

        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }
}
