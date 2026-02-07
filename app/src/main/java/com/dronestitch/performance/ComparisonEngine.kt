package com.dronestitch.performance

import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import com.dronestitch.image.ImageLoader
import com.dronestitch.ml.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private const val TAG = "ComparisonEngine"

data class ComparisonResult(
    val npuFeatureMs: Long,
    val cpuFeatureMs: Long,
    val flannMatchMs: Long,
    val npuTotalMs: Long,
    val cpuTotalMs: Long,
    val djiEstimateMs: Long,
    val speedupVsCpu: Float,
    val speedupVsDji: Float,
    val npuKeypoints: Int,
    val cpuKeypoints: Int,
    val npuProvider: String,
    val perImageResults: List<PerImageComparison>,
)

data class PerImageComparison(
    val imageIndex: Int,
    val npuInferenceMs: Long,
    val cpuInferenceMs: Long,
    val keypointCount: Int,
)

/**
 * Runs the same pipeline on NPU and CPU to produce comparison metrics.
 * Also estimates what DJI FLY-style processing (SIFT + CPU) would take.
 */
class ComparisonEngine(
    private val imageLoader: ImageLoader,
    private val sessionManager: OnnxSessionManager,
    private val postProcessor: SuperPointPostProcessor,
    private val monitor: PerformanceMonitor,
) {

    suspend fun runComparison(
        imageUris: List<Uri>,
        modelName: String = "superpoint_int8.onnx",
    ): ComparisonResult = withContext(Dispatchers.Default) {
        val perImage = mutableListOf<PerImageComparison>()
        var totalNpuFeatureMs = 0L
        var totalCpuFeatureMs = 0L
        var totalNpuKp = 0
        var totalCpuKp = 0

        // Load all images first
        val bitmaps = imageUris.mapNotNull { imageLoader.loadForStitching(it) }
        if (bitmaps.isEmpty()) {
            return@withContext emptyComparison()
        }

        // --- NPU Run ---
        Log.i(TAG, "Running NPU benchmark (${bitmaps.size} images)...")
        val npuInference = SuperPointInference(sessionManager, modelName)
        npuInference.ensureLoaded(useNnapi = true)

        // Warmup
        npuInference.infer(bitmaps[0])

        for (i in bitmaps.indices) {
            val start = System.nanoTime()
            val raw = npuInference.infer(bitmaps[i])
            val kd = postProcessor.process(raw)
            val elapsed = (System.nanoTime() - start) / 1_000_000

            totalNpuFeatureMs += elapsed
            totalNpuKp += kd.count

            perImage.add(PerImageComparison(
                imageIndex = i,
                npuInferenceMs = elapsed,
                cpuInferenceMs = 0, // filled below
                keypointCount = kd.count,
            ))
        }
        npuInference.close()

        // --- CPU Run ---
        Log.i(TAG, "Running CPU benchmark (${bitmaps.size} images)...")
        val cpuInference = SuperPointInference(sessionManager, modelName)
        cpuInference.ensureLoaded(useNnapi = false)

        // Warmup
        cpuInference.infer(bitmaps[0])

        for (i in bitmaps.indices) {
            val start = System.nanoTime()
            val raw = cpuInference.infer(bitmaps[i])
            val kd = postProcessor.process(raw)
            val elapsed = (System.nanoTime() - start) / 1_000_000

            totalCpuFeatureMs += elapsed
            totalCpuKp += kd.count

            perImage[i] = perImage[i].copy(cpuInferenceMs = elapsed)
        }
        cpuInference.close()

        // --- FLANN matching benchmark ---
        val flannStart = System.nanoTime()
        // Re-extract features for matching test
        val npuInference2 = SuperPointInference(sessionManager, modelName)
        npuInference2.ensureLoaded(useNnapi = true)
        val features = bitmaps.map { bmp ->
            val raw = npuInference2.infer(bmp)
            postProcessor.process(raw)
        }
        npuInference2.close()

        val flannMatcher = FlannMatcher()
        var totalMatchMs = 0L
        for (i in features.indices) {
            for (j in i + 1 until features.size) {
                val mStart = System.nanoTime()
                flannMatcher.match(features[i], features[j])
                totalMatchMs += (System.nanoTime() - mStart) / 1_000_000
            }
        }

        // DJI estimation: SIFT is ~10-20x slower than SuperPoint on CPU
        // Typical DJI FLY: cloud upload + server processing
        val djiEstimateMs = totalCpuFeatureMs * 15 + totalMatchMs * 3

        val npuTotalMs = totalNpuFeatureMs + totalMatchMs
        val cpuTotalMs = totalCpuFeatureMs + totalMatchMs

        val npuInfo = sessionManager.getNpuInfo()

        ComparisonResult(
            npuFeatureMs = totalNpuFeatureMs,
            cpuFeatureMs = totalCpuFeatureMs,
            flannMatchMs = totalMatchMs,
            npuTotalMs = npuTotalMs,
            cpuTotalMs = cpuTotalMs,
            djiEstimateMs = djiEstimateMs,
            speedupVsCpu = if (npuTotalMs > 0) cpuTotalMs.toFloat() / npuTotalMs else 1f,
            speedupVsDji = if (npuTotalMs > 0) djiEstimateMs.toFloat() / npuTotalMs else 1f,
            npuKeypoints = totalNpuKp,
            cpuKeypoints = totalCpuKp,
            npuProvider = npuInfo.provider.name,
            perImageResults = perImage,
        )
    }

    private fun emptyComparison() = ComparisonResult(
        npuFeatureMs = 0,
        cpuFeatureMs = 0,
        flannMatchMs = 0,
        npuTotalMs = 0,
        cpuTotalMs = 0,
        djiEstimateMs = 0,
        speedupVsCpu = 1f,
        speedupVsDji = 1f,
        npuKeypoints = 0,
        cpuKeypoints = 0,
        npuProvider = "N/A",
        perImageResults = emptyList(),
    )
}
