package com.dronestitch.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.providers.NNAPIFlags
import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer

private const val TAG = "OnnxSessionManager"

enum class ExecutionProvider {
    NNAPI, CPU
}

data class NpuInfo(
    val provider: ExecutionProvider,
    val nnapiAvailable: Boolean,
    val deviceName: String,
)

class OnnxSessionManager(private val context: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessions = mutableMapOf<String, OrtSession>()

    var activeProvider: ExecutionProvider = ExecutionProvider.CPU
        private set

    fun createSession(
        modelName: String,
        useNnapi: Boolean = true,
    ): OrtSession {
        sessions[modelName]?.let { return it }

        val modelPath = extractAsset("models/$modelName")

        if (useNnapi) {
            try {
                val opts = OrtSession.SessionOptions()
                opts.addNnapi()
                opts.setIntraOpNumThreads(4)
                val session = env.createSession(modelPath, opts)
                activeProvider = ExecutionProvider.NNAPI
                sessions[modelName] = session
                Log.i(TAG, "Session created for $modelName (provider=NNAPI)")
                return session
            } catch (e: Exception) {
                Log.w(TAG, "NNAPI session failed for $modelName, falling back to CPU: ${e.message}")
            }
        }

        // CPU fallback
        val opts = OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(4)
        val session = env.createSession(modelPath, opts)
        activeProvider = ExecutionProvider.CPU
        sessions[modelName] = session
        Log.i(TAG, "Session created for $modelName (provider=CPU)")
        return session
    }

    fun createCpuSession(modelName: String): OrtSession {
        return createSession(modelName, useNnapi = false)
    }

    fun getNpuInfo(): NpuInfo {
        val nnapiAvailable = activeProvider == ExecutionProvider.NNAPI || try {
            val opts = OrtSession.SessionOptions()
            opts.addNnapi()
            opts.close()
            true
        } catch (_: Exception) {
            false
        }

        return NpuInfo(
            provider = activeProvider,
            nnapiAvailable = nnapiAvailable,
            deviceName = android.os.Build.SOC_MODEL.ifBlank { android.os.Build.HARDWARE },
        )
    }

    fun createTensor(data: FloatArray, shape: LongArray): OnnxTensor {
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)
    }

    fun close() {
        sessions.values.forEach { it.close() }
        sessions.clear()
        env.close()
    }

    private fun extractAsset(assetPath: String): String {
        val outFile = File(context.cacheDir, assetPath.replace("/", "_"))
        if (outFile.exists()) return outFile.absolutePath

        context.assets.open(assetPath).use { input ->
            FileOutputStream(outFile).use { output ->
                input.copyTo(output)
            }
        }
        return outFile.absolutePath
    }
}
