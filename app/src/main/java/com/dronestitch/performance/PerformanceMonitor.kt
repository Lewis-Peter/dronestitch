package com.dronestitch.performance

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import com.dronestitch.ml.ExecutionProvider

data class TimerResult(val tag: String, val durationMs: Long)

data class PerformanceMetrics(
    val tag: String,
    val count: Int,
    val avgMs: Long,
    val minMs: Long,
    val maxMs: Long,
    val totalMs: Long,
)

data class MemoryInfo(
    val javaHeapUsedMb: Float,
    val javaHeapMaxMb: Float,
    val nativeHeapUsedMb: Float,
)

data class BatteryInfo(
    val level: Int,          // 0-100
    val currentMa: Float?,   // instantaneous current (mA)
    val voltageMv: Int?,
    val isCharging: Boolean,
)

class Timer(private val tag: String, private val onStop: (TimerResult) -> Unit) {
    private val startNanos = System.nanoTime()

    fun stop(): Long {
        val elapsed = (System.nanoTime() - startNanos) / 1_000_000
        onStop(TimerResult(tag, elapsed))
        return elapsed
    }
}

class PerformanceMonitor(private val context: Context) {

    private val timings = mutableMapOf<String, MutableList<Long>>()

    var currentProvider: ExecutionProvider = ExecutionProvider.CPU

    fun startTimer(tag: String): Timer {
        return Timer(tag) { result ->
            synchronized(timings) {
                timings.getOrPut(result.tag) { mutableListOf() }.add(result.durationMs)
            }
        }
    }

    fun recordTiming(tag: String, durationMs: Long) {
        synchronized(timings) {
            timings.getOrPut(tag) { mutableListOf() }.add(durationMs)
        }
    }

    fun getMetrics(tag: String): PerformanceMetrics? {
        val values = synchronized(timings) { timings[tag]?.toList() } ?: return null
        if (values.isEmpty()) return null
        return PerformanceMetrics(
            tag = tag,
            count = values.size,
            avgMs = values.average().toLong(),
            minMs = values.min(),
            maxMs = values.max(),
            totalMs = values.sum(),
        )
    }

    fun getAllMetrics(): List<PerformanceMetrics> {
        return synchronized(timings) { timings.keys.toList() }.mapNotNull { getMetrics(it) }
    }

    fun getMemoryInfo(): MemoryInfo {
        val runtime = Runtime.getRuntime()
        return MemoryInfo(
            javaHeapUsedMb = (runtime.totalMemory() - runtime.freeMemory()) / (1024f * 1024f),
            javaHeapMaxMb = runtime.maxMemory() / (1024f * 1024f),
            nativeHeapUsedMb = Debug.getNativeHeapAllocatedSize() / (1024f * 1024f),
        )
    }

    fun getBatteryInfo(): BatteryInfo {
        val batteryIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = batteryIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batteryIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val voltage = batteryIntent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0)
        val status = batteryIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1

        val batteryManager = context.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
        val currentMa = batteryManager?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
            ?.takeIf { it != 0 }
            ?.let { it / 1000f } // μA -> mA

        return BatteryInfo(
            level = if (scale > 0) (level * 100) / scale else level,
            currentMa = currentMa,
            voltageMv = voltage,
            isCharging = status == BatteryManager.BATTERY_STATUS_CHARGING ||
                    status == BatteryManager.BATTERY_STATUS_FULL,
        )
    }

    fun reset() {
        synchronized(timings) { timings.clear() }
    }
}
