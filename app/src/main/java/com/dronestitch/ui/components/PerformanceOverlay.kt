package com.dronestitch.ui.components

import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.dronestitch.R
import com.dronestitch.ml.ExecutionProvider

data class LiveMetrics(
    @StringRes val stageRes: Int? = null,
    val inferenceLatencyMs: Long = 0,
    val throughput: String = "",
    val memoryMb: Float = 0f,
    val provider: ExecutionProvider = ExecutionProvider.CPU,
)

@Composable
fun PerformanceOverlay(
    metrics: LiveMetrics,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(Color.Black.copy(alpha = 0.75f))
            .padding(8.dp),
    ) {
        val textColor = Color.White
        val textStyle = MaterialTheme.typography.labelSmall.copy(
            fontFamily = FontFamily.Monospace,
            fontSize = 11.sp,
        )

        val providerColor = when (metrics.provider) {
            ExecutionProvider.NNAPI -> Color(0xFF4CAF50) // green
            ExecutionProvider.CPU -> Color(0xFFFF9800) // orange
        }

        Text(
            text = stringResource(R.string.perf_provider, metrics.provider.name),
            style = textStyle,
            color = providerColor,
        )
        Text(
            text = stringResource(R.string.perf_latency, metrics.inferenceLatencyMs),
            style = textStyle,
            color = textColor,
        )
        if (metrics.throughput.isNotEmpty()) {
            Text(
                text = stringResource(R.string.perf_rate, metrics.throughput),
                style = textStyle,
                color = textColor,
            )
        }
        Text(
            text = stringResource(R.string.perf_memory, metrics.memoryMb),
            style = textStyle,
            color = textColor,
        )
    }
}
