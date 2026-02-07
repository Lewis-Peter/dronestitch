package com.dronestitch.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.dronestitch.performance.ComparisonResult
import com.dronestitch.ui.components.MetricsCard
import com.dronestitch.ui.components.SpeedupCard

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ComparisonScreen(
    result: ComparisonResult?,
    isLoading: Boolean,
    onBack: () -> Unit,
) {
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("NPU vs CPU Comparison") },
                navigationIcon = {
                    TextButton(onClick = onBack) {
                        Text("Back")
                    }
                },
            )
        }
    ) { padding ->
        if (isLoading) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(padding),
                contentAlignment = Alignment.Center,
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    CircularProgressIndicator()
                    Spacer(modifier = Modifier.height(16.dp))
                    Text("Running comparison benchmark...")
                }
            }
            return@Scaffold
        }

        if (result == null) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(padding),
                contentAlignment = Alignment.Center,
            ) {
                Text("No comparison data available")
            }
            return@Scaffold
        }

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp)
                .verticalScroll(rememberScrollState()),
        ) {
            Spacer(modifier = Modifier.height(12.dp))

            // Speedup highlights
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                SpeedupCard(
                    label = "vs CPU",
                    speedup = result.speedupVsCpu,
                    modifier = Modifier.weight(1f),
                )
                SpeedupCard(
                    label = "vs DJI (est.)",
                    speedup = result.speedupVsDji,
                    modifier = Modifier.weight(1f),
                )
            }

            Spacer(modifier = Modifier.height(16.dp))

            // Side-by-side comparison table
            Text(
                text = "Total Pipeline Time",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
            Spacer(modifier = Modifier.height(8.dp))

            ComparisonTable(result)

            Spacer(modifier = Modifier.height(16.dp))

            // Per-stage bar chart
            Text(
                text = "Per-Stage Breakdown",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
            Spacer(modifier = Modifier.height(8.dp))

            StageBarChart(result)

            Spacer(modifier = Modifier.height(16.dp))

            // Per-image table
            if (result.perImageResults.isNotEmpty()) {
                Text(
                    text = "Per-Image Inference Time",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                )
                Spacer(modifier = Modifier.height(8.dp))

                result.perImageResults.forEach { img ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 2.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Text(
                            text = "Image ${img.imageIndex + 1}",
                            style = MaterialTheme.typography.bodySmall,
                        )
                        Text(
                            text = "NPU: ${img.npuInferenceMs}ms  CPU: ${img.cpuInferenceMs}ms",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(24.dp))
        }
    }
}

@Composable
private fun ComparisonTable(result: ComparisonResult) {
    Card(
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
        ),
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            ComparisonRow("", "NPU", "CPU", "DJI (est.)")
            HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
            ComparisonRow("Features", "${result.npuFeatureMs}ms", "${result.cpuFeatureMs}ms", "-")
            ComparisonRow("Matching", "${result.flannMatchMs}ms", "${result.flannMatchMs}ms", "-")
            ComparisonRow("Total", "${result.npuTotalMs}ms", "${result.cpuTotalMs}ms", "${result.djiEstimateMs}ms")
            HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
            ComparisonRow("Keypoints", "${result.npuKeypoints}", "${result.cpuKeypoints}", "-")
            ComparisonRow("Provider", result.npuProvider, "CPU", "Cloud")
        }
    }
}

@Composable
private fun ComparisonRow(label: String, col1: String, col2: String, col3: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp),
    ) {
        Text(
            text = label,
            modifier = Modifier.weight(1f),
            style = MaterialTheme.typography.bodySmall,
            fontWeight = if (label.isEmpty()) FontWeight.Bold else FontWeight.Normal,
        )
        Text(
            text = col1,
            modifier = Modifier.weight(1f),
            style = MaterialTheme.typography.bodySmall,
            fontWeight = FontWeight.Bold,
            color = MaterialTheme.colorScheme.primary,
        )
        Text(
            text = col2,
            modifier = Modifier.weight(1f),
            style = MaterialTheme.typography.bodySmall,
        )
        Text(
            text = col3,
            modifier = Modifier.weight(1f),
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun StageBarChart(result: ComparisonResult) {
    val barData = listOf(
        Triple("Feature Ext.", result.npuFeatureMs, result.cpuFeatureMs),
        Triple("Matching", result.flannMatchMs, result.flannMatchMs),
    )

    val maxVal = barData.maxOf { maxOf(it.second, it.third) }.toFloat().coerceAtLeast(1f)
    val npuColor = Color(0xFF2196F3) // blue
    val cpuColor = Color(0xFFFF9800) // orange

    Card(
        shape = RoundedCornerShape(12.dp),
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            // Legend
            Row(
                horizontalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                LegendItem(color = npuColor, label = "NPU")
                LegendItem(color = cpuColor, label = "CPU")
            }
            Spacer(modifier = Modifier.height(12.dp))

            barData.forEach { (label, npuMs, cpuMs) ->
                Text(
                    text = label,
                    style = MaterialTheme.typography.labelSmall,
                )
                Spacer(modifier = Modifier.height(4.dp))

                Canvas(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(32.dp)
                ) {
                    val barHeight = 12.dp.toPx()
                    val gap = 2.dp.toPx()

                    // NPU bar
                    val npuWidth = (npuMs / maxVal) * size.width * 0.8f
                    drawRoundRect(
                        color = npuColor,
                        topLeft = Offset(0f, 0f),
                        size = Size(npuWidth.coerceAtLeast(4f), barHeight),
                        cornerRadius = CornerRadius(4f, 4f),
                    )

                    // CPU bar
                    val cpuWidth = (cpuMs / maxVal) * size.width * 0.8f
                    drawRoundRect(
                        color = cpuColor,
                        topLeft = Offset(0f, barHeight + gap),
                        size = Size(cpuWidth.coerceAtLeast(4f), barHeight),
                        cornerRadius = CornerRadius(4f, 4f),
                    )
                }
                Spacer(modifier = Modifier.height(8.dp))
            }
        }
    }
}

@Composable
private fun LegendItem(color: Color, label: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Canvas(modifier = Modifier.size(10.dp)) {
            drawCircle(color = color)
        }
        Spacer(modifier = Modifier.width(4.dp))
        Text(text = label, style = MaterialTheme.typography.labelSmall)
    }
}
