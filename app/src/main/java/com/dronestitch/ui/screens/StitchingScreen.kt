package com.dronestitch.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.dronestitch.stitching.StitchingProgress
import com.dronestitch.ui.components.LiveMetrics
import com.dronestitch.ui.components.PerformanceOverlay
import com.dronestitch.ui.components.SemanticInfoCard

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun StitchingScreen(
    progress: StitchingProgress?,
    liveMetrics: LiveMetrics,
    onCancel: () -> Unit,
) {
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Stitching") },
                actions = {
                    TextButton(onClick = onCancel) {
                        Text("Cancel", color = MaterialTheme.colorScheme.error)
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            // Stage info
            val (stageText, progressValue) = when (progress) {
                is StitchingProgress.Loading ->
                    "Loading images..." to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Extracting ->
                    "Extracting features (NPU)..." to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Analyzing ->
                    "Analyzing scene (NPU)..." to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Matching ->
                    "Matching features..." to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Stitching ->
                    progress.message to null
                else -> "Preparing..." to null
            }

            Text(
                text = stageText,
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Medium,
            )

            Spacer(modifier = Modifier.height(24.dp))

            // Progress indicator
            if (progressValue != null) {
                LinearProgressIndicator(
                    progress = { progressValue },
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(8.dp),
                    trackColor = MaterialTheme.colorScheme.surfaceVariant,
                )

                Spacer(modifier = Modifier.height(8.dp))

                val percentText = when (progress) {
                    is StitchingProgress.Loading -> "${progress.current}/${progress.total}"
                    is StitchingProgress.Extracting -> "${progress.current}/${progress.total}"
                    is StitchingProgress.Analyzing -> "${progress.current}/${progress.total}"
                    is StitchingProgress.Matching -> "${progress.current}/${progress.total} pairs"
                    else -> ""
                }
                Text(
                    text = percentText,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                CircularProgressIndicator()
            }

            // Inference latency badge for extraction phase
            if (progress is StitchingProgress.Extracting && progress.inferenceMs > 0) {
                Spacer(modifier = Modifier.height(16.dp))
                Card(
                    shape = RoundedCornerShape(8.dp),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.primaryContainer,
                    ),
                ) {
                    Text(
                        text = "Inference: ${progress.inferenceMs}ms / image",
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                    )
                }
            }

            // Semantic info card for analysis phase
            if (progress is StitchingProgress.Analyzing) {
                Spacer(modifier = Modifier.height(16.dp))
                SemanticInfoCard(
                    viewAngle = progress.viewAngle,
                    detections = progress.detections,
                    skyPercent = progress.skyPercent,
                    groundPercent = progress.groundPercent,
                    semanticConsistency = null,
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            Spacer(modifier = Modifier.height(32.dp))

            // Live performance overlay
            PerformanceOverlay(
                metrics = liveMetrics,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}
