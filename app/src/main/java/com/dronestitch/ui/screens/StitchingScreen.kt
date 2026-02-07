package com.dronestitch.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.dronestitch.R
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
                title = { Text(stringResource(R.string.stitch_title)) },
                actions = {
                    TextButton(onClick = onCancel) {
                        Text(stringResource(R.string.stitch_cancel), color = MaterialTheme.colorScheme.error)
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
                    stringResource(R.string.stitch_loading) to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Extracting ->
                    stringResource(R.string.stitch_extracting) to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Analyzing ->
                    stringResource(R.string.stitch_analyzing) to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Matching ->
                    stringResource(R.string.stitch_matching) to (progress.current.toFloat() / progress.total)
                is StitchingProgress.Stitching ->
                    stringResource(progress.messageRes) to null
                is StitchingProgress.Error ->
                    if (progress.formatArgs.isNotEmpty())
                        stringResource(progress.messageRes, *progress.formatArgs.toTypedArray()) to null
                    else
                        stringResource(progress.messageRes) to null
                else -> stringResource(R.string.stitch_preparing) to null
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
                    is StitchingProgress.Loading -> stringResource(R.string.stitch_progress_count, progress.current, progress.total)
                    is StitchingProgress.Extracting -> stringResource(R.string.stitch_progress_count, progress.current, progress.total)
                    is StitchingProgress.Analyzing -> stringResource(R.string.stitch_progress_count, progress.current, progress.total)
                    is StitchingProgress.Matching -> stringResource(R.string.stitch_progress_pairs, progress.current, progress.total)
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
                        text = stringResource(R.string.stitch_inference_ms, progress.inferenceMs),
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
