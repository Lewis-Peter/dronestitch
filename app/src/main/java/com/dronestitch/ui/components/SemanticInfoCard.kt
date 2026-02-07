package com.dronestitch.ui.components

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.dronestitch.R
import com.dronestitch.ml.Detection
import com.dronestitch.stitching.ViewAngle

/**
 * Displays semantic analysis results during stitching.
 */
@Composable
fun SemanticInfoCard(
    viewAngle: ViewAngle,
    detections: List<Detection>,
    skyPercent: Int,
    groundPercent: Int,
    semanticConsistency: Float?,
    modifier: Modifier = Modifier,
) {
    Card(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.7f),
        ),
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Text(
                text = stringResource(R.string.semantic_title),
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold,
                color = MaterialTheme.colorScheme.onSecondaryContainer,
            )

            Spacer(modifier = Modifier.height(8.dp))

            // View angle
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.semantic_camera_angle),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                )
                ViewAngleBadge(viewAngle)
            }

            // Sky / Ground fractions
            if (skyPercent > 3 || groundPercent > 3) {
                Spacer(modifier = Modifier.height(4.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    if (skyPercent > 3) {
                        Text(
                            text = stringResource(R.string.semantic_sky, skyPercent),
                            style = MaterialTheme.typography.bodySmall,
                            color = Color(0xFF42A5F5),
                        )
                    }
                    if (groundPercent > 3) {
                        Text(
                            text = stringResource(R.string.semantic_ground, groundPercent),
                            style = MaterialTheme.typography.bodySmall,
                            color = Color(0xFF8D6E63),
                        )
                    }
                }
            }

            // Detected objects
            if (detections.isNotEmpty()) {
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = stringResource(R.string.semantic_objects),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSecondaryContainer.copy(alpha = 0.7f),
                )
                Spacer(modifier = Modifier.height(2.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    detections.take(4).forEach { det ->
                        Surface(
                            shape = RoundedCornerShape(4.dp),
                            color = MaterialTheme.colorScheme.surface.copy(alpha = 0.6f),
                        ) {
                            Text(
                                text = "${det.label} ${(det.confidence * 100).toInt()}%",
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurface,
                            )
                        }
                    }
                }
            }

            // Semantic consistency
            if (semanticConsistency != null && semanticConsistency > 0f) {
                Spacer(modifier = Modifier.height(6.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = stringResource(R.string.semantic_match_consistency),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                    )
                    val consistencyPct = (semanticConsistency * 100).toInt()
                    val consistencyColor = when {
                        consistencyPct >= 80 -> Color(0xFF4CAF50)
                        consistencyPct >= 60 -> Color(0xFFFF9800)
                        else -> Color(0xFFF44336)
                    }
                    Text(
                        text = "${consistencyPct}%",
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Bold,
                        color = consistencyColor,
                    )
                }
            }
        }
    }
}

@Composable
private fun ViewAngleBadge(angle: ViewAngle) {
    val (text, color) = when (angle) {
        ViewAngle.HORIZONTAL -> stringResource(R.string.semantic_angle_horizontal) to Color(0xFF4CAF50)
        ViewAngle.UPWARD -> stringResource(R.string.semantic_angle_upward) to Color(0xFF42A5F5)
        ViewAngle.DOWNWARD -> stringResource(R.string.semantic_angle_downward) to Color(0xFF8D6E63)
        ViewAngle.UNKNOWN -> stringResource(R.string.semantic_angle_unknown) to Color(0xFF9E9E9E)
    }

    Surface(
        shape = RoundedCornerShape(4.dp),
        color = color.copy(alpha = 0.15f),
    ) {
        Text(
            text = text,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
            style = MaterialTheme.typography.labelSmall,
            color = color,
            fontWeight = FontWeight.Bold,
        )
    }
}
