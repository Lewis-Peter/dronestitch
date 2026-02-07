package com.dronestitch.ui.screens

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.dronestitch.ml.ExecutionProvider
import com.dronestitch.ml.NpuInfo
import com.dronestitch.stitching.StitchingMode
import com.dronestitch.ui.components.ImageGrid

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HomeScreen(
    selectedImages: List<Uri>,
    npuInfo: NpuInfo?,
    onAddImages: (List<Uri>) -> Unit,
    onRemoveImage: (Uri) -> Unit,
    onStartStitch: (StitchingMode) -> Unit,
) {
    var selectedMode by remember { mutableStateOf(StitchingMode.FAST) }

    val imagePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenMultipleDocuments()
    ) { uris ->
        if (uris.isNotEmpty()) onAddImages(uris)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("DroneStitch", fontWeight = FontWeight.Bold)
                        Spacer(modifier = Modifier.width(8.dp))
                        NpuStatusBadge(npuInfo)
                    }
                },
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp),
        ) {
            // Device info card
            npuInfo?.let { info ->
                DeviceInfoCard(info)
                Spacer(modifier = Modifier.height(12.dp))
            }

            // Image grid
            if (selectedImages.isNotEmpty()) {
                Text(
                    text = "${selectedImages.size} images selected",
                    style = MaterialTheme.typography.titleSmall,
                )
                Spacer(modifier = Modifier.height(8.dp))
                ImageGrid(
                    images = selectedImages,
                    onRemove = onRemoveImage,
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                )
            } else {
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = "Import drone images to get started",
                        style = MaterialTheme.typography.bodyLarge,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Import button
            OutlinedButton(
                onClick = { imagePicker.launch(arrayOf("image/*")) },
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
            ) {
                Text("Import Images")
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Mode selector
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    FilterChip(
                        selected = selectedMode == StitchingMode.FAST,
                        onClick = { selectedMode = StitchingMode.FAST },
                        label = { Text("Fast (FLANN)") },
                        modifier = Modifier.weight(1f),
                    )
                    FilterChip(
                        selected = selectedMode == StitchingMode.QUALITY,
                        onClick = { selectedMode = StitchingMode.QUALITY },
                        label = { Text("Quality (LightGlue)") },
                        modifier = Modifier.weight(1f),
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    FilterChip(
                        selected = selectedMode == StitchingMode.SPHERICAL,
                        onClick = { selectedMode = StitchingMode.SPHERICAL },
                        label = { Text("Spherical (360\u00B0)") },
                        modifier = Modifier.weight(1f),
                    )
                    FilterChip(
                        selected = selectedMode == StitchingMode.SEMANTIC,
                        onClick = { selectedMode = StitchingMode.SEMANTIC },
                        label = { Text("Semantic (AI)") },
                        modifier = Modifier.weight(1f),
                    )
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Start button
            Button(
                onClick = { onStartStitch(selectedMode) },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(52.dp),
                enabled = selectedImages.size >= 2,
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(
                    text = if (selectedImages.size >= 2) "Start Stitching" else "Select at least 2 images",
                    style = MaterialTheme.typography.titleMedium,
                )
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun NpuStatusBadge(npuInfo: NpuInfo?) {
    val (color, text) = when {
        npuInfo == null -> Color.Gray to "..."
        npuInfo.provider == ExecutionProvider.NNAPI -> Color(0xFF4CAF50) to "NPU"
        else -> Color(0xFFFF9800) to "CPU"
    }

    Surface(
        shape = RoundedCornerShape(4.dp),
        color = color.copy(alpha = 0.15f),
    ) {
        Text(
            text = text,
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
            style = MaterialTheme.typography.labelSmall,
            color = color,
            fontWeight = FontWeight.Bold,
        )
    }
}

@Composable
private fun DeviceInfoCard(info: NpuInfo) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
        ),
    ) {
        Row(
            modifier = Modifier
                .padding(12.dp)
                .fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Column {
                Text(
                    text = info.deviceName,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                )
                Text(
                    text = "NNAPI: ${if (info.nnapiAvailable) "Available" else "Not available"}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Column(horizontalAlignment = Alignment.End) {
                Text(
                    text = "Provider",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Text(
                    text = info.provider.name,
                    style = MaterialTheme.typography.titleSmall,
                    color = if (info.provider == ExecutionProvider.NNAPI)
                        Color(0xFF4CAF50) else Color(0xFFFF9800),
                    fontWeight = FontWeight.Bold,
                )
            }
        }
    }
}
