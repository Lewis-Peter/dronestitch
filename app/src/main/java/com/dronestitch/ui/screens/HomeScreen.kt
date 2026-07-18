package com.dronestitch.ui.screens

import android.content.Intent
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.documentfile.provider.DocumentFile
import com.dronestitch.R
import com.dronestitch.ml.ExecutionProvider
import com.dronestitch.ml.NpuInfo
import com.dronestitch.stitching.AblationConfig
import com.dronestitch.stitching.StitchingMode
import com.dronestitch.ui.components.ImageGrid
import java.io.File

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HomeScreen(
    selectedImages: List<Uri>,
    npuInfo: NpuInfo?,
    ablationConfig: AblationConfig,
    onAddImages: (List<Uri>) -> Unit,
    onAppendImage: (Uri) -> Unit,
    onRemoveImage: (Uri) -> Unit,
    onStartStitch: (StitchingMode) -> Unit,
    onUpdateAblation: (AblationConfig) -> Unit,
) {
    var selectedMode by remember { mutableStateOf(StitchingMode.FAST) }
    val context = LocalContext.current

    // Folder picker
    val folderPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree()
    ) { treeUri ->
        if (treeUri != null) {
            try {
                context.contentResolver.takePersistableUriPermission(
                    treeUri, Intent.FLAG_GRANT_READ_URI_PERMISSION
                )
            } catch (_: SecurityException) {}

            val folder = DocumentFile.fromTreeUri(context, treeUri)
            val imageUris = folder?.listFiles()
                ?.filter { it.isFile && it.type?.startsWith("image/") == true }
                ?.sortedBy { it.name }
                ?.map { it.uri }
                ?: emptyList()
            if (imageUris.isNotEmpty()) onAddImages(imageUris)
        }
    }

    // Camera capture
    var pendingPhotoUri by remember { mutableStateOf<Uri?>(null) }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicture()
    ) { success ->
        if (success) {
            pendingPhotoUri?.let { uri -> onAppendImage(uri) }
        }
        pendingPhotoUri = null
    }

    fun launchCamera() {
        val cameraDir = File(context.cacheDir, "camera").apply { mkdirs() }
        val photoFile = File(cameraDir, "pano_${System.currentTimeMillis()}.jpg")
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", photoFile)
        pendingPhotoUri = uri
        cameraLauncher.launch(uri)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(stringResource(R.string.app_name), fontWeight = FontWeight.Bold)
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
                    text = stringResource(R.string.home_images_selected, selectedImages.size),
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
                        text = stringResource(R.string.home_empty_hint),
                        style = MaterialTheme.typography.bodyLarge,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Import folder + Camera capture buttons
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(
                    onClick = { folderPicker.launch(null) },
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text(stringResource(R.string.home_import))
                }
                OutlinedButton(
                    onClick = { launchCamera() },
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text(stringResource(R.string.home_camera_capture))
                }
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
                        label = { Text(stringResource(R.string.home_mode_fast)) },
                        modifier = Modifier.weight(1f),
                    )
                    FilterChip(
                        selected = selectedMode == StitchingMode.QUALITY,
                        onClick = { selectedMode = StitchingMode.QUALITY },
                        label = { Text(stringResource(R.string.home_mode_quality)) },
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
                        label = { Text(stringResource(R.string.home_mode_spherical)) },
                        modifier = Modifier.weight(1f),
                    )
                    FilterChip(
                        selected = selectedMode == StitchingMode.SEMANTIC,
                        onClick = { selectedMode = StitchingMode.SEMANTIC },
                        label = { Text(stringResource(R.string.home_mode_semantic)) },
                        modifier = Modifier.weight(1f),
                    )
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Ablation experiment toggles
            AblationPanel(
                config = ablationConfig,
                selectedMode = selectedMode,
                onUpdate = onUpdateAblation,
            )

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
                    text = stringResource(if (selectedImages.size >= 2) R.string.home_start else R.string.home_select_hint),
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
        npuInfo == null -> Color.Gray to stringResource(R.string.npu_loading)
        npuInfo.provider == ExecutionProvider.NNAPI -> Color(0xFF4CAF50) to stringResource(R.string.npu_label)
        else -> Color(0xFFFF9800) to stringResource(R.string.npu_cpu_label)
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
private fun AblationPanel(
    config: AblationConfig,
    selectedMode: StitchingMode,
    onUpdate: (AblationConfig) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }

    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.3f),
        ),
    ) {
        Column(modifier = Modifier.padding(horizontal = 12.dp)) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 8.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = stringResource(R.string.ablation_title),
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                )
                TextButton(onClick = { expanded = !expanded }) {
                    Text(stringResource(if (expanded) R.string.ablation_collapse else R.string.ablation_expand))
                }
            }

            if (expanded) {
                // Common toggles (all modes)
                AblationSwitch(
                    label = stringResource(R.string.ablation_flight_path),
                    checked = config.useFlightPathOptimization,
                    onCheckedChange = { onUpdate(config.copy(useFlightPathOptimization = it)) },
                )
                AblationSwitch(
                    label = stringResource(R.string.ablation_gain_compensation),
                    checked = config.useGainCompensation,
                    onCheckedChange = { onUpdate(config.copy(useGainCompensation = it)) },
                )

                // Multiband blending (FAST / QUALITY only — rotation pipelines blend in projector)
                if (selectedMode == StitchingMode.FAST || selectedMode == StitchingMode.QUALITY) {
                    AblationSwitch(
                        label = stringResource(R.string.ablation_multiband_blending),
                        checked = config.useMultibandBlending,
                        onCheckedChange = { onUpdate(config.copy(useMultibandBlending = it)) },
                    )
                }

                // Rotation pipeline toggles (SPHERICAL / SEMANTIC)
                if (selectedMode == StitchingMode.SPHERICAL || selectedMode == StitchingMode.SEMANTIC) {
                    AblationSwitch(
                        label = stringResource(R.string.ablation_fov_calibration),
                        checked = config.useFovCalibration,
                        onCheckedChange = { onUpdate(config.copy(useFovCalibration = it)) },
                    )
                    AblationSwitch(
                        label = stringResource(R.string.ablation_irls),
                        checked = config.useRobustRotationAveraging,
                        onCheckedChange = { onUpdate(config.copy(useRobustRotationAveraging = it)) },
                    )
                    AblationSwitch(
                        label = stringResource(R.string.ablation_loop_closure),
                        checked = config.useLoopClosure,
                        onCheckedChange = { onUpdate(config.copy(useLoopClosure = it)) },
                    )
                    AblationSwitch(
                        label = stringResource(R.string.ablation_bundle_adjustment),
                        checked = config.useBundleAdjustment,
                        onCheckedChange = { onUpdate(config.copy(useBundleAdjustment = it)) },
                    )
                }

                // Semantic toggles (SEMANTIC mode only)
                if (selectedMode == StitchingMode.SEMANTIC) {
                    AblationSwitch(
                        label = stringResource(R.string.ablation_semantic_analysis),
                        checked = config.useSemanticAnalysis,
                        onCheckedChange = { onUpdate(config.copy(useSemanticAnalysis = it)) },
                    )
                    AblationSwitch(
                        label = stringResource(R.string.ablation_semantic_matching),
                        checked = config.useSemanticMatching,
                        enabled = config.useSemanticAnalysis,
                        onCheckedChange = { onUpdate(config.copy(useSemanticMatching = it)) },
                    )
                }

                Spacer(modifier = Modifier.height(4.dp))
            }
        }
    }
}

@Composable
private fun AblationSwitch(
    label: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    enabled: Boolean = true,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = if (enabled) MaterialTheme.colorScheme.onSurface
                    else MaterialTheme.colorScheme.onSurface.copy(alpha = 0.38f),
        )
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            enabled = enabled,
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
                    text = stringResource(if (info.nnapiAvailable) R.string.home_nnapi_available else R.string.home_nnapi_unavailable),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Column(horizontalAlignment = Alignment.End) {
                Text(
                    text = stringResource(R.string.home_provider),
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
