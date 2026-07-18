package com.dronestitch.ui.screens

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.dronestitch.R
import com.dronestitch.ml.ExecutionProvider
import com.dronestitch.stitching.StitchingResult
import com.dronestitch.ui.components.MetricsCard
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.*

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ResultScreen(
    result: StitchingResult,
    onBack: () -> Unit,
    onCompare: () -> Unit,
) {
    val context = LocalContext.current

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.result_title)) },
                navigationIcon = {
                    TextButton(onClick = onBack) {
                        Text(stringResource(R.string.result_back))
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
            // Panorama preview with pinch-to-zoom
            PanoramaPreview(
                bitmap = result.panorama,
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
            )

            Spacer(modifier = Modifier.height(12.dp))

            // Performance summary
            Text(
                text = stringResource(R.string.result_performance_summary),
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
            Spacer(modifier = Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                MetricsCard(
                    title = stringResource(R.string.result_total_time),
                    value = formatDuration(result.totalTimeMs),
                    subtitle = stringResource(R.string.result_images_count, result.numImages),
                    modifier = Modifier.weight(1f),
                )
                MetricsCard(
                    title = stringResource(R.string.result_features),
                    value = stringResource(R.string.result_ms, result.featureExtractionMs),
                    subtitle = stringResource(R.string.result_kpts, result.totalKeypoints),
                    modifier = Modifier.weight(1f),
                )
                MetricsCard(
                    title = stringResource(R.string.result_matching),
                    value = stringResource(R.string.result_ms, result.matchingMs),
                    subtitle = stringResource(R.string.result_matches, result.totalMatches),
                    modifier = Modifier.weight(1f),
                )
            }

            Spacer(modifier = Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                MetricsCard(
                    title = stringResource(R.string.result_provider),
                    value = result.provider.name,
                    subtitle = if (result.provider == ExecutionProvider.NNAPI) stringResource(R.string.result_edge_tpu) else stringResource(R.string.npu_cpu_label),
                    modifier = Modifier.weight(1f),
                )
                MetricsCard(
                    title = stringResource(R.string.result_stitching),
                    value = stringResource(R.string.result_ms, result.stitchingMs),
                    subtitle = stringResource(R.string.result_warp_blend),
                    modifier = Modifier.weight(1f),
                )
            }

            Spacer(modifier = Modifier.height(12.dp))

            // Action buttons
            var exportedUri by remember { mutableStateOf<Uri?>(null) }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(
                    onClick = {
                        exportedUri = exportPanorama(context, result.panorama, result.isEquirectangular)
                    },
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text(stringResource(R.string.result_export_jpeg))
                }

                Button(
                    onClick = onCompare,
                    modifier = Modifier.weight(1f),
                    shape = RoundedCornerShape(12.dp),
                ) {
                    Text(stringResource(R.string.result_compare))
                }
            }

            if (exportedUri != null) {
                Spacer(modifier = Modifier.height(8.dp))
                Button(
                    onClick = { openInGallery(context, exportedUri!!) },
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(12.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MaterialTheme.colorScheme.tertiary,
                    ),
                ) {
                    Text(
                        stringResource(
                            if (result.isEquirectangular) R.string.result_open_360
                            else R.string.result_open_gallery
                        ),
                    )
                }
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun PanoramaPreview(
    bitmap: Bitmap,
    modifier: Modifier = Modifier,
) {
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }

    Card(
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        scale = (scale * zoom).coerceIn(0.5f, 5f)
                        offset = Offset(
                            x = offset.x + pan.x,
                            y = offset.y + pan.y,
                        )
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            androidx.compose.foundation.Image(
                bitmap = bitmap.asImageBitmap(),
                contentDescription = stringResource(R.string.result_panorama_desc),
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer(
                        scaleX = scale,
                        scaleY = scale,
                        translationX = offset.x,
                        translationY = offset.y,
                    ),
            )
        }
    }
}

private fun formatDuration(ms: Long): String {
    return when {
        ms < 1000 -> "${ms}ms"
        ms < 60_000 -> "%.1fs".format(ms / 1000f)
        else -> "%.1fm".format(ms / 60_000f)
    }
}

private fun exportPanorama(context: Context, bitmap: Bitmap, isEquirectangular: Boolean): Uri? {
    try {
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val filename = "DroneStitch_$timestamp.jpg"

        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, filename)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/DroneStitch")
        }

        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        uri?.let {
            context.contentResolver.openOutputStream(it)?.use { stream ->
                if (isEquirectangular) {
                    // Compress to byte array, inject GPano XMP, then write
                    val jpegBytes = ByteArrayOutputStream().use { baos ->
                        bitmap.compress(Bitmap.CompressFormat.JPEG, 95, baos)
                        baos.toByteArray()
                    }
                    val xmpBytes = injectGPanoXmp(jpegBytes, bitmap.width, bitmap.height)
                    stream.write(xmpBytes)
                } else {
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 95, stream)
                }
            }
        }

        Toast.makeText(context, context.getString(R.string.result_saved, filename), Toast.LENGTH_SHORT).show()
        return uri
    } catch (e: Exception) {
        Toast.makeText(context, context.getString(R.string.result_export_failed, e.message ?: ""), Toast.LENGTH_SHORT).show()
        return null
    }
}

private fun openInGallery(context: Context, uri: Uri) {
    val intent = Intent(Intent.ACTION_VIEW).apply {
        setDataAndType(uri, "image/jpeg")
        flags = Intent.FLAG_GRANT_READ_URI_PERMISSION
    }
    try {
        context.startActivity(intent)
    } catch (_: Exception) {
        Toast.makeText(context, "No gallery app found", Toast.LENGTH_SHORT).show()
    }
}

/**
 * Inject GPano XMP metadata into JPEG bytes for Google Photos 360° viewer.
 * Inserts an APP1 segment right after the SOI marker (FF D8).
 */
private fun injectGPanoXmp(jpegBytes: ByteArray, width: Int, height: Int): ByteArray {
    val xmpPayload = buildString {
        append("<?xpacket begin=\"\uFEFF\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>")
        append("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">")
        append("<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">")
        append("<rdf:Description rdf:about=\"\"")
        append(" xmlns:GPano=\"http://ns.google.com/photos/1.0/panorama/\"")
        append(" GPano:ProjectionType=\"equirectangular\"")
        append(" GPano:UsePanoramaViewer=\"True\"")
        append(" GPano:CroppedAreaImageWidthPixels=\"$width\"")
        append(" GPano:CroppedAreaImageHeightPixels=\"$height\"")
        append(" GPano:FullPanoWidthPixels=\"$width\"")
        append(" GPano:FullPanoHeightPixels=\"$height\"")
        append(" GPano:CroppedAreaLeftPixels=\"0\"")
        append(" GPano:CroppedAreaTopPixels=\"0\"/>")
        append("</rdf:RDF>")
        append("</x:xmpmeta>")
        append("<?xpacket end=\"w\"?>")
    }

    // APP1 segment: FF E1 + length(2 bytes) + "http://ns.adobe.com/xap/1.0/\0" + XMP payload
    val xmpNamespace = "http://ns.adobe.com/xap/1.0/\u0000"
    val namespaceBytes = xmpNamespace.toByteArray(Charsets.US_ASCII)
    val payloadBytes = xmpPayload.toByteArray(Charsets.UTF_8)
    val segmentDataLength = namespaceBytes.size + payloadBytes.size + 2 // +2 for length field itself

    val output = ByteArrayOutputStream(jpegBytes.size + segmentDataLength + 4)
    // SOI marker
    output.write(jpegBytes, 0, 2) // FF D8
    // APP1 marker
    output.write(0xFF)
    output.write(0xE1)
    // Segment length (big-endian)
    output.write((segmentDataLength shr 8) and 0xFF)
    output.write(segmentDataLength and 0xFF)
    // XMP namespace identifier
    output.write(namespaceBytes)
    // XMP payload
    output.write(payloadBytes)
    // Rest of original JPEG (after SOI)
    output.write(jpegBytes, 2, jpegBytes.size - 2)

    return output.toByteArray()
}
