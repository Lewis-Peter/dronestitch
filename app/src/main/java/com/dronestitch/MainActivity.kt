package com.dronestitch

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import com.dronestitch.ui.screens.ComparisonScreen
import com.dronestitch.ui.screens.HomeScreen
import com.dronestitch.ui.screens.ResultScreen
import com.dronestitch.ui.screens.StitchingScreen
import com.dronestitch.viewmodel.AppScreen
import com.dronestitch.viewmodel.StitchingViewModel

class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        setContent {
            MaterialTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background,
                ) {
                    DroneStitchNavHost()
                }
            }
        }
    }
}

@Composable
private fun DroneStitchNavHost(
    vm: StitchingViewModel = viewModel(),
) {
    val screen by vm.screen.collectAsState()
    val selectedImages by vm.selectedImages.collectAsState()
    val npuInfo by vm.npuInfo.collectAsState()
    val progress by vm.progress.collectAsState()
    val result by vm.result.collectAsState()
    val liveMetrics by vm.liveMetrics.collectAsState()
    val comparisonResult by vm.comparisonResult.collectAsState()
    val isComparing by vm.isComparing.collectAsState()

    when (screen) {
        AppScreen.HOME -> {
            HomeScreen(
                selectedImages = selectedImages,
                npuInfo = npuInfo,
                onAddImages = vm::addImages,
                onRemoveImage = vm::removeImage,
                onStartStitch = vm::startStitching,
            )
        }

        AppScreen.STITCHING -> {
            StitchingScreen(
                progress = progress,
                liveMetrics = liveMetrics,
                onCancel = vm::cancelStitching,
            )
        }

        AppScreen.RESULT -> {
            val r = result
            if (r != null) {
                ResultScreen(
                    result = r,
                    onBack = { vm.navigateTo(AppScreen.HOME) },
                    onCompare = { vm.runComparison() },
                )
            }
        }

        AppScreen.COMPARISON -> {
            ComparisonScreen(
                result = comparisonResult,
                isLoading = isComparing,
                onBack = {
                    if (result != null) vm.navigateTo(AppScreen.RESULT)
                    else vm.navigateTo(AppScreen.HOME)
                },
            )
        }
    }
}
