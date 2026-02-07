package com.dronestitch

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.dronestitch.ui.screens.ComparisonScreen
import com.dronestitch.ui.screens.HomeScreen
import com.dronestitch.ui.screens.ResultScreen
import com.dronestitch.ui.screens.StitchingScreen
import com.dronestitch.viewmodel.NavigationEvent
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

object AppDestinations {
    const val HOME = "home"
    const val STITCHING = "stitching"
    const val RESULT = "result"
    const val COMPARISON = "comparison"
}

@Composable
private fun DroneStitchNavHost(
    vm: StitchingViewModel = viewModel(),
) {
    val navController = rememberNavController()

    val selectedImages by vm.selectedImages.collectAsState()
    val npuInfo by vm.npuInfo.collectAsState()
    val progress by vm.progress.collectAsState()
    val result by vm.result.collectAsState()
    val liveMetrics by vm.liveMetrics.collectAsState()
    val comparisonResult by vm.comparisonResult.collectAsState()
    val isComparing by vm.isComparing.collectAsState()

    LaunchedEffect(Unit) {
        vm.navigationEvents.collect { event ->
            when (event) {
                is NavigationEvent.NavigateToStitching -> navController.navigate(AppDestinations.STITCHING)
                is NavigationEvent.NavigateToResult -> navController.navigate(AppDestinations.RESULT)
                is NavigationEvent.NavigateToComparison -> navController.navigate(AppDestinations.COMPARISON)
                is NavigationEvent.NavigateToHome -> navController.navigate(AppDestinations.HOME) { popUpTo(AppDestinations.HOME) { inclusive = true } }
            }
        }
    }

    NavHost(navController = navController, startDestination = AppDestinations.HOME) {
        composable(AppDestinations.HOME) {
            HomeScreen(
                selectedImages = selectedImages,
                npuInfo = npuInfo,
                onAddImages = vm::addImages,
                onRemoveImage = vm::removeImage,
                onStartStitch = vm::startStitching,
            )
        }
        composable(AppDestinations.STITCHING) {
            StitchingScreen(
                progress = progress,
                liveMetrics = liveMetrics,
                onCancel = vm::cancelStitching,
            )
        }
        composable(AppDestinations.RESULT) {
            val r = result
            if (r != null) {
                ResultScreen(
                    result = r,
                    onBack = { navController.popBackStack() },
                    onCompare = { vm.runComparison() },
                )
            }
        }
        composable(AppDestinations.COMPARISON) {
            ComparisonScreen(
                result = comparisonResult,
                isLoading = isComparing,
                onBack = { navController.popBackStack() },
            )
        }
    }
}
