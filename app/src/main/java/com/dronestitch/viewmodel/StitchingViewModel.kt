package com.dronestitch.viewmodel

import android.app.Application
import android.content.ContentUris
import android.net.Uri
import android.provider.MediaStore
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.dronestitch.R
import com.dronestitch.image.ImageLoader
import com.dronestitch.ml.*
import com.dronestitch.performance.ComparisonEngine
import com.dronestitch.performance.ComparisonResult
import com.dronestitch.performance.PerformanceMonitor
import com.dronestitch.stitching.*
import com.dronestitch.ui.components.LiveMetrics
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

sealed class NavigationEvent {
    object NavigateToStitching : NavigationEvent()
    data class NavigateToResult(val result: StitchingResult) : NavigationEvent()
    object NavigateToComparison : NavigationEvent()
    object NavigateToHome : NavigationEvent()
}

class StitchingViewModel(application: Application) : AndroidViewModel(application) {

    // Dependencies
    private val sessionManager = OnnxSessionManager(application)
    private val imageLoader = ImageLoader(application.contentResolver)
    val monitor = PerformanceMonitor(application)
    private val postProcessor = SuperPointPostProcessor()
    private val superPoint = SuperPointInference(sessionManager)
    private val flannMatcher = FlannMatcher()
    private val lightGlue = LightGlueInference(sessionManager)
    private val comparisonEngine = ComparisonEngine(imageLoader, sessionManager, postProcessor, monitor)

    // Semantic modules
    private val detectionInference = DetectionInference(sessionManager)
    private val semanticAnalyzer = SemanticAnalyzer(detectionInference)
    private val semanticMatcher = SemanticMatcher(flannMatcher, lightGlue, semanticAnalyzer)

    private val pipeline = StitchingPipeline(
        imageLoader, superPoint, postProcessor, flannMatcher, lightGlue, monitor,
    )

    private val rotationPipeline = RotationStitchingPipeline(
        imageLoader, superPoint, postProcessor, flannMatcher, lightGlue, monitor,
    )

    private val semanticPipeline = SemanticStitchingPipeline(
        imageLoader, superPoint, postProcessor, semanticAnalyzer, semanticMatcher, monitor,
    )

    // State
    private val _navigationEvents = MutableSharedFlow<NavigationEvent>()
    val navigationEvents: SharedFlow<NavigationEvent> = _navigationEvents.asSharedFlow()

    private val _selectedImages = MutableStateFlow<List<Uri>>(emptyList())
    val selectedImages: StateFlow<List<Uri>> = _selectedImages.asStateFlow()

    private val _progress = MutableStateFlow<StitchingProgress?>(null)
    val progress: StateFlow<StitchingProgress?> = _progress.asStateFlow()

    private val _result = MutableStateFlow<StitchingResult?>(null)
    val result: StateFlow<StitchingResult?> = _result.asStateFlow()

    private val _npuInfo = MutableStateFlow<NpuInfo?>(null)
    val npuInfo: StateFlow<NpuInfo?> = _npuInfo.asStateFlow()

    private val _liveMetrics = MutableStateFlow(LiveMetrics())
    val liveMetrics: StateFlow<LiveMetrics> = _liveMetrics.asStateFlow()

    private val _comparisonResult = MutableStateFlow<ComparisonResult?>(null)
    val comparisonResult: StateFlow<ComparisonResult?> = _comparisonResult.asStateFlow()

    private val _isComparing = MutableStateFlow(false)
    val isComparing: StateFlow<Boolean> = _isComparing.asStateFlow()

    private val _ablationConfig = MutableStateFlow(AblationConfig())
    val ablationConfig: StateFlow<AblationConfig> = _ablationConfig.asStateFlow()

    private var stitchJob: Job? = null

    init {
        // Detect NPU and preload models
        viewModelScope.launch(Dispatchers.IO) {
            try {
                superPoint.ensureLoaded(useNnapi = true)
                _npuInfo.value = sessionManager.getNpuInfo()
                monitor.currentProvider = sessionManager.activeProvider
            } catch (e: Exception) {
                android.util.Log.e("StitchingViewModel", "NNAPI init failed, falling back to CPU", e)
                _npuInfo.value = NpuInfo(
                    provider = ExecutionProvider.CPU,
                    nnapiAvailable = false,
                    deviceName = android.os.Build.SOC_MODEL.ifBlank { android.os.Build.HARDWARE },
                )
            }
            // Preload detection model + anchors for semantic mode
            try {
                detectionInference.loadAnchors(application)
                detectionInference.ensureLoaded(useNnapi = true)
            } catch (_: Exception) {
                // Detection model not yet available — semantic mode will fail gracefully
            }
        }
    }

    fun addImages(uris: List<Uri>) {
        _selectedImages.value = uris
    }

    fun appendImage(uri: Uri) {
        _selectedImages.value = _selectedImages.value + uri
    }

    fun removeImage(uri: Uri) {
        _selectedImages.value = _selectedImages.value - uri
    }

    fun updateAblation(config: AblationConfig) {
        _ablationConfig.value = config
    }

    fun startStitching(mode: StitchingMode) {
        viewModelScope.launch {
            _navigationEvents.emit(NavigationEvent.NavigateToStitching)
        }
        _progress.value = null
        monitor.reset()

        stitchJob = viewModelScope.launch(Dispatchers.Default) {
            val ablation = _ablationConfig.value
            val flow = when (mode) {
                StitchingMode.SPHERICAL -> rotationPipeline.stitch(_selectedImages.value, mode, ablation)
                StitchingMode.SEMANTIC -> semanticPipeline.stitch(_selectedImages.value, ablation)
                else -> pipeline.stitch(_selectedImages.value, mode, ablation)
            }

            flow.collect { progress ->
                _progress.value = progress

                // Update live metrics
                val memInfo = monitor.getMemoryInfo()
                val inferMetrics = monitor.getMetrics("superpoint_inference")
                _liveMetrics.value = LiveMetrics(
                    stageRes = when (progress) {
                        is StitchingProgress.Loading -> R.string.perf_stage_loading
                        is StitchingProgress.Extracting -> R.string.perf_stage_extraction
                        is StitchingProgress.Analyzing -> R.string.perf_stage_analysis
                        is StitchingProgress.Matching -> R.string.perf_stage_matching
                        is StitchingProgress.Stitching -> R.string.perf_stage_stitching
                        else -> null
                    },
                    inferenceLatencyMs = inferMetrics?.avgMs ?: 0,
                    throughput = inferMetrics?.let { "${it.count} imgs in ${it.totalMs}ms" } ?: "",
                    memoryMb = memInfo.javaHeapUsedMb + memInfo.nativeHeapUsedMb,
                    provider = monitor.currentProvider,
                )

                when (progress) {
                    is StitchingProgress.Complete -> {
                        _result.value = progress.result
                        _navigationEvents.emit(NavigationEvent.NavigateToResult(progress.result))
                    }
                    is StitchingProgress.Error -> {
                        // Stay on stitching screen to show error
                    }
                    else -> {}
                }
            }
        }
    }

    fun cancelStitching() {
        pipeline.cancel()
        rotationPipeline.cancel()
        semanticPipeline.cancel()
        stitchJob?.cancel()
        viewModelScope.launch {
            _navigationEvents.emit(NavigationEvent.NavigateToHome)
        }
    }

    /**
     * Auto-benchmark: load images from DCIM/PANORAMA/{folder} via MediaStore and start stitching.
     * Triggered via: adb shell am start -n com.dronestitch/.MainActivity --es benchmark_folder "001_0219" --es benchmark_mode "SPHERICAL"
     */
    fun runBenchmark(folder: String, modeName: String) {
        viewModelScope.launch(Dispatchers.IO) {
            val app = getApplication<Application>()
            val uris = mutableListOf<Uri>()

            val projection = arrayOf(MediaStore.Images.Media._ID)
            val selection = "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ?"
            val selectionArgs = arrayOf("DCIM/PANORAMA/$folder/%")
            val sortOrder = "${MediaStore.Images.Media.DISPLAY_NAME} ASC"

            app.contentResolver.query(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
                projection, selection, selectionArgs, sortOrder,
            )?.use { cursor ->
                val idColumn = cursor.getColumnIndexOrThrow(MediaStore.Images.Media._ID)
                while (cursor.moveToNext()) {
                    val id = cursor.getLong(idColumn)
                    uris.add(ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id))
                }
            }

            Log.i("Benchmark", "Found ${uris.size} images in DCIM/PANORAMA/$folder")

            if (uris.isEmpty()) {
                Log.e("Benchmark", "No images found — check folder name and permissions")
                return@launch
            }

            val mode = try {
                StitchingMode.valueOf(modeName.uppercase())
            } catch (_: Exception) {
                StitchingMode.SPHERICAL
            }

            _selectedImages.value = uris
            launch(Dispatchers.Main) {
                startStitching(mode)
            }
        }
    }

    fun runComparison() {
        viewModelScope.launch {
            _navigationEvents.emit(NavigationEvent.NavigateToComparison)
        }
        _isComparing.value = true
        _comparisonResult.value = null

        viewModelScope.launch {
            val result = comparisonEngine.runComparison(_selectedImages.value)
            _comparisonResult.value = result
            _isComparing.value = false
        }
    }

    override fun onCleared() {
        super.onCleared()
        stitchJob?.cancel()
        superPoint.close()
        lightGlue.close()
        detectionInference.close()
        sessionManager.close()
    }
}
