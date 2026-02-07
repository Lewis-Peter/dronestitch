package com.dronestitch

import android.app.Application
import android.util.Log
import org.opencv.android.OpenCVLoader

private const val TAG = "DroneStitchApp"

class DroneStitchApp : Application() {

    override fun onCreate() {
        super.onCreate()

        // Initialize OpenCV
        if (OpenCVLoader.initLocal()) {
            Log.i(TAG, "OpenCV loaded successfully")
        } else {
            Log.e(TAG, "OpenCV initialization failed")
        }
    }
}
