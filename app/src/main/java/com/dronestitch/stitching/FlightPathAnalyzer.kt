package com.dronestitch.stitching

import android.util.Log
import com.dronestitch.image.ImageExifData
import java.text.SimpleDateFormat
import java.util.Locale
import kotlin.math.*

private const val TAG = "FlightPathAnalyzer"

/**
 * Analyzes drone flight path from EXIF data to optimize pairwise matching.
 *
 * Instead of matching all N*(N-1)/2 image pairs, generates a sparse set based on
 * temporal and spatial adjacency:
 * - Within a flight row: match with nearest temporal neighbors (window)
 * - Cross-row: match geographically close images from adjacent rows
 * - Detects serpentine flight patterns and row transitions
 *
 * Reduces matching complexity from O(n^2) to O(n * window).
 *
 * Example serpentine pattern:
 * ```
 * Row 1:  ->  1  2  3  4  5
 * Row 2:  <- 10  9  8  7  6
 * Row 3:  -> 11 12 13 14 15
 * ```
 * Within-row: 1-2, 2-3, 3-4, 4-5, 10-9, 9-8, ...
 * Cross-row: 5-6, 4-7, 3-8, 2-9, 1-10, 10-11, ...
 */
object FlightPathAnalyzer {

    private val EXIF_DATE_FORMAT = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US)

    data class MatchSchedule(
        /** Pairs of original image indices to match. */
        val pairs: List<Pair<Int, Int>>,
        /** Detected flight rows (lists of original image indices). */
        val rows: List<List<Int>>,
        /** Original indices sorted by timestamp. */
        val sortedOrder: List<Int>,
        /** True if temporal optimization was applied (false = full O(n^2)). */
        val optimized: Boolean,
    )

    /**
     * Build a sparse matching schedule from EXIF data.
     * Falls back to full O(n^2) matching if temporal info is insufficient or N <= 6.
     *
     * @param exifData EXIF data per image (indexed by original image index)
     * @param window Number of temporal neighbors to match within a row (each direction)
     * @param crossRowWindow Max cross-row matches per image
     */
    fun buildMatchSchedule(
        exifData: List<ImageExifData>,
        window: Int = 3,
        crossRowWindow: Int = 3,
    ): MatchSchedule {
        val n = exifData.size

        // For small sets, full matching is fast enough
        if (n <= 6) {
            return fullSchedule(n)
        }

        // Try to parse timestamps
        val timestamps = exifData.map { parseDateTime(it.dateTime) }
        val hasTimestamps = timestamps.count { it != null } >= n * 0.8

        if (!hasTimestamps) {
            Log.d(TAG, "Insufficient EXIF timestamps (${timestamps.count { it != null }}/$n), full matching")
            return fullSchedule(n)
        }

        // Sort by timestamp
        val sortedIndices = (0 until n).sortedBy { timestamps[it] ?: Long.MAX_VALUE }

        // Detect rows
        val hasGps = exifData.count { it.hasGps } >= n * 0.8
        val rows = if (hasGps) {
            detectRowsGps(sortedIndices, exifData)
        } else {
            detectRowsTime(sortedIndices, timestamps)
        }

        Log.i(TAG, "Flight path: ${rows.size} row(s), $n images sorted by time")
        for ((i, row) in rows.withIndex()) {
            Log.d(TAG, "  Row $i: ${row.size} images")
        }

        // Build sparse pairs
        val pairs = mutableSetOf<Pair<Int, Int>>()

        // Within-row matches
        for (row in rows) {
            for (i in row.indices) {
                for (j in i + 1..minOf(i + window, row.lastIndex)) {
                    pairs.add(canonicalPair(row[i], row[j]))
                }
            }
        }

        // Cross-row matches (adjacent rows)
        for (r in 0 until rows.size - 1) {
            val crossPairs = if (hasGps) {
                crossRowPairsGps(rows[r], rows[r + 1], exifData, crossRowWindow)
            } else {
                crossRowPairsSerpentine(rows[r], rows[r + 1], crossRowWindow)
            }
            for ((a, b) in crossPairs) {
                pairs.add(canonicalPair(a, b))
            }
        }

        // Non-adjacent rows (skip-1) if GPS shows they might overlap
        if (hasGps && rows.size > 2) {
            for (r in 0 until rows.size - 2) {
                val crossPairs = crossRowPairsGps(
                    rows[r], rows[r + 2], exifData, maxOf(1, crossRowWindow / 2),
                )
                for ((a, b) in crossPairs) {
                    pairs.add(canonicalPair(a, b))
                }
            }
        }

        val pairList = pairs.sortedWith(compareBy({ it.first }, { it.second }))
        val fullCount = n * (n - 1) / 2
        Log.i(TAG, "Match schedule: ${pairList.size}/$fullCount pairs " +
                "(${(100.0 * pairList.size / fullCount).toInt()}%)")

        return MatchSchedule(
            pairs = pairList,
            rows = rows,
            sortedOrder = sortedIndices,
            optimized = true,
        )
    }

    private fun fullSchedule(n: Int): MatchSchedule {
        val pairs = mutableListOf<Pair<Int, Int>>()
        for (i in 0 until n) {
            for (j in i + 1 until n) {
                pairs.add(i to j)
            }
        }
        return MatchSchedule(
            pairs = pairs,
            rows = listOf((0 until n).toList()),
            sortedOrder = (0 until n).toList(),
            optimized = false,
        )
    }

    private fun canonicalPair(a: Int, b: Int): Pair<Int, Int> =
        if (a <= b) a to b else b to a

    // ---- Row detection ----

    /**
     * Detect row transitions using GPS heading changes (>90 deg) or distance jumps (>3x median).
     */
    private fun detectRowsGps(
        sortedIndices: List<Int>,
        exifData: List<ImageExifData>,
    ): List<List<Int>> {
        if (sortedIndices.size < 2) return listOf(sortedIndices.toList())

        val headings = mutableListOf<Double>()
        val distances = mutableListOf<Double>()

        for (i in 0 until sortedIndices.size - 1) {
            val a = exifData[sortedIndices[i]]
            val b = exifData[sortedIndices[i + 1]]
            if (a.hasGps && b.hasGps) {
                headings.add(gpsBearing(a.gpsLatitude!!, a.gpsLongitude!!, b.gpsLatitude!!, b.gpsLongitude!!))
                distances.add(gpsDistance(a.gpsLatitude!!, a.gpsLongitude!!, b.gpsLatitude!!, b.gpsLongitude!!))
            } else {
                headings.add(Double.NaN)
                distances.add(Double.NaN)
            }
        }

        val validDistances = distances.filter { !it.isNaN() }.sorted()
        val medianDist = if (validDistances.isNotEmpty()) validDistances[validDistances.size / 2] else 0.0

        val rows = mutableListOf<List<Int>>()
        var rowStart = 0

        for (i in headings.indices) {
            var isTransition = false

            // Distance jump
            if (!distances[i].isNaN() && medianDist > 0 && distances[i] > medianDist * 3) {
                isTransition = true
            }

            // Heading change (compare with previous segment)
            if (!isTransition && i > 0 && !headings[i].isNaN() && !headings[i - 1].isNaN()) {
                if (abs(angleDiff(headings[i], headings[i - 1])) > 90) {
                    isTransition = true
                }
            }

            if (isTransition) {
                rows.add(sortedIndices.subList(rowStart, i + 1).toList())
                rowStart = i + 1
            }
        }

        if (rowStart < sortedIndices.size) {
            rows.add(sortedIndices.subList(rowStart, sortedIndices.size).toList())
        }

        return mergeShortRows(rows)
    }

    /**
     * Detect row transitions using time gaps (>3x median gap).
     */
    private fun detectRowsTime(
        sortedIndices: List<Int>,
        timestamps: List<Long?>,
    ): List<List<Int>> {
        if (sortedIndices.size < 2) return listOf(sortedIndices.toList())

        val gaps = mutableListOf<Long>()
        for (i in 0 until sortedIndices.size - 1) {
            val t0 = timestamps[sortedIndices[i]]
            val t1 = timestamps[sortedIndices[i + 1]]
            gaps.add(if (t0 != null && t1 != null) t1 - t0 else 0L)
        }

        val validGaps = gaps.filter { it > 0 }.sorted()
        val medianGap = if (validGaps.isNotEmpty()) validGaps[validGaps.size / 2] else Long.MAX_VALUE

        val rows = mutableListOf<List<Int>>()
        var rowStart = 0

        for (i in gaps.indices) {
            if (medianGap > 0 && gaps[i] > medianGap * 3) {
                rows.add(sortedIndices.subList(rowStart, i + 1).toList())
                rowStart = i + 1
            }
        }

        if (rowStart < sortedIndices.size) {
            rows.add(sortedIndices.subList(rowStart, sortedIndices.size).toList())
        }

        return mergeShortRows(rows)
    }

    /** Merge rows with fewer than 2 images into adjacent rows. */
    private fun mergeShortRows(rows: List<List<Int>>): List<List<Int>> {
        if (rows.size <= 1) return rows
        val merged = mutableListOf<MutableList<Int>>()
        for (row in rows) {
            if (row.size < 2 && merged.isNotEmpty()) {
                merged.last().addAll(row)
            } else {
                merged.add(row.toMutableList())
            }
        }
        return merged
    }

    // ---- Cross-row matching ----

    /**
     * Find cross-row pairs using GPS proximity.
     * For each image in row1, find the [maxPairs] closest images in row2.
     */
    private fun crossRowPairsGps(
        row1: List<Int>,
        row2: List<Int>,
        exifData: List<ImageExifData>,
        maxPairs: Int,
    ): List<Pair<Int, Int>> {
        val pairs = mutableListOf<Pair<Int, Int>>()

        for (idx1 in row1) {
            val e1 = exifData[idx1]
            if (!e1.hasGps) continue

            val closest = row2
                .filter { exifData[it].hasGps }
                .sortedBy { idx2 ->
                    val e2 = exifData[idx2]
                    gpsDistance(e1.gpsLatitude!!, e1.gpsLongitude!!, e2.gpsLatitude!!, e2.gpsLongitude!!)
                }
                .take(maxPairs)

            for (idx2 in closest) {
                pairs.add(idx1 to idx2)
            }
        }

        return pairs.distinctBy { canonicalPair(it.first, it.second) }
    }

    /**
     * Find cross-row pairs assuming serpentine flight pattern.
     *
     * Row1 ends where Row2 begins (temporally), so last(row1) <-> first(row2) are close.
     * Also, row2 is traversed in reverse direction, so we mirror positions.
     */
    private fun crossRowPairsSerpentine(
        row1: List<Int>,
        row2: List<Int>,
        maxPairs: Int,
    ): List<Pair<Int, Int>> {
        val pairs = mutableListOf<Pair<Int, Int>>()

        // Temporal boundary: end of row1 <-> start of row2
        if (row1.isNotEmpty() && row2.isNotEmpty()) {
            pairs.add(row1.last() to row2.first())
        }

        // Serpentine: mirror positions
        val len1 = row1.size
        val len2 = row2.size
        if (len1 == 0 || len2 == 0) return pairs

        for (i in row1.indices) {
            // Mirror position: image i in row1 corresponds to (len2-1 - i*len2/len1) in row2
            val mirrorJ = len2 - 1 - (i * (len2 - 1) / maxOf(1, len1 - 1))
            val halfWin = maxPairs / 2

            for (offset in -halfWin..halfWin) {
                val j = (mirrorJ + offset).coerceIn(0, len2 - 1)
                pairs.add(row1[i] to row2[j])
            }
        }

        return pairs.distinctBy { canonicalPair(it.first, it.second) }
    }

    // ---- GPS utilities ----

    /** Parse EXIF "yyyy:MM:dd HH:mm:ss" to epoch milliseconds. */
    fun parseDateTime(dateTime: String?): Long? {
        if (dateTime.isNullOrBlank()) return null
        return try {
            EXIF_DATE_FORMAT.parse(dateTime)?.time
        } catch (_: Exception) {
            null
        }
    }

    /** Haversine distance between two GPS coordinates in meters. */
    private fun gpsDistance(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val R = 6371000.0
        val dLat = Math.toRadians(lat2 - lat1)
        val dLon = Math.toRadians(lon2 - lon1)
        val a = sin(dLat / 2).pow(2) +
                cos(Math.toRadians(lat1)) * cos(Math.toRadians(lat2)) *
                sin(dLon / 2).pow(2)
        return R * 2 * atan2(sqrt(a), sqrt(1 - a))
    }

    /** GPS bearing from point 1 to point 2 in degrees (0-360). */
    private fun gpsBearing(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
        val dLon = Math.toRadians(lon2 - lon1)
        val lat1R = Math.toRadians(lat1)
        val lat2R = Math.toRadians(lat2)
        val y = sin(dLon) * cos(lat2R)
        val x = cos(lat1R) * sin(lat2R) - sin(lat1R) * cos(lat2R) * cos(dLon)
        return (Math.toDegrees(atan2(y, x)) + 360) % 360
    }

    /** Signed angle difference in degrees (-180..180). */
    private fun angleDiff(a: Double, b: Double): Double {
        var diff = a - b
        while (diff > 180) diff -= 360
        while (diff < -180) diff += 360
        return diff
    }
}
