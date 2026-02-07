package com.dronestitch.stitching

import android.util.Log
import java.util.ArrayDeque

private const val TAG = "GraphUtils"

/**
 * Graph utilities for panorama stitching order determination.
 *
 * Builds an adjacency graph from pairwise matches, finds the most-connected
 * node as the reference image, and determines stitching order via BFS.
 *
 * Reference: AutoPano360/autopano/graph.py find_stitching_order(), find_graph_center()
 */
object GraphUtils {

    /**
     * Build adjacency list from match data.
     *
     * @param matchPairs Set of matched pairs (i, j) with inlier counts
     * @return Map of node -> [(neighbor, inlierCount)]
     */
    fun buildAdjacency(
        matchPairs: Map<Pair<Int, Int>, Int>,
    ): Map<Int, List<Pair<Int, Int>>> {
        val adj = mutableMapOf<Int, MutableList<Pair<Int, Int>>>()

        for ((pair, inliers) in matchPairs) {
            val (i, j) = pair
            adj.getOrPut(i) { mutableListOf() }.add(j to inliers)
            adj.getOrPut(j) { mutableListOf() }.add(i to inliers)
        }

        return adj
    }

    /**
     * Find the graph center (node that minimizes max distance to all others).
     * Falls back to most-connected node if graph is disconnected.
     */
    fun findGraphCenter(adjacency: Map<Int, List<Pair<Int, Int>>>): Int {
        if (adjacency.isEmpty()) return 0

        val nodes = adjacency.keys.toList()

        // Compute eccentricity for each node (max BFS distance)
        var bestNode = nodes[0]
        var bestEccentricity = Int.MAX_VALUE

        for (node in nodes) {
            val distances = bfsDistances(node, adjacency)
            val eccentricity = distances.values.maxOrNull() ?: Int.MAX_VALUE

            if (eccentricity < bestEccentricity) {
                bestEccentricity = eccentricity
                bestNode = node
            }
        }

        return bestNode
    }

    /**
     * Find stitching order via BFS from the graph center.
     * Returns ordered list of image indices, starting from reference.
     */
    fun findStitchingOrder(
        adjacency: Map<Int, List<Pair<Int, Int>>>,
    ): List<Int> {
        if (adjacency.isEmpty()) return emptyList()

        val center = findGraphCenter(adjacency)
        val order = mutableListOf<Int>()
        val visited = mutableSetOf<Int>()
        val queue = ArrayDeque<Int>()

        queue.add(center)
        visited.add(center)

        while (queue.isNotEmpty()) {
            val current = queue.poll()
            order.add(current)

            // Sort neighbors by inlier count (descending) for deterministic order
            val neighbors = adjacency[current] ?: emptyList()
            val sorted = neighbors.sortedByDescending { it.second }

            for ((neighbor, _) in sorted) {
                if (neighbor !in visited) {
                    visited.add(neighbor)
                    queue.add(neighbor)
                }
            }
        }

        Log.i(TAG, "Stitching order: $order (center=$center)")
        return order
    }

    /**
     * Check if the graph is fully connected.
     */
    fun isConnected(adjacency: Map<Int, List<Pair<Int, Int>>>): Boolean {
        if (adjacency.isEmpty()) return true
        val start = adjacency.keys.first()
        val visited = bfsDistances(start, adjacency)
        return visited.size == adjacency.size
    }

    private fun bfsDistances(
        start: Int,
        adjacency: Map<Int, List<Pair<Int, Int>>>,
    ): Map<Int, Int> {
        val distances = mutableMapOf(start to 0)
        val queue = ArrayDeque<Int>()
        queue.add(start)

        while (queue.isNotEmpty()) {
            val current = queue.poll()
            val currentDist = distances[current]!!

            for ((neighbor, _) in adjacency[current] ?: emptyList()) {
                if (neighbor !in distances) {
                    distances[neighbor] = currentDist + 1
                    queue.add(neighbor)
                }
            }
        }

        return distances
    }
}
