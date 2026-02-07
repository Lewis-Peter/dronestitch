"""
Export LightGlue matcher to ONNX format for CPU inference on Android.

LightGlue is a Transformer-based matcher that runs CPU-only on Android
(Transformer ops are not well supported by NNAPI/Edge TPU).

Fixed input shape: 1024 keypoints x 256 descriptors per image.

Usage:
    pip install torch lightglue onnx onnxruntime
    python export_lightglue_onnx.py
"""

import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


class LightGlueWrapper(nn.Module):
    """Wrapper around LightGlue for ONNX export with fixed-size inputs."""

    def __init__(self, max_keypoints: int = 1024):
        super().__init__()
        from lightglue import LightGlue

        self.max_keypoints = max_keypoints
        self.lg = LightGlue(features="superpoint").eval()

    def forward(
        self,
        kpts0: torch.Tensor,
        desc0: torch.Tensor,
        kpts1: torch.Tensor,
        desc1: torch.Tensor,
    ):
        """
        Args:
            kpts0: [1, N, 2] keypoints for image 0
            desc0: [1, N, 256] descriptors for image 0
            kpts1: [1, M, 2] keypoints for image 1
            desc1: [1, M, 256] descriptors for image 1

        Returns:
            matches: [K, 2] matched indices
            scores: [K] match confidence scores
        """
        data = {
            "image0": {
                "keypoints": kpts0,
                "descriptors": desc0,
                "image_size": torch.tensor([[640.0, 480.0]]),
            },
            "image1": {
                "keypoints": kpts1,
                "descriptors": desc1,
                "image_size": torch.tensor([[640.0, 480.0]]),
            },
        }

        result = self.lg(data)
        matches = result["matches"][0]  # [K, 2]
        scores = result["matching_scores0"][0]  # [N] (confidence per kpt0)

        return matches, scores


def export_lightglue(output_path: str, max_keypoints: int = 1024):
    """Export LightGlue to ONNX.

    Note: LightGlue has dynamic shapes internally (variable number of matches).
    ONNX export may require using torch.onnx with opset 17+ and careful tracing.
    If direct export fails, consider using the lightglue-onnx package instead.
    """
    print(f"Loading LightGlue model (max_keypoints={max_keypoints})...")

    try:
        # Try using the lightglue-onnx package first (recommended approach)
        from lightglue_onnx import LightGlueOnnxRunner

        print("Using lightglue-onnx package for export...")
        runner = LightGlueOnnxRunner.export(
            output_path,
            features="superpoint",
            max_num_keypoints=max_keypoints,
        )
        print(f"LightGlue ONNX exported via lightglue-onnx: {output_path}")
        return output_path

    except ImportError:
        print("lightglue-onnx not available, attempting manual export...")

    # Manual export (may have issues with dynamic shapes)
    wrapper = LightGlueWrapper(max_keypoints).eval()

    kpts0 = torch.randn(1, max_keypoints, 2)
    desc0 = torch.randn(1, max_keypoints, 256)
    kpts1 = torch.randn(1, max_keypoints, 2)
    desc1 = torch.randn(1, max_keypoints, 256)

    print("Tracing LightGlue model...")
    try:
        torch.onnx.export(
            wrapper,
            (kpts0, desc0, kpts1, desc1),
            output_path,
            opset_version=17,
            input_names=["kpts0", "desc0", "kpts1", "desc1"],
            output_names=["matches", "scores"],
            dynamic_axes={
                "matches": {0: "num_matches"},
                "scores": {0: "num_matches"},
            },
        )

        model = onnx.load(output_path)
        onnx.checker.check_model(model)
        print(f"LightGlue ONNX exported: {output_path}")

    except Exception as e:
        print(f"Manual ONNX export failed: {e}")
        print("\nRecommended alternatives:")
        print("  1. pip install lightglue-onnx  (then re-run this script)")
        print("  2. Use FLANN matching on-device instead (FastMode)")
        print("  3. Export with torch.onnx.dynamo_export (requires PyTorch 2.1+)")
        return None

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export LightGlue to ONNX")
    parser.add_argument("--output", default="lightglue.onnx")
    parser.add_argument("--max-keypoints", type=int, default=1024)
    args = parser.parse_args()

    export_lightglue(args.output, args.max_keypoints)
