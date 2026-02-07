"""
Export SuperPoint CNN backbone to ONNX format for Android NNAPI inference.

Only exports the CNN backbone (encoder + detection/descriptor heads).
Post-processing (softmax, NMS, descriptor sampling) is done in Kotlin on device.

Output tensors:
  - scores: [1, 65, H/8, W/8]  (raw logits, 64 cells + 1 dustbin)
  - descriptors: [1, 256, H/8, W/8]  (raw descriptor map)

Usage:
    pip install torch lightglue onnx onnxruntime
    python export_superpoint_onnx.py
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort


class SuperPointBackbone(nn.Module):
    """SuperPoint CNN backbone extracted from lightglue's SuperPoint."""

    def __init__(self, sp):
        super().__init__()
        self.relu = sp.relu
        self.pool = sp.pool
        # Encoder
        self.conv1a = sp.conv1a
        self.conv1b = sp.conv1b
        self.conv2a = sp.conv2a
        self.conv2b = sp.conv2b
        self.conv3a = sp.conv3a
        self.conv3b = sp.conv3b
        self.conv4a = sp.conv4a
        self.conv4b = sp.conv4b
        # Detection head
        self.convPa = sp.convPa
        self.convPb = sp.convPb
        # Descriptor head
        self.convDa = sp.convDa
        self.convDb = sp.convDb

    def forward(self, x: torch.Tensor):
        # Encoder
        x = self.relu(self.conv1a(x))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))

        # Detection head -> raw scores [1, 65, H/8, W/8]
        cPa = self.relu(self.convPa(x))
        scores = self.convPb(cPa)

        # Descriptor head -> raw descriptors [1, 256, H/8, W/8]
        cDa = self.relu(self.convDa(x))
        descriptors = self.convDb(cDa)

        return scores, descriptors


def export_onnx(output_path: str, height: int = 480, width: int = 640):
    """Export SuperPoint backbone to ONNX."""
    from lightglue import SuperPoint

    print(f"Loading SuperPoint model...")
    sp = SuperPoint(max_num_keypoints=2048).eval()
    backbone = SuperPointBackbone(sp).eval()

    example_input = torch.randn(1, 1, height, width)

    print(f"Exporting to ONNX: {output_path}")
    torch.onnx.export(
        backbone,
        (example_input,),
        output_path,
        opset_version=18,
        input_names=["image"],
        output_names=["scores", "descriptors"],
        dynamic_axes=None,  # Static shape for NPU compatibility
    )

    # Validate
    model = onnx.load(output_path)
    onnx.checker.check_model(model)
    print(f"ONNX model validated successfully.")

    # Test with ONNX Runtime
    session = ort.InferenceSession(output_path)
    test_input = np.random.randn(1, 1, height, width).astype(np.float32)
    scores, descriptors = session.run(None, {"image": test_input})
    print(f"  scores shape: {scores.shape}")       # [1, 65, 60, 80]
    print(f"  descriptors shape: {descriptors.shape}")  # [1, 256, 60, 80]

    # Compare with PyTorch output
    with torch.no_grad():
        pt_scores, pt_desc = backbone(torch.from_numpy(test_input))
    score_diff = np.max(np.abs(scores - pt_scores.numpy()))
    desc_diff = np.max(np.abs(descriptors - pt_desc.numpy()))
    print(f"  Max score diff (PyTorch vs ONNX): {score_diff:.6f}")
    print(f"  Max descriptor diff: {desc_diff:.6f}")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export SuperPoint to ONNX")
    parser.add_argument("--output", default="superpoint_480x640.onnx")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    export_onnx(args.output, args.height, args.width)
