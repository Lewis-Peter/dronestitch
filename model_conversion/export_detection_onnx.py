"""
Export MobileNet-SSDLite object detection model to ONNX for Android NPU inference.

Used for semantic-aware panorama stitching:
  - View angle classification (sky/ground position → horizontal/upward/downward)
  - Semantic-constrained feature matching (filter mismatches)
  - Smart seam line selection (avoid cutting through people/cars)

Model: SSDLite320 with MobileNetV3-Large backbone
  - Input: [1, 3, 320, 320] RGB normalized
  - Output: boxes [N, 4], scores [N], labels [N]
  - COCO 91 categories (80 things + 11 stuff)
  - ~3.4MB INT8, ~30ms on Edge TPU

Usage:
    pip install torch torchvision onnx onnxruntime
    python export_detection_onnx.py
    python export_detection_onnx.py --quantize --output mobilenet_ssd_int8.onnx
"""

import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch


# COCO category names (91 categories, index 0 = background)
COCO_CATEGORIES = [
    "__background__",
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "N/A", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe",
    "N/A", "backpack", "umbrella", "N/A", "N/A",
    "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "N/A",
    "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed",
    "N/A", "dining table", "N/A", "N/A", "toilet",
    "N/A", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "N/A", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


class SSDLiteWrapper(torch.nn.Module):
    """Wrapper to make SSDLite output fixed-format tensors for ONNX export."""

    def __init__(self, model, score_threshold=0.3, max_detections=100):
        super().__init__()
        self.model = model
        self.score_threshold = score_threshold
        self.max_detections = max_detections

    def forward(self, images):
        # SSDLite returns list of dicts, we need fixed tensors
        detections = self.model(images)
        # Take first (and only) batch element
        det = detections[0]
        boxes = det["boxes"]      # [N, 4] in xyxy format
        scores = det["scores"]    # [N]
        labels = det["labels"]    # [N]
        return boxes, scores, labels


def export_ssdlite(output_path: str, quantize: bool = False):
    """Export SSDLite320-MobileNetV3 to ONNX."""
    from torchvision.models.detection import (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
    )

    print("Loading SSDLite320-MobileNetV3-Large (pretrained)...")
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.eval()

    dummy_input = torch.randn(1, 3, 320, 320)

    print(f"Tracing model with input [1, 3, 320, 320]...")
    # SSDLite has complex post-processing that's hard to trace directly.
    # Export the backbone + head, do NMS in Kotlin.
    # Alternative: export the full model with scripting.
    try:
        with torch.no_grad():
            torch.onnx.export(
                model,
                [dummy_input],
                output_path,
                opset_version=13,
                input_names=["images"],
                output_names=["boxes", "scores", "labels"],
                dynamic_axes={
                    "boxes": {0: "num_detections"},
                    "scores": {0: "num_detections"},
                    "labels": {0: "num_detections"},
                },
            )
    except Exception as e:
        print(f"Direct export failed ({e}), trying script-based export...")
        # Fallback: export backbone only and do detection head in Kotlin
        export_backbone_only(model, output_path, dummy_input)

    # Validate
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print(f"ONNX model validated: {output_path}")

    # Test inference
    session = ort.InferenceSession(output_path)
    test_input = np.random.randn(1, 3, 320, 320).astype(np.float32)
    outputs = session.run(None, {"images": test_input})
    for i, out in enumerate(outputs):
        print(f"  Output {i}: shape={np.array(out).shape}, dtype={np.array(out).dtype}")

    model_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"  Model size: {model_size:.1f} MB")

    # Optional INT8 quantization
    if quantize:
        quantized_path = output_path.replace(".onnx", "_int8.onnx")
        print(f"\nQuantizing to INT8: {quantized_path}")
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=output_path,
            model_output=quantized_path,
            weight_type=QuantType.QInt8,
        )

        q_size = os.path.getsize(quantized_path) / 1024 / 1024
        print(f"  Quantized size: {q_size:.1f} MB (compression: {model_size / q_size:.1f}x)")

        # Verify quantized model
        q_session = ort.InferenceSession(quantized_path)
        q_outputs = q_session.run(None, {"images": test_input})
        print(f"  Quantized outputs OK")

    return output_path


def export_backbone_only(model, output_path, dummy_input):
    """Export only the backbone + feature pyramid if full model export fails."""
    backbone = model.backbone
    backbone.eval()

    with torch.no_grad():
        torch.onnx.export(
            backbone,
            dummy_input,
            output_path,
            opset_version=13,
            input_names=["images"],
            output_names=["features"],
        )
    print(f"Backbone-only export: {output_path}")
    print("NOTE: Detection head post-processing must be done in Kotlin.")


def write_labels_file(output_dir: str):
    """Write COCO labels to a text file for Android assets."""
    labels_path = os.path.join(output_dir, "coco_labels.txt")
    with open(labels_path, "w") as f:
        for label in COCO_CATEGORIES:
            f.write(f"{label}\n")
    print(f"Labels written to: {labels_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export MobileNet-SSD to ONNX")
    parser.add_argument("--output", default="mobilenet_ssd.onnx")
    parser.add_argument("--quantize", action="store_true", help="Also produce INT8 model")
    parser.add_argument("--labels", action="store_true", help="Write labels file")
    args = parser.parse_args()

    export_ssdlite(args.output, quantize=args.quantize)

    if args.labels:
        write_labels_file(os.path.dirname(args.output) or ".")
