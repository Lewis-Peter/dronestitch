"""
Export MobileNet-SSDLite (backbone + head, no NMS) to ONNX for Android NPU.

Outputs raw classification logits and box regressions per anchor.
NMS and decoding are done on-device in Kotlin (DetectionInference.kt).

Output format:
  - cls_logits: [1, num_anchors, 91] classification scores
  - bbox_regression: [1, num_anchors, 4] box deltas

Usage:
    python export_detection_v2.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort


class SSDHeadExportWrapper(nn.Module):
    """Wraps SSDLite backbone + head, outputs raw predictions (no NMS)."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head

    def forward(self, images: torch.Tensor):
        features = self.backbone(images)
        features_list = list(features.values())
        head_outputs = self.head(features_list)
        cls_logits = head_outputs["cls_logits"]
        bbox_regression = head_outputs["bbox_regression"]
        return cls_logits, bbox_regression


def main():
    from torchvision.models.detection import (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
    )

    print("Loading SSDLite320-MobileNetV3-Large...")
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.eval()

    wrapper = SSDHeadExportWrapper(model)
    wrapper.eval()

    dummy = torch.randn(1, 3, 320, 320)

    # Test wrapper output shapes
    with torch.no_grad():
        test_cls, test_box = wrapper(dummy)
        num_anchors = test_cls.shape[1]
        num_classes = test_cls.shape[2]
        print(f"Anchors: {num_anchors}, Classes: {num_classes}")
        print(f"  cls_logits: {test_cls.shape}")
        print(f"  bbox_regression: {test_box.shape}")

    # Generate and save default anchors
    with torch.no_grad():
        features = model.backbone(dummy)
        features_list = list(features.values())
        # Create a simple image_list-like object
        class FakeImageList:
            def __init__(self, t):
                self.tensors = t
                self.image_sizes = [(320, 320)]
        fake_il = FakeImageList(dummy)
        anchors = model.anchor_generator(image_list=fake_il, feature_maps=features_list)
        all_anchors = anchors[0]  # [num_anchors, 4] xyxy pixel coords
        print(f"  Default anchors: {all_anchors.shape}")

    anchor_path = "ssd_anchors.npy"
    np.save(anchor_path, all_anchors.numpy())
    print(f"  Saved anchors to {anchor_path}")

    # Export to ONNX
    output_path = "mobilenet_ssd_v2.onnx"
    print(f"\nExporting to ONNX: {output_path}")

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            output_path,
            opset_version=13,
            input_names=["images"],
            output_names=["cls_logits", "bbox_regression"],
        )

    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validated")

    # Test inference
    sess = ort.InferenceSession(output_path)
    test_input = np.random.randn(1, 3, 320, 320).astype(np.float32)
    outputs = sess.run(None, {"images": test_input})
    print(f"  cls_logits: {outputs[0].shape}")
    print(f"  bbox_regression: {outputs[1].shape}")

    model_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"  Model size: {model_size:.1f} MB")

    # INT8 quantization
    quantized_path = "mobilenet_ssd_int8.onnx"
    print(f"\nQuantizing to INT8: {quantized_path}")
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=output_path,
        model_output=quantized_path,
        weight_type=QuantType.QInt8,
    )

    q_size = os.path.getsize(quantized_path) / 1024 / 1024
    print(f"  Quantized size: {q_size:.1f} MB ({model_size / q_size:.1f}x compression)")

    # Generate Kotlin anchor constant
    anchors_flat = all_anchors.numpy().flatten()
    print(f"\n// Paste into DetectionInference.kt companion object:")
    print(f"// val SSD_ANCHORS = floatArrayOf(/* {len(anchors_flat)} values, {num_anchors} anchors */)")
    print(f"// Or load from assets/models/ssd_anchors.bin")

    # Save as raw float binary for easy loading in Kotlin
    bin_path = "ssd_anchors.bin"
    anchors_flat.astype(np.float32).tofile(bin_path)
    print(f"  Saved binary anchors to {bin_path} ({os.path.getsize(bin_path)} bytes)")

    print("\nDone! Copy these to app/src/main/assets/models/:")
    print(f"  - {quantized_path}")
    print(f"  - {bin_path}")


if __name__ == "__main__":
    main()
