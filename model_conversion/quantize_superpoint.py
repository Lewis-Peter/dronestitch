"""
Quantize SuperPoint ONNX model to INT8 for faster NPU inference.

Supports:
  - Dynamic quantization (no calibration data needed)
  - Static quantization (with calibration images for best quality)

Usage:
    python quantize_superpoint.py --input superpoint_480x640.onnx --mode dynamic
    python quantize_superpoint.py --input superpoint_480x640.onnx --mode static --calib-dir ./calib_images/
"""

import argparse
import glob
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantType,
    quantize_dynamic,
    quantize_static,
)


class DroneImageCalibrationReader(CalibrationDataReader):
    """Calibration data reader using drone images for static quantization."""

    def __init__(self, calib_dir: str, height: int = 480, width: int = 640, max_images: int = 50):
        self.height = height
        self.width = width

        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(glob.glob(os.path.join(calib_dir, ext)))
        self.image_paths = self.image_paths[:max_images]

        if not self.image_paths:
            raise ValueError(f"No calibration images found in {calib_dir}")

        print(f"Found {len(self.image_paths)} calibration images")
        self.index = 0

    def get_next(self):
        if self.index >= len(self.image_paths):
            return None

        path = self.image_paths[self.index]
        self.index += 1

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return self.get_next()

        img = cv2.resize(img, (self.width, self.height))
        img = img.astype(np.float32) / 255.0
        img = img[np.newaxis, np.newaxis, :, :]

        return {"image": img}

    def rewind(self):
        self.index = 0


def quantize_model(input_path: str, output_path: str, mode: str = "dynamic",
                   calib_dir: str = None, height: int = 480, width: int = 640):
    """Quantize the ONNX model."""

    print(f"Quantization mode: {mode}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")

    if mode == "dynamic":
        quantize_dynamic(
            model_input=input_path,
            model_output=output_path,
            weight_type=QuantType.QInt8,
        )
    elif mode == "static":
        if calib_dir is None:
            raise ValueError("--calib-dir required for static quantization")

        reader = DroneImageCalibrationReader(calib_dir, height, width)
        quantize_static(
            model_input=input_path,
            model_output=output_path,
            calibration_data_reader=reader,
            quant_format=ort.quantization.QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
        )

    # Validate
    model = onnx.load(output_path)
    onnx.checker.check_model(model)

    original_size = os.path.getsize(input_path) / 1024 / 1024
    quantized_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"Original size: {original_size:.2f} MB")
    print(f"Quantized size: {quantized_size:.2f} MB")
    print(f"Compression ratio: {original_size / quantized_size:.1f}x")

    # Compare outputs
    print("\nComparing float32 vs INT8 outputs...")
    sess_fp32 = ort.InferenceSession(input_path)
    sess_int8 = ort.InferenceSession(output_path)

    test_input = np.random.randn(1, 1, height, width).astype(np.float32)
    fp32_scores, fp32_desc = sess_fp32.run(None, {"image": test_input})
    int8_scores, int8_desc = sess_int8.run(None, {"image": test_input})

    score_diff = np.mean(np.abs(fp32_scores - int8_scores))
    desc_diff = np.mean(np.abs(fp32_desc - int8_desc))
    print(f"  Mean score diff: {score_diff:.6f}")
    print(f"  Mean descriptor diff: {desc_diff:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize SuperPoint ONNX model")
    parser.add_argument("--input", required=True, help="Input ONNX model path")
    parser.add_argument("--output", default=None, help="Output path (default: input_int8.onnx)")
    parser.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    parser.add_argument("--calib-dir", default=None, help="Calibration images directory")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    if args.output is None:
        base = os.path.splitext(args.input)[0]
        args.output = f"{base}_int8.onnx"

    quantize_model(args.input, args.output, args.mode, args.calib_dir, args.height, args.width)
