"""Make the model lighter for edge devices.

Step 1: export PyTorch (.pt) -> ONNX (FP32). Portable, runs on CPU/GPU/mobile runtimes.
Step 2: INT8 static quantization with ONNX Runtime. Weights AND activations become
        8-bit integers (about 2x smaller than this ONNX file). A few real images are used
        for "calibration" so the quantizer knows the range of values in each layer.

Usage:
    python -m src.optimization.export_quantize --weights models/best.pt --calib data/merged/valid/images
"""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from ultralytics import YOLO


def export_onnx(weights: str, imgsz: int = 640) -> Path:
    # opset >= 13 is required for per-channel INT8 (DequantizeLinear with an axis)
    path = YOLO(weights).export(format="onnx", imgsz=imgsz, opset=13, simplify=False, dynamic=False)
    return Path(path)


def letterbox_blob(img_bgr, size):
    """Resize keeping aspect ratio, pad to size x size, return NCHW float32 in 0..1."""
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img_bgr, (nw, nh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    rgb = canvas[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(rgb, dtype=np.float32)[None] / 255.0


class ImageCalibrationReader(CalibrationDataReader):
    def __init__(self, image_dir, input_name, size, limit=100):
        files = sorted(p for p in Path(image_dir).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:limit]
        if not files:
            raise SystemExit(f"No calibration images in {image_dir}")
        self.files, self.name, self.size, self.i = files, input_name, size, 0

    def get_next(self):
        while self.i < len(self.files):
            img = cv2.imread(str(self.files[self.i]))
            self.i += 1
            if img is not None:
                return {self.name: letterbox_blob(img, self.size)}
        return None


def detect_head_nodes(model) -> list:
    """Names of the nodes in YOLO's Detect head (the last '/model.N/' block)."""
    ids = [int(m.group(1)) for n in model.graph.node if (m := re.match(r"/model\.(\d+)/", n.name))]
    last = max(ids)
    return [n.name for n in model.graph.node if n.name.startswith(f"/model.{last}/")]


def quantize_int8(onnx_fp32: Path, calib_dir: str, imgsz: int = 640, limit: int = 100) -> Path:
    """INT8 backbone + neck, FP32 detection head.

    Why keep the head in FP32: its output mixes box values (0..640) and class scores
    (0..1) in one tensor. An 8-bit grid wide enough for the boxes rounds all the class
    scores to ~0, so the fully-INT8 model detects nothing. Keeping the head in FP32
    costs little speed (the head is a small part of the compute) but keeps accuracy.
    """
    out = onnx_fp32.with_name(onnx_fp32.stem + "_int8.onnx")
    input_name = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    quantize_static(
        str(onnx_fp32), str(out),
        ImageCalibrationReader(calib_dir, input_name, imgsz, limit),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=detect_head_nodes(onnx.load(str(onnx_fp32))),
    )
    # keep class names / image size metadata so Ultralytics can load the INT8 model
    src, dst = onnx.load(str(onnx_fp32)), onnx.load(str(out))
    del dst.metadata_props[:]
    dst.metadata_props.extend(src.metadata_props)
    onnx.save(dst, str(out))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--calib", required=True, help="folder of images used for calibration")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n-calib", type=int, default=100)
    args = ap.parse_args()

    fp32 = export_onnx(args.weights, args.imgsz)
    int8 = quantize_int8(fp32, args.calib, args.imgsz, args.n_calib)
    for p in (Path(args.weights), fp32, int8):
        print(f"{p.name:25s} {p.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
