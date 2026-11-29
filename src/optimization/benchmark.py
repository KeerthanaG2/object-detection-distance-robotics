"""Compare FPS (and optionally accuracy) of the model variants on CPU and GPU.

Timing includes pre-processing + inference + NMS (what a real app pays per frame).

Usage:
    python -m src.optimization.benchmark --pt models/best.pt --onnx models/best.onnx \
        --int8 models/best_int8.onnx --image samples/road.jpg --data data/merged/data.yaml
"""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def load_image(path, size=640):
    if path:
        return cv2.imread(path)
    return (np.random.rand(size, size, 3) * 255).astype(np.uint8)  # fallback: random image


def measure_fps(weights, device, image, imgsz=640, warmup=10, runs=50):
    model = YOLO(weights, task="detect")
    for _ in range(warmup):
        model.predict(image, imgsz=imgsz, device=device, verbose=False)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(image, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    ms = float(np.mean(times))
    return ms, 1000.0 / ms


def map50(weights, data, device, imgsz=640, split="test"):
    """mAP50 overall + per class. Default split is 'test': best.pt was CHOSEN using the
    valid split, so valid scores are slightly optimistic. Test was never used to pick anything."""
    model = YOLO(weights, task="detect")
    metrics = model.val(data=data, split=split, imgsz=imgsz, device=device, verbose=False, plots=False)
    per_class = {model.names[int(i)]: float(a) for i, a in zip(metrics.box.ap_class_index, metrics.box.ap50)}
    return float(metrics.box.map50), per_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="models/best.pt")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--int8", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--data", default=None, help="data.yaml -> also report mAP50")
    ap.add_argument("--split", default="test", help="which split to score accuracy on (default: test)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out", default="results/benchmark.md")
    args = ap.parse_args()

    image = load_image(args.image, args.imgsz)
    has_gpu = torch.cuda.is_available()

    # (label, weights, device). INT8 is meant for CPU, so it is only run there.
    jobs = [("PyTorch FP32", args.pt, "cpu")]
    if has_gpu:
        jobs.append(("PyTorch FP32", args.pt, "0"))
    if args.onnx:
        jobs.append(("ONNX FP32", args.onnx, "cpu"))
    if args.int8:
        jobs.append(("ONNX INT8", args.int8, "cpu"))

    rows, map_cache = [], {}
    for label, w, dev in jobs:
        ms, fps = measure_fps(w, dev, image, args.imgsz, runs=args.runs)
        acc, per_class = "", ""
        if args.data:
            if w not in map_cache:
                map_cache[w] = map50(w, args.data, "cpu", args.imgsz, args.split)
            overall, pc = map_cache[w]
            acc = f"{overall:.3f}"
            per_class = " / ".join(f"{k} {v:.2f}" for k, v in pc.items())
        size = Path(w).stat().st_size / 1e6
        rows.append((label, "GPU" if dev != "cpu" else "CPU", size, ms, fps, acc, per_class))
        print(f"{label:14s} {rows[-1][1]}  {size:6.2f} MB  {ms:7.1f} ms  {fps:6.1f} FPS  mAP50={acc}  [{per_class}]")

    lines = [f"CPU threads: {os.cpu_count()} | GPU: {torch.cuda.get_device_name(0) if has_gpu else 'none'}",
             f"Accuracy (mAP50) measured on the '{args.split}' split" if args.data else "",
             "", "| Model | Device | Size (MB) | Latency (ms) | FPS | mAP50 | Per class mAP50 |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.1f} | {r[4]:.1f} | {r[5] or '-'} | {r[6] or '-'} |"
              for r in rows]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nSaved", args.out)


if __name__ == "__main__":
    main()
