"""Full pipeline: image/folder/video -> detect -> estimate distance -> annotate.

Examples:
    python -m src.pipeline --source samples/ --out results/annotated
    python -m src.pipeline --source road.mp4 --weights models/best.onnx
"""
import argparse
import time
from pathlib import Path

import cv2

from src.detection.detector import Detector
from src.distance.estimator import DistanceEstimator
from src.utils.config import load_config
from src.utils.visualization import draw

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


class NavigationPipeline:
    def __init__(self, weights, cfg, device=None):
        inf = cfg["inference"]
        self.detector = Detector(weights, conf=inf["conf"], imgsz=inf["imgsz"], device=device)
        cam = cfg["camera"]
        self.estimator = DistanceEstimator(
            cfg["object_heights_m"], hfov_deg=cam["hfov_deg"], focal_px=cam["focal_px"],
            max_distance_m=cam.get("max_distance_m"),
        )

    def process(self, frame):
        """Return (annotated_frame, list of (class_name, distance_m))."""
        width = frame.shape[1]
        dets = self.detector.predict(frame)
        dists = [self.estimator.estimate(d.cls_name, d.height, width) for d in dets]
        return draw(frame, dets, dists), [(d.cls_name, m) for d, m in zip(dets, dists)]


def run_images(pipe, paths, out_dir):
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"skip (cannot read): {p}")
            continue
        annotated, info = pipe.process(frame)
        cv2.imwrite(str(out_dir / f"{p.stem}_annotated.jpg"), annotated)
        print(p.name, "->", [(n, None if d is None else round(d, 1)) for n, d in info])


def run_video(pipe, path, out_dir):
    cap = cv2.VideoCapture(str(path))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    n, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, _ = pipe.process(frame)
        writer.write(annotated)
        n += 1
    cap.release()
    writer.release()
    print(f"{n} frames, {n / (time.time() - t0):.1f} FPS end-to-end")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image, folder of images, or video")
    ap.add_argument("--weights", default=None, help=".pt or .onnx (default: from config)")
    ap.add_argument("--out", default="results/annotated")
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default=None, help="cpu, 0, ...")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pipe = NavigationPipeline(args.weights or cfg["inference"]["weights"], cfg, args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = Path(args.source)
    if src.is_dir():
        run_images(pipe, sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT), out_dir)
    elif src.suffix.lower() in VID_EXT:
        run_video(pipe, src, out_dir)
    else:
        run_images(pipe, [src], out_dir)


if __name__ == "__main__":
    main()
