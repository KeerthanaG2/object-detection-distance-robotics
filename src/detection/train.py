"""Fine-tune a COCO-pretrained YOLOv8n on our 3 classes (transfer learning).

Usage:
    python -m src.detection.train                         # -> models/best.pt
    python -m src.detection.train --tag v2 --cls-pw 0.3   # -> models/best_v2.pt (v1 is kept)

--cls-pw makes rare classes count more in the classification loss
(0 = off, 1 = full inverse-frequency; small values like 0.3 are gentle).
"""
import argparse
import shutil

from ultralytics import YOLO

from src.utils.config import ROOT, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override config (use 3 for a quick test)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="", help="name suffix so a new run does not overwrite the old one")
    ap.add_argument("--cls-pw", type=float, default=0.0, help="class-imbalance weighting, 0..1")
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = cfg["train"]
    data_yaml = ROOT / cfg["dataset"]["merged_dir"] / "data.yaml"
    suffix = f"_{args.tag}" if args.tag else ""

    model = YOLO(t["base_model"])  # downloads COCO-pretrained weights
    model.train(
        data=str(data_yaml),
        epochs=args.epochs or t["epochs"],
        imgsz=t["imgsz"],
        batch=t["batch"],
        patience=t["patience"],
        project=str(ROOT / t["project"]),
        name=t["name"] + suffix,
        device=args.device,
        cls_pw=args.cls_pw,
        exist_ok=True,
    )

    best = ROOT / t["project"] / (t["name"] + suffix) / "weights" / "best.pt"
    dst = ROOT / "models" / f"best{suffix}.pt"
    dst.parent.mkdir(exist_ok=True)
    shutil.copy(best, dst)
    print("Saved best weights to", dst)


if __name__ == "__main__":
    main()
