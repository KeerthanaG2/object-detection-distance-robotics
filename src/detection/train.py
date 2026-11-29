"""Fine-tune a COCO-pretrained YOLOv8n on our 3 classes (transfer learning).

Usage:  python -m src.detection.train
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
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = cfg["train"]
    data_yaml = ROOT / cfg["dataset"]["merged_dir"] / "data.yaml"

    model = YOLO(t["base_model"])  # downloads COCO-pretrained weights
    model.train(
        data=str(data_yaml),
        epochs=args.epochs or t["epochs"],
        imgsz=t["imgsz"],
        batch=t["batch"],
        patience=t["patience"],
        project=str(ROOT / t["project"]),
        name=t["name"],
        device=args.device,
        exist_ok=True,
    )

    best = ROOT / t["project"] / t["name"] / "weights" / "best.pt"
    dst = ROOT / "models" / "best.pt"
    dst.parent.mkdir(exist_ok=True)
    shutil.copy(best, dst)
    print("Saved best weights to", dst)


if __name__ == "__main__":
    main()
