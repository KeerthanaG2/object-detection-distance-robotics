"""Download public Roboflow datasets and merge them into ONE 3-class YOLO dataset.

Why: no single public dataset has cone + barrier + stop sign together (BDD100K has
none of cone/barrier). So we take the classes we need from different datasets and
re-number them: cone=0, barrier=1, stop_sign=2.

Usage:
    python -m src.data.prepare_dataset --api-key YOUR_ROBOFLOW_KEY
    python -m src.data.prepare_dataset --skip-download      # if already downloaded
"""
import argparse
import shutil
from pathlib import Path

import yaml

from src.utils.config import ROOT, load_config

SPLITS = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}


def download_source(src: dict, api_key: str, download_dir: Path) -> Path:
    from roboflow import Roboflow  # imported here so merge works without it

    target = download_dir / src["name"]
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(src["workspace"]).project(src["project"])
    project.version(src["version"]).download("yolov8", location=str(target))
    return target


def merge_source(src_dir: Path, class_map: dict, class_ids: dict, out_dir: Path, prefix: str):
    """Copy images + rewrite labels with new class ids. Returns {class: box_count}."""
    with open(src_dir / "data.yaml", "r", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    print(f"[{prefix}] classes in source: {names}")

    # old class id -> new class id (only for classes we keep)
    lowered = {k.lower(): v for k, v in class_map.items()}
    id_map = {i: class_ids[lowered[n.lower()]] for i, n in enumerate(names) if n.lower() in lowered}
    if not id_map:
        raise SystemExit(f"None of {list(class_map)} found in {names}. Fix class_map in config.yaml")

    counts = {c: 0 for c in class_ids}
    inv = {v: k for k, v in class_ids.items()}
    for folder, split in SPLITS.items():
        img_dir, lbl_dir = src_dir / folder / "images", src_dir / folder / "labels"
        if not img_dir.exists():
            continue
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in img_dir.iterdir():
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                continue
            kept = []
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) != 5:  # skip polygon / malformed lines (boxes only)
                    continue
                old = int(float(parts[0]))
                if old in id_map:
                    kept.append(f"{id_map[old]} {' '.join(parts[1:])}")
                    counts[inv[id_map[old]]] += 1
            if not kept:  # image has none of our classes -> skip it
                continue
            new_name = f"{prefix}_{img.name}"
            shutil.copy(img, out_dir / split / "images" / new_name)
            (out_dir / split / "labels" / f"{prefix}_{img.stem}.txt").write_text("\n".join(kept))
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    class_ids = {c: i for i, c in enumerate(cfg["classes"])}
    download_dir = ROOT / cfg["dataset"]["download_dir"]
    out_dir = ROOT / cfg["dataset"]["merged_dir"]
    if out_dir.exists():
        shutil.rmtree(out_dir)

    total = {c: 0 for c in class_ids}
    for src in cfg["dataset"]["sources"]:
        src_dir = download_dir / src["name"]
        if not args.skip_download:
            if not args.api_key:
                raise SystemExit("Need --api-key (or use --skip-download)")
            src_dir = download_source(src, args.api_key, download_dir)
        counts = merge_source(src_dir, src["class_map"], class_ids, out_dir, src["name"])
        for k, v in counts.items():
            total[k] += v

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "names": {i: c for c, i in class_ids.items()},
    }
    if (out_dir / "test" / "images").exists():
        data_yaml["test"] = "test/images"
    with open(out_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print("\nBoxes per class in merged dataset:", total)
    for split in ("train", "valid", "test"):
        d = out_dir / split / "images"
        if d.exists():
            print(f"  {split}: {len(list(d.iterdir()))} images")
    print("Saved:", out_dir / "data.yaml")


if __name__ == "__main__":
    main()
