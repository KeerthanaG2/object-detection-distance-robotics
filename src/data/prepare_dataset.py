"""Download public Roboflow datasets and merge them into ONE 3-class YOLO dataset.

Why merge: no single public dataset has cone + barrier + stop sign together (BDD100K has
none of cone/barrier). So we take the classes we need from different datasets and
re-number them: cone=0, barrier=1, stop_sign=2.

Why we RE-SPLIT instead of using the datasets' own train/valid/test folders:
  * Some sources have no valid/test folder at all, or one that only holds one class,
    so validation would not measure all three classes.
  * Roboflow exports often contain several augmented copies of one photo. A plain random
    split would put copies of the same photo in train AND valid (data leakage -> fake
    high mAP). So we split by "photo" (the file name before '.rf.'), never by file.
  * We split each source separately, so every source contributes to train/valid/test.

Usage:
    python -m src.data.prepare_dataset --api-key YOUR_ROBOFLOW_KEY
    python -m src.data.prepare_dataset --skip-download      # if already downloaded
"""
import argparse
import random
import shutil
from pathlib import Path

import yaml

from src.utils.config import ROOT, load_config

SOURCE_FOLDERS = ["train", "valid", "val", "test"]  # all folders a Roboflow export may have


def download_source(src: dict, api_key: str, download_dir: Path) -> Path:
    from roboflow import Roboflow  # imported here so the merge works without it

    target = download_dir / src["name"]
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(src["workspace"]).project(src["project"])
    project.version(src["version"]).download("yolov8", location=str(target))
    return target


def photo_key(filename: str) -> str:
    """Roboflow names augmented copies like  'photo_jpg.rf.<hash>.jpg'. Same photo -> same key."""
    return filename.split(".rf.")[0]


def collect_source(src_dir: Path, class_map: dict, class_ids: dict, prefix: str) -> list:
    """Read every image of a source (all its folders) and rewrite labels to our class ids.

    Returns a list of dicts: {img, name, lines, group}. Images with none of our
    classes are skipped (they would teach the model that real objects are background).
    """
    with open(src_dir / "data.yaml", "r", encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    print(f"[{prefix}] classes in source: {names}")

    lowered = {k.lower(): v for k, v in class_map.items()}
    id_map = {i: class_ids[lowered[n.lower()]] for i, n in enumerate(names) if n.lower() in lowered}
    if not id_map:
        raise SystemExit(f"None of {list(class_map)} found in {names}. Fix class_map in config.yaml")

    items = []
    for folder in SOURCE_FOLDERS:
        img_dir, lbl_dir = src_dir / folder / "images", src_dir / folder / "labels"
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.iterdir()):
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
            if kept:
                items.append({"img": img, "name": f"{prefix}_{img.name}", "lines": kept,
                              "group": f"{prefix}:{photo_key(img.name)}"})
    return items


def split_by_photo(items: list, fractions: dict, seed: int) -> dict:
    """Split items into train/valid/test, keeping all copies of a photo together."""
    groups = {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    n = len(keys)
    if n < 3:  # too small to split
        n_val = n_test = 0
    else:
        n_val = max(1, round(n * fractions["valid"]))
        n_test = max(1, round(n * fractions["test"]))
    parts = {"valid": keys[:n_val], "test": keys[n_val:n_val + n_test], "train": keys[n_val + n_test:]}
    return {split: [it for k in ks for it in groups[k]] for split, ks in parts.items()}


def write_split(items: list, split: str, out_dir: Path, class_names: list, counts: dict):
    (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)
    for it in items:
        shutil.copy(it["img"], out_dir / split / "images" / it["name"])
        (out_dir / split / "labels" / (Path(it["name"]).stem + ".txt")).write_text("\n".join(it["lines"]))
        for line in it["lines"]:
            counts[split][class_names[int(line.split()[0])]] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    class_names = cfg["classes"]
    class_ids = {c: i for i, c in enumerate(class_names)}
    ds = cfg["dataset"]
    fractions = ds.get("split", {"train": 0.8, "valid": 0.1, "test": 0.1})
    seed = ds.get("seed", 0)
    download_dir, out_dir = ROOT / ds["download_dir"], ROOT / ds["merged_dir"]
    if out_dir.exists():
        shutil.rmtree(out_dir)

    counts = {s: {c: 0 for c in class_names} for s in ("train", "valid", "test")}
    images = {s: 0 for s in counts}
    for src in ds["sources"]:
        src_dir = download_dir / src["name"]
        if not args.skip_download:
            if not args.api_key:
                raise SystemExit("Need --api-key (or use --skip-download)")
            src_dir = download_source(src, args.api_key, download_dir)
        items = collect_source(src_dir, src["class_map"], class_ids, src["name"])
        for split, split_items in split_by_photo(items, fractions, seed).items():
            write_split(split_items, split, out_dir, class_names, counts)
            images[split] += len(split_items)

    data_yaml = {"path": str(out_dir.resolve()), "train": "train/images", "val": "valid/images",
                 "test": "test/images", "names": {i: c for c, i in class_ids.items()}}
    with open(out_dir / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print("\nMerged dataset (boxes per class):")
    print(f"{'split':8s}{'images':>8s}" + "".join(f"{c:>12s}" for c in class_names))
    for s in counts:
        print(f"{s:8s}{images[s]:>8d}" + "".join(f"{counts[s][c]:>12d}" for c in class_names))
    thin = [(s, c) for s in ("valid", "test") for c in class_names if counts[s][c] < 20]
    if thin:
        print("\nWARNING: fewer than 20 boxes for", thin, "-> metrics for these are noisy.")
    print("Saved:", out_dir / "data.yaml")


if __name__ == "__main__":
    main()
