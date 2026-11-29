import cv2
import numpy as np
import yaml

from src.data.prepare_dataset import collect_source, photo_key, split_by_photo

CLASS_IDS = {"cone": 0, "barrier": 1, "stop_sign": 2}


def make_source(base, names, rows):
    """rows: (folder, filename, label_lines). Mimics a Roboflow YOLOv8 export."""
    (base).mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"names": names}, open(base / "data.yaml", "w"))
    for folder, fname, lines in rows:
        (base / folder / "images").mkdir(parents=True, exist_ok=True)
        (base / folder / "labels").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(base / folder / "images" / fname), np.zeros((32, 32, 3), np.uint8))
        stem = fname.rsplit(".", 1)[0]
        (base / folder / "labels" / f"{stem}.txt").write_text("\n".join(lines))


def test_photo_key_groups_augmented_copies():
    assert photo_key("road_12_jpg.rf.aaa111.jpg") == photo_key("road_12_jpg.rf.bbb222.jpg")
    assert photo_key("road_12_jpg.rf.aaa111.jpg") != photo_key("road_13_jpg.rf.aaa111.jpg")


def test_collect_remaps_classes_and_skips_unwanted(tmp_path):
    make_source(tmp_path / "s", ["Cone", "Drum", "Barrier"], [
        ("train", "a_jpg.rf.x.jpg", ["0 0.5 0.5 0.2 0.2", "1 0.1 0.1 0.1 0.1"]),  # cone + drum(dropped)
        ("train", "b_jpg.rf.x.jpg", ["1 0.5 0.5 0.2 0.2"]),                      # only drum -> skip image
        ("valid", "c_jpg.rf.x.jpg", ["2 0.5 0.5 0.3 0.3"]),                      # barrier, from 'valid' folder
    ])
    items = collect_source(tmp_path / "s", {"cone": "cone", "barrier": "barrier"}, CLASS_IDS, "src")
    by_name = {i["name"]: i["lines"] for i in items}
    assert by_name["src_a_jpg.rf.x.jpg"] == ["0 0.5 0.5 0.2 0.2"]
    assert by_name["src_c_jpg.rf.x.jpg"] == ["1 0.5 0.5 0.3 0.3"]
    assert "src_b_jpg.rf.x.jpg" not in by_name


def test_split_never_puts_copies_of_one_photo_in_two_splits():
    items = [{"name": f"p{p}_{k}", "group": f"s:p{p}", "lines": ["0 0 0 0 0"]}
             for p in range(40) for k in range(3)]          # 40 photos x 3 augmented copies
    parts = split_by_photo(items, {"train": 0.8, "valid": 0.1, "test": 0.1}, seed=0)
    where = {}
    for split, its in parts.items():
        for it in its:
            where.setdefault(it["group"], set()).add(split)
    assert all(len(s) == 1 for s in where.values())          # no leakage
    assert sum(len(v) for v in parts.values()) == len(items)  # nothing lost
    assert len(parts["valid"]) > 0 and len(parts["test"]) > 0


def test_split_is_reproducible():
    items = [{"name": str(i), "group": f"s:{i}", "lines": []} for i in range(30)]
    f = {"train": 0.8, "valid": 0.1, "test": 0.1}
    a = split_by_photo(items, f, seed=0)
    b = split_by_photo(items, f, seed=0)
    assert [i["name"] for i in a["valid"]] == [i["name"] for i in b["valid"]]
