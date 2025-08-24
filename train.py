# train.py
#!/usr/bin/env python3
"""
Ultralytics YOLO training script for a custom dataset laid out as:

./data/<datasetname>/
  train/
    _annotations.json
    *.jpg|*.png
  valid/
    _annotations.json
    *.jpg|*.png
  test/             (optional)
    _annotations.json
    *.jpg|*.png

What this does
- Reads configs/data_coco.yaml describing the dataset root and conventions
- Converts each split's COCO JSON → YOLO labels, with detailed logging
- Builds a YOLO-friendly data.yaml pointing to images/{train,val,test}
- Trains using hyperparameters from configs/train.yaml (e.g., AdamW + lr0=1e-4)
- Re-evaluates BEST checkpoint on val (+ test if present) and writes metrics.json
- Saves visual predictions from BEST on val/test in dedicated folders

Outputs (under outputs/<run-name>/):
  datasets/<name>_yolo/         → assembled dataset (images copied + YOLO labels + data.yaml)
  training/run/                 → Ultralytics run dir with plots & epoch metrics
  eval/val/metrics.json         → final metrics from best.pt on val
  eval/test/metrics.json        → final metrics from best.pt on test (if present)
  predictions/val/              → saved predictions from best.pt on val images
  predictions/test/             → saved predictions from best.pt on test images
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import torch
import yaml
from ultralytics import YOLO


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class CocoSplit:
    images_dir: Path
    annotations_json: Path


@dataclass
class CocoConfig:
    name: str
    train: CocoSplit
    val: CocoSplit
    test: Optional[CocoSplit]
    names: Optional[List[str]]


# -----------------------------
# Config loader (supports the new layout)
# -----------------------------
def load_coco_yaml(cfg_path: Path) -> CocoConfig:
    """
    Supports two styles:

    A) New "root" convention (recommended for your layout):
       dataset_name: my_dataset
       root: ./data/my_dataset
       splits:
         train: train
         val: valid
         test: test        # optional
       ann_filename: _annotations.json
       names: [optional list]

    B) Legacy explicit paths (images/annotations maps per split) – still works.
    """
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Style A (root-based)
    if "root" in cfg:
        root = Path(cfg["root"]).expanduser().resolve()
        splits = cfg.get("splits", {"train": "train", "val": "valid", "test": "test"})
        ann_name = cfg.get("ann_filename", "_annotations.json")

        def split_from(key: str) -> Optional[CocoSplit]:
            if key not in splits or splits[key] is None:
                return None
            d = root / splits[key]
            j = d / ann_name
            if not d.exists() or not j.exists():
                if key == "test":
                    return None
                raise FileNotFoundError(f"Missing split '{key}' at {d} or annotations {j}")
            return CocoSplit(d, j)

        train = split_from("train")
        val = split_from("val")
        if train is None or val is None:
            raise FileNotFoundError("Train/val splits are required with the root-based config.")
        test = split_from("test")

        return CocoConfig(
            name=str(cfg.get("dataset_name", Path(cfg_path).stem)),
            train=train,
            val=val,
            test=test,
            names=cfg.get("names"),
        )

    # Style B (explicit paths)
    def split_from(k: str) -> CocoSplit:
        images = Path(cfg["images"][k]).expanduser().resolve()
        ann = Path(cfg["annotations"][k]).expanduser().resolve()
        return CocoSplit(images, ann)

    test_split = None
    if cfg.get("annotations", {}).get("test") and cfg.get("images", {}).get("test"):
        test_split = split_from("test")

    return CocoConfig(
        name=str(cfg.get("dataset_name", Path(cfg_path).stem)),
        train=split_from("train"),
        val=split_from("val"),
        test=test_split,
        names=cfg.get("names"),
    )


# -----------------------------
# Small helpers
# -----------------------------
def json_load(p: Path):
    with open(p, "r") as f:
        return json.load(f)


# -----------------------------
# COCO → YOLO conversion (bbox only)
# -----------------------------
def build_cat_mapping(coco: dict, override_names: Optional[List[str]]) -> Tuple[Dict[int, int], List[str]]:
    if "categories" not in coco or not coco["categories"]:
        raise ValueError("COCO JSON is missing a non-empty 'categories' list.")
    
    if override_names:
        names = list(override_names)
        name_to_idx = {n: i for i, n in enumerate(names)}
        mapping = {}
        for c in coco.get("categories", []):
            nm = c["name"]
            if nm in name_to_idx:
                mapping[c["id"]] = name_to_idx[nm]
        return mapping, names
    else:
        cats = sorted(coco["categories"], key=lambda c: int(c["id"]))
        names = [c["name"] for c in cats]
        mapping = {c["id"]: i for i, c in enumerate(cats)}
        return mapping, names


def coco_to_yolo_split(ann_json: Path, labels_out: Path, mapping: Dict[int, int]) -> int:
    labels_out.mkdir(parents=True, exist_ok=True)
    coco = json_load(ann_json)
    
    if "images" not in coco or "annotations" not in coco:
        raise ValueError(f"Annotations file {ann_json} is missing 'images' or 'annotations' key.")

    imgs = {im["id"]: im for im in coco["images"]}
    anns_by_img: Dict[int, List[dict]] = {}
    for a in coco["annotations"]:
        if a.get("iscrowd", 0) == 1 or "bbox" not in a:
            continue
        anns_by_img.setdefault(a["image_id"], []).append(a)
    
    annotations_converted = 0
    for img_id, im in imgs.items():
        w, h = float(im["width"]), float(im["height"])
        stem = Path(im["file_name"]).stem
        out_txt = labels_out / f"{stem}.txt"
        lines = []
        for a in anns_by_img.get(img_id, []):
            cat_id = a["category_id"]
            if cat_id not in mapping:
                continue
            x, y, bw, bh = map(float, a["bbox"])
            cx = (x + bw / 2.0) / w
            cy = (y + bh / 2.0) / h
            nw = bw / w
            nh = bh / h
            cx, cy = max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy))
            nw, nh = max(0.0, min(1.0, nw)), max(0.0, min(1.0, nh))
            cls = mapping[cat_id]
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            annotations_converted += 1
        with open(out_txt, "w") as f:
            f.write("\n".join(lines))
    return annotations_converted


# -----------------------------
# Build YOLO dataset folder
# -----------------------------
def prepare_yolo_dataset(out_root: Path, cfg: CocoConfig) -> Tuple[Path, List[str]]:
    ds_root = out_root / "datasets" / f"{cfg.name}_yolo"
    img_root = ds_root / "images"
    lbl_root = ds_root / "labels"
    
    if ds_root.exists():
        print(f"Dataset already exists at {ds_root}, skipping creation.")
    else:
        print(f"Creating new dataset at {ds_root}")
        (lbl_root / "train").mkdir(parents=True, exist_ok=True)
        (lbl_root / "val").mkdir(parents=True, exist_ok=True)
        has_test = cfg.test is not None
        if has_test:
            (lbl_root / "test").mkdir(parents=True, exist_ok=True)

        coco_train = json_load(cfg.train.annotations_json)
        mapping, names = build_cat_mapping(coco_train, cfg.names)
        print(f"Found {len(names)} classes: {names}")

        # --- MAJOR FIX: Always COPY images, never symlink ---
        # Symlinking causes the trainer to resolve the original path and look for labels there.
        # Copying ensures the new dataset directory is self-contained.
        print("Copying train images...")
        shutil.copytree(cfg.train.images_dir, img_root / "train")
        print("Copying val images...")
        shutil.copytree(cfg.val.images_dir, img_root / "val")
        if has_test and cfg.test is not None:
            print("Copying test images...")
            shutil.copytree(cfg.test.images_dir, img_root / "test")

        print("\nConverting annotations to YOLO format...")
        coco_to_yolo_split(cfg.train.annotations_json, lbl_root / "train", mapping)
        coco_to_yolo_split(cfg.val.annotations_json, lbl_root / "val", mapping)
        if has_test and cfg.test is not None:
            coco_to_yolo_split(cfg.test.annotations_json, lbl_root / "test", mapping)
    
    # Load names from existing dataset if skipping creation
    coco_train = json_load(cfg.train.annotations_json)
    _, names = build_cat_mapping(coco_train, cfg.names)

    # Write YOLO data.yaml with absolute paths
    data_yaml = ds_root / "data.yaml"
    y = {
        "train": str((img_root / "train").resolve()),
        "val": str((img_root / "val").resolve()),
        **({"test": str((img_root / "test").resolve())} if cfg.test else {}),
        "names": {i: n for i, n in enumerate(names)},
    }
    with open(data_yaml, "w") as f:
        yaml.safe_dump(y, f, sort_keys=False)
        
    print(f"\nGenerated YOLO config at: {data_yaml}")
    return data_yaml, names


# -----------------------------
# Metrics / predictions helpers
# -----------------------------
def dump_metrics_json(metrics, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics.results_dict, f, indent=2)


def sample_images(images_dir: Path, k: int = 24, seed: int = 42) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    imgs = [str(p) for p in images_dir.iterdir() if p.suffix.lower() in exts] if images_dir.exists() else []
    if not imgs: return []
    random.Random(seed).shuffle(imgs)
    return imgs[:k]


def run_predictions(model: YOLO, sources: List[str], outdir: Path, imgsz: int, conf: float = 0.25):
    if not sources: return
    outdir.parent.mkdir(parents=True, exist_ok=True)
    model.predict(
        source=sources, save=True, save_txt=False, conf=conf, imgsz=imgsz,
        project=str(outdir.parent), name=outdir.name, verbose=False,
    )


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Train YOLOv11 on a COCO-formatted dataset")
    ap.add_argument("--data", type=Path, default=Path("configs/data_coco.yaml"), help="Dataset config")
    ap.add_argument("--model", type=str, default="yolo11n.pt", help="Ultralytics model")
    ap.add_argument("--cfg", type=Path, default=Path("configs/train.yaml"), help="Training hyperparameters")
    ap.add_argument("--outdir", type=Path, default=Path("outputs"))
    ap.add_argument("--run-name", type=str, default="exp")
    ap.add_argument("--prepare-only", action="store_true", help="Only build YOLO dataset and exit")
    args = ap.parse_args()

    out_root = args.outdir / args.run_name
    
    # Clean up previous run's dataset to ensure a fresh copy
    coco_cfg = load_coco_yaml(args.data)
    ds_root_to_delete = out_root / "datasets" / f"{coco_cfg.name}_yolo"
    if ds_root_to_delete.exists():
        print(f"Deleting existing prepared dataset at {ds_root_to_delete} to ensure a fresh copy...")
        shutil.rmtree(ds_root_to_delete)

    # Prepare dataset (COCO → YOLO format with images copied)
    data_yaml, _ = prepare_yolo_dataset(out_root, coco_cfg)

    if args.prepare_only:
        print(f"Dataset preparation complete. YOLO dataset is at: {data_yaml.parent}")
        sys.exit(0)

    with open(args.cfg, "r") as f:
        train_cfg = yaml.safe_load(f) or {}

    imgsz = int(train_cfg.get("imgsz", 640))
    batch = int(train_cfg.get("batch", 16))

    # Train
    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml),
        project=str(out_root / "training"),
        name="run",
        plots=True,
        **train_cfg,
    )

    # Load best model for evaluation
    train_save_dir = Path(results.save_dir)
    best_pt = train_save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = train_save_dir / "weights" / "last.pt"
    if not best_pt.exists():
        print("Could not find any model weights to evaluate. Exiting.")
        sys.exit(1)
    best_model = YOLO(str(best_pt))

    # Evaluate on val and test splits
    eval_root = out_root / "eval"
    with open(data_yaml, "r") as f: ycfg = yaml.safe_load(f)
    
    val_metrics = best_model.val(data=str(data_yaml), split="val", project=str(eval_root), name="val", plots=True)
    dump_metrics_json(val_metrics, eval_root / "val" / "metrics.json")
    
    if "test" in ycfg and Path(ycfg["test"]).exists():
        test_metrics = best_model.val(data=str(data_yaml), split="test", project=str(eval_root), name="test", plots=True)
        dump_metrics_json(test_metrics, eval_root / "test" / "metrics.json")

    # --- SECONDARY FIX: Use paths from YAML to find prediction images ---
    # The old code relied on a 'path' key which no longer exists.
    # We now get the image directories directly from the loaded YAML config.
    preds_root = out_root / "predictions"
    val_imgs_dir = Path(ycfg["val"])
    test_imgs_dir = Path(ycfg["test"]) if "test" in ycfg else None

    val_imgs = sample_images(val_imgs_dir, k=train_cfg.get("viz_samples", 24))
    run_predictions(best_model, val_imgs, preds_root / "val", imgsz=imgsz, conf=train_cfg.get("pred_conf", 0.25))
    if test_imgs_dir and test_imgs_dir.exists():
        test_imgs = sample_images(test_imgs_dir, k=train_cfg.get("viz_samples", 24))
        run_predictions(best_model, test_imgs, preds_root / "test", imgsz=imgsz, conf=train_cfg.get("pred_conf", 0.25))

    print("\nDone. Artifacts saved to:")
    print(f" - Training:      {train_save_dir}")
    print(f" - Eval:          {eval_root}")
    print(f" - Predictions:   {preds_root}")


if __name__ == "__main__":
    main()