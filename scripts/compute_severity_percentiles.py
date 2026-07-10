"""Offline calibration for Stage 3 severity v1.

For each CarDD training image:
  - Run COCO-pretrained YOLOv8-seg to get a car-body mask (union of car/truck/bus detections).
  - Load ground-truth damage polygons from the COCO annotation file.
  - For each damage instance:
      * Always compute damage_area_px / image_area_px  (image_area denominator).
      * If car detected, also compute damage_area_px / car_area_px (car_area denominator).

Output: two per-class percentile tables (car_area + image_area) → configs/severity_percentiles.json.
Used at inference by scripts/severity_v1.py: pick car_area table when a car is detected in the
input image; otherwise pick image_area table. Removes the null-severity fallback path.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.cardd_dataset import CLASSES

COCO_CAR_CLASSES = {2, 5, 7}  # car, bus, truck


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/cardd/CarDD_release/CarDD_COCO")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--coco-yolo", default="yolov8s-seg.pt",
                   help="COCO-pretrained YOLOv8-seg checkpoint (auto-downloaded on first use)")
    p.add_argument("--out", default="configs/severity_percentiles.json")
    p.add_argument("--min-samples", type=int, default=30,
                   help="warn if any class has fewer than this many usable instances")
    return p.parse_args()


def polygon_area_px(segmentation, h, w):
    if not segmentation:
        return 0
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in segmentation:
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return int(mask.sum())


def car_mask_area(img_bgr, coco_yolo):
    H, W = img_bgr.shape[:2]
    result = coco_yolo(img_bgr, verbose=False, conf=0.25)[0]
    if result.masks is None or len(result.masks) == 0:
        return 0
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    keep = [i for i, c in enumerate(cls_ids) if c in COCO_CAR_CLASSES]
    if not keep:
        return 0
    masks = result.masks.data.cpu().numpy()
    union = np.zeros((H, W), dtype=np.uint8)
    for i in keep:
        m = cv2.resize(masks[i], (W, H), interpolation=cv2.INTER_NEAREST)
        union |= (m > 0.5).astype(np.uint8)
    return int(union.sum())


def build_percentiles(ratios_by_class, min_samples):
    out = {}
    for cls in CLASSES:
        vals = ratios_by_class.get(cls, [])
        n = len(vals)
        if 0 < n < min_samples:
            print(f"  WARN: {cls} has only {n} samples (< {min_samples})")
        arr = np.array(vals, dtype=np.float64)
        out[cls] = {
            "n": n,
            "p25": float(np.percentile(arr, 25)) if n else None,
            "p50": float(np.percentile(arr, 50)) if n else None,
            "p75": float(np.percentile(arr, 75)) if n else None,
            "min": float(arr.min()) if n else None,
            "max": float(arr.max()) if n else None,
        }
    return out


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"loading COCO YOLO: {args.coco_yolo}")
    coco_yolo = YOLO(args.coco_yolo)

    car_ratios_by_class = defaultdict(list)
    image_ratios_by_class = defaultdict(list)
    skipped_read = 0
    no_car_imgs = 0
    processed_imgs = 0

    for split in args.splits:
        ann_path = data_root / "annotations" / f"instances_{split}2017.json"
        img_dir = data_root / f"{split}2017"
        print(f"\n[{split}] loading {ann_path.name}")
        with open(ann_path) as f:
            coco = json.load(f)

        cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
        img_id_to_meta = {im["id"]: im for im in coco["images"]}
        anns_by_img = defaultdict(list)
        for a in coco["annotations"]:
            anns_by_img[a["image_id"]].append(a)

        for img_id, meta in tqdm(img_id_to_meta.items(), desc=f"{split}"):
            img_path = img_dir / meta["file_name"]
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                skipped_read += 1
                continue
            H, W = img_bgr.shape[:2]
            img_area = H * W

            car_area = car_mask_area(img_bgr, coco_yolo)
            has_car = car_area > 0
            if not has_car:
                no_car_imgs += 1

            for a in anns_by_img.get(img_id, []):
                class_name = cat_id_to_name[a["category_id"]]
                dmg_area = polygon_area_px(a.get("segmentation") or [], H, W)
                if dmg_area == 0:
                    continue
                image_ratios_by_class[class_name].append(min(dmg_area / img_area, 1.0))
                if has_car:
                    car_ratios_by_class[class_name].append(min(dmg_area / car_area, 1.0))

            processed_imgs += 1

    print(f"\nprocessed {processed_imgs} images "
          f"({skipped_read} unreadable, {no_car_imgs} with no car detected)")

    out = {
        "car_area": build_percentiles(car_ratios_by_class, args.min_samples),
        "image_area": build_percentiles(image_ratios_by_class, args.min_samples),
    }

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nwrote {out_path}")
    for denom in ("car_area", "image_area"):
        print(f"\n[{denom}]")
        for cls in CLASSES:
            p = out[denom][cls]
            if p["n"]:
                print(f"  {cls:14s} n={p['n']:4d}  "
                      f"p25={p['p25']:.4f}  p50={p['p50']:.4f}  p75={p['p75']:.4f}")


if __name__ == "__main__":
    main()
