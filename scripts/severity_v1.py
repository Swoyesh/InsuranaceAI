"""Stage 3 severity v1 — post-processing pass on pipeline_end_to_end.py output.

For each pipeline JSON in the given directory:
  - Find the corresponding image.
  - Run COCO-pretrained YOLOv8n-seg to get car-body area.
  - For each instance, compute mask_area_px / car_area_px, bucket into severity 1-4
    using per-class quartiles from configs/severity_percentiles.json.
  - Add `damage_car_frac` and `severity` fields, write JSON back in place (or to --out-dir).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

COCO_CAR_CLASSES = {2, 5, 7}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--json-dir", default="outputs/pipeline_demo",
                   help="directory of *_instances.json from pipeline_end_to_end.py")
    p.add_argument("--image-dir", default="outputs/pipeline_demo/inputs",
                   help="directory containing the original input images")
    p.add_argument("--percentiles", default="configs/severity_percentiles.json")
    p.add_argument("--coco-yolo", default="yolov8n-seg.pt")
    p.add_argument("--out-dir", default=None,
                   help="if omitted, JSON files are updated in place")
    return p.parse_args()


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


def bucket(frac, p):
    if p["n"] == 0 or p["p25"] is None:
        return None
    if frac < p["p25"]: return 1
    if frac < p["p50"]: return 2
    if frac < p["p75"]: return 3
    return 4


def find_image(image_dir, stem):
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = image_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main():
    args = parse_args()
    json_dir = Path(args.json_dir)
    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir) if args.out_dir else json_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.percentiles) as f:
        percentiles = json.load(f)

    print(f"loading COCO YOLO: {args.coco_yolo}")
    coco_yolo = YOLO(args.coco_yolo)

    json_files = sorted(json_dir.glob("*_instances.json"))
    print(f"found {len(json_files)} pipeline JSON files\n")

    severity_hist = {1: 0, 2: 0, 3: 0, 4: 0, None: 0}

    for jp in json_files:
        with open(jp) as f:
            data = json.load(f)

        stem = jp.stem.replace("_instances", "")
        img_path = find_image(image_dir, stem)
        if img_path is None:
            print(f"  skip {jp.name}: image not found for stem '{stem}'")
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  skip {jp.name}: could not read {img_path}")
            continue

        car_area = car_mask_area(img_bgr, coco_yolo)
        fallback_used = car_area == 0

        for inst in data["instances"]:
            if fallback_used:
                inst["damage_car_frac"] = None
                inst["severity"] = None
                severity_hist[None] += 1
            else:
                frac = min(inst["mask_area_px"] / car_area, 1.0)
                cls = inst["yolo_class"]
                sev = bucket(frac, percentiles.get(cls, {"n": 0, "p25": None}))
                inst["damage_car_frac"] = round(frac, 6)
                inst["severity"] = sev
                severity_hist[sev] += 1

        data["car_area_px"] = car_area
        data["severity_denominator"] = "none (car not detected)" if fallback_used else "car_area"

        out_path = out_dir / jp.name
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)

        tag = " [FALLBACK]" if fallback_used else ""
        sevs = [i["severity"] for i in data["instances"]]
        print(f"  {jp.name}: car_area={car_area}px  severities={sevs}{tag}")

    print(f"\nseverity distribution:")
    for k in (1, 2, 3, 4, None):
        print(f"  {str(k):5s}  {severity_hist[k]}")


if __name__ == "__main__":
    main()
