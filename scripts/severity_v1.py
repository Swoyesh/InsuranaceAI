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
    p.add_argument("--coco-yolo", default="yolov8s-seg.pt")
    p.add_argument("--out-dir", default=None,
                   help="if omitted, JSON files are updated in place")
    p.add_argument("--combined-json", default=None,
                   help="if set, process one combined multi-photo JSON at this path "
                        "(each instance has source_image; car area cached per image)")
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


def apply_aggregate_severity_override(instances, denominator_area,
                                      area_threshold=0.15,
                                      panel_threshold=5,
                                      confidence_threshold=0.6):
    """Class-normalized per-instance percentiles miss catastrophic damage that's
    spread across many medium regions (no single detection crosses p95 for its class).

    Override fires only when ALL THREE signals align:
      - Aggregate damaged car fraction > area_threshold      (real spread, not noise)
      - Unique panel groups >= panel_threshold               (spread across the car, not one region)
      - Mean Stage 1 confidence >= confidence_threshold      (model is confident enough to trust)

    Confidence gate blocks close-up shots + noisy detections from spuriously
    firing high-impact severity promotions. When triggered: promote the largest
    detection per panel_group (top 2 overall) to severity 4 so the compound-damage
    multiplier can engage."""
    base_return = {
        "applied": False,
        "aggregate_frac": 0.0,
        "unique_panels": 0,
        "avg_stage1_conf": 0.0,
        "area_threshold": area_threshold,
        "panel_threshold": panel_threshold,
        "confidence_threshold": confidence_threshold,
    }
    if denominator_area <= 0 or not instances:
        return base_return

    total_damage = sum(inst.get("mask_area_px", 0) or 0 for inst in instances)
    aggregate_frac = min(total_damage / denominator_area, 1.0)

    groups = {}
    for i, inst in enumerate(instances):
        pg = inst.get("panel_group_id")
        key = pg if pg is not None else f"__solo_{i}__"
        area = inst.get("mask_area_px", 0) or 0
        if key not in groups or area > groups[key][1]:
            groups[key] = (i, area)
    unique_panels = len({k for k in groups.keys() if not str(k).startswith("__solo_")}) or len(groups)

    stage1_probs = [inst.get("stage1_prob", 0) or 0 for inst in instances]
    avg_conf = sum(stage1_probs) / len(stage1_probs) if stage1_probs else 0.0

    area_trigger = aggregate_frac > area_threshold
    panel_trigger = unique_panels >= panel_threshold
    conf_trigger = avg_conf >= confidence_threshold

    if not (area_trigger and panel_trigger and conf_trigger):
        return {
            **base_return,
            "aggregate_frac": round(aggregate_frac, 4),
            "unique_panels": unique_panels,
            "avg_stage1_conf": round(avg_conf, 4),
            "gates_passed": {
                "area": area_trigger,
                "panels": panel_trigger,
                "confidence": conf_trigger,
            },
        }

    top_two = sorted(groups.values(), key=lambda x: x[1], reverse=True)[:2]
    promoted = []
    for idx, _ in top_two:
        current = instances[idx].get("severity")
        if current != 4:
            instances[idx]["severity_original"] = current
            instances[idx]["severity"] = 4
            promoted.append(idx)

    return {
        "applied": True,
        "aggregate_frac": round(aggregate_frac, 4),
        "unique_panels": unique_panels,
        "avg_stage1_conf": round(avg_conf, 4),
        "area_threshold": area_threshold,
        "panel_threshold": panel_threshold,
        "confidence_threshold": confidence_threshold,
        "gates_passed": {"area": True, "panels": True, "confidence": True},
        "promoted_indices": promoted,
        "rule": "aggregate damage AND unique panels AND avg Stage 1 confidence must all pass thresholds -> promote top detection per panel_group (max 2) to severity 4",
    }


def find_image(image_dir, stem):
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = image_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def run_combined(combined_path, image_dir, coco_yolo, percentiles):
    """Multi-photo mode: each instance in the combined JSON already carries a
    `source_image` field. Compute car area once per unique source image (cache),
    then assign severity per instance against its own image's car area."""
    with open(combined_path) as f:
        data = json.load(f)

    car_area_cache = {}
    denom_cache = {}  # source_image -> ("car_area"|"image_area", pixels)
    for inst in data.get("instances", []):
        src = inst.get("source_image")
        if src is None:
            inst["damage_frac"] = None
            inst["severity"] = None
            continue
        if src not in car_area_cache:
            img_path = find_image(image_dir, Path(src).stem)
            if img_path is None:
                # Try exact name
                candidate = image_dir / src
                img_path = candidate if candidate.exists() else None
            if img_path is None:
                car_area_cache[src] = 0
                denom_cache[src] = ("image_area", 0)
                continue
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                car_area_cache[src] = 0
                denom_cache[src] = ("image_area", 0)
                continue
            H, W = img_bgr.shape[:2]
            car = car_mask_area(img_bgr, coco_yolo)
            if car > 0:
                car_area_cache[src] = car
                denom_cache[src] = ("car_area", car)
            else:
                car_area_cache[src] = 0
                denom_cache[src] = ("image_area", H * W)

    severity_hist = {1: 0, 2: 0, 3: 0, 4: 0, None: 0}
    per_image_denom = {}
    for inst in data.get("instances", []):
        src = inst.get("source_image")
        if src is None:
            continue
        denom_kind, denom_val = denom_cache.get(src, ("image_area", 0))
        if denom_val <= 0:
            inst["damage_frac"] = None
            inst["severity"] = None
            severity_hist[None] += 1
            continue
        frac = min(inst["mask_area_px"] / denom_val, 1.0)
        cls = inst["yolo_class"]
        percentile_set = percentiles["car_area"] if denom_kind == "car_area" else percentiles["image_area"]
        sev = bucket(frac, percentile_set.get(cls, {"n": 0, "p25": None}))
        inst["damage_frac"] = round(frac, 6)
        inst["severity"] = sev
        severity_hist[sev] += 1
        per_image_denom[src] = denom_kind

    all_instances = [i for i in data.get("instances", []) if i.get("source_image") is not None]
    total_denom = sum(v for _, v in denom_cache.values() if v and v > 0)
    override = apply_aggregate_severity_override(all_instances, total_denom)
    if override["applied"]:
        for idx in override["promoted_indices"]:
            prev = all_instances[idx].get("severity_original")
            if prev in severity_hist:
                severity_hist[prev] -= 1
            severity_hist[4] += 1

    data["severity_per_image_denominator"] = per_image_denom
    data["car_area_per_image_px"] = {k: v for k, v in car_area_cache.items()}
    data["aggregate_severity_override"] = override

    with open(combined_path, "w") as f:
        json.dump(data, f, indent=2)

    fallback_count = sum(1 for k in per_image_denom.values() if k == "image_area")
    print(f"combined severity: {len(data.get('instances', []))} instances across "
          f"{len(car_area_cache)} images "
          f"({fallback_count} images fell back to image_area)")
    for k in (1, 2, 3, 4, None):
        print(f"  {str(k):5s}  {severity_hist[k]}")


def main():
    args = parse_args()
    image_dir = Path(args.image_dir)

    with open(args.percentiles) as f:
        percentiles = json.load(f)

    print(f"loading COCO YOLO: {args.coco_yolo}")
    coco_yolo = YOLO(args.coco_yolo)

    if args.combined_json is not None:
        run_combined(Path(args.combined_json), image_dir, coco_yolo, percentiles)
        return

    json_dir = Path(args.json_dir)
    out_dir = Path(args.out_dir) if args.out_dir else json_dir
    out_dir.mkdir(parents=True, exist_ok=True)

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
        H, W = img_bgr.shape[:2]
        img_area = H * W
        use_car = car_area > 0
        denominator_area = car_area if use_car else img_area
        percentile_set = percentiles["car_area"] if use_car else percentiles["image_area"]

        for inst in data["instances"]:
            frac = min(inst["mask_area_px"] / denominator_area, 1.0)
            cls = inst["yolo_class"]
            sev = bucket(frac, percentile_set.get(cls, {"n": 0, "p25": None}))
            inst["damage_frac"] = round(frac, 6)
            inst["severity"] = sev
            severity_hist[sev] += 1

        override = apply_aggregate_severity_override(data["instances"], denominator_area)
        if override["applied"]:
            for idx in override["promoted_indices"]:
                prev = data["instances"][idx].get("severity_original")
                if prev in severity_hist:
                    severity_hist[prev] -= 1
                severity_hist[4] += 1

        data["car_area_px"] = car_area
        data["severity_denominator"] = "car_area" if use_car else "image_area"
        data["aggregate_severity_override"] = override

        out_path = out_dir / jp.name
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)

        tag = "" if use_car else " [IMAGE_AREA]"
        sevs = [i["severity"] for i in data["instances"]]
        print(f"  {jp.name}: car_area={car_area}px  severities={sevs}{tag}")

    print(f"\nseverity distribution:")
    for k in (1, 2, 3, 4, None):
        print(f"  {str(k):5s}  {severity_hist[k]}")


if __name__ == "__main__":
    main()
