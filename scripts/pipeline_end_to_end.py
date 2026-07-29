import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchreid
import torchvision.transforms as T
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.cardd_dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, letterbox
from src.fraud.aggregate import check_all as check_fraud
from src.fraud.vehicle_consistency import (
    check_vehicle_consistency,
    load_veri_model,
    DEFAULT_THRESHOLD as VEHICLE_CHECK_DEFAULT_THRESHOLD,
)
from src.models.damage_classifier import DamageClassifier

STAGE4_IMAGENET_MEAN = [0.485, 0.456, 0.406]
STAGE4_IMAGENET_STD = [0.229, 0.224, 0.225]
STAGE4_SIZE = 256


CLASS_COLORS = {
    'scratch':       (64, 128, 255),
    'dent':          (64, 64, 255),
    'crack':         (255, 64, 64),
    'lamp broken':   (64, 255, 64),
    'glass shatter': (64, 255, 255),
    'tire flat':     (255, 64, 255),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True,
                   help="input jpg/png OR directory of images")
    p.add_argument("--yolo-ckpt", default="checkpoints/yolov8n_seg_e50_best.pt")
    p.add_argument("--classifier-ckpt", default="checkpoints/best_full_e30.pt")
    p.add_argument("--stage4-ckpt",
                   default="checkpoints/same_part_detection/model_cardd_final.pth",
                   help="stage 4 embedding checkpoint (torchreid ResNet50)")
    p.add_argument("--stage4-sim-threshold", type=float, default=0.85,
                   help="cosine similarity ≥ threshold collapses instances to one panel")
    p.add_argument("--skip-stage4", action="store_true",
                   help="disable stage 4 panel collapse")
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda"],
                   help="force device (default: auto = cuda if available)")
    p.add_argument("--skip-fraud", action="store_true",
                   help="disable stage 6 fraud checks")
    p.add_argument("--skip-vehicle-check", action="store_true",
                   help="disable multi-photo vehicle-consistency hard gate")
    p.add_argument("--vehicle-check-threshold", type=float,
                   default=VEHICLE_CHECK_DEFAULT_THRESHOLD,
                   help="min pairwise cosine sim between photos of the same claim")
    p.add_argument("--coco-yolo", default="yolov8s-seg.pt",
                   help="COCO YOLO used for whole-car detection in vehicle check")
    p.add_argument("--out-dir", default="outputs/pipeline_demo")
    p.add_argument("--yolo-conf", type=float, default=0.25,
                   help="YOLO min confidence to keep an instance")
    p.add_argument("--stage1-threshold", type=float, default=0.5,
                   help="stage 1 sigmoid threshold for positive class list")
    p.add_argument("--combined-output", default=None,
                   help="if set, run multi-photo mode: cluster ALL detections across "
                        "images globally (same damage from different angles → one panel), "
                        "and write ONE combined JSON at this path")
    return p.parse_args()


def load_stage4(ckpt_path, device):
    """Load fine-tuned Stage 4 embedding model (torchreid ResNet50)."""
    model = torchreid.models.build_model(
        name="resnet50", num_classes=1000, loss="triplet", pretrained=False
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("classifier.")}
    model.load_state_dict(state_dict, strict=False)
    return model.to(device).eval()


STAGE4_TRANSFORM = T.Compose([
    T.Resize((STAGE4_SIZE + 32, STAGE4_SIZE + 32)),
    T.CenterCrop(STAGE4_SIZE),
    T.ToTensor(),
    T.Normalize(STAGE4_IMAGENET_MEAN, STAGE4_IMAGENET_STD),
])


def embed_crop(crop_bgr, stage4, device):
    """Return L2-normalized 2048-d embedding for one crop."""
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(crop_rgb)
    tensor = STAGE4_TRANSFORM(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = stage4(tensor)
    feat = out[0] if isinstance(out, tuple) else out
    feat = F.normalize(feat, dim=1)
    return feat.squeeze(0).cpu().numpy()


def cluster_panels(instances, threshold):
    """Assign panel_group_id via greedy cosine-similarity clustering.

    Returns list of (panel_group_id, list_of_instance_indices) and a merge log.
    Higher-confidence instance wins as the canonical member of each group.
    """
    n = len(instances)
    if n == 0:
        return {}, []

    embs = np.stack([inst["_embedding"] for inst in instances])  # (n, 2048)
    sim = embs @ embs.T  # cosine sim since already L2-normalized

    # Order instances by yolo_conf desc → higher-conf ones become group representatives
    order = sorted(range(n), key=lambda i: -instances[i]["yolo_conf"])
    group_id = [-1] * n
    next_gid = 0
    merges = []

    for i in order:
        if group_id[i] != -1:
            continue
        group_id[i] = next_gid
        for j in order:
            if j == i or group_id[j] != -1:
                continue
            if sim[i, j] >= threshold:
                group_id[j] = next_gid
                merges.append({
                    "kept_index": i,
                    "merged_index": j,
                    "cosine_sim": round(float(sim[i, j]), 4),
                    "kept_class": instances[i]["yolo_class"],
                    "merged_class": instances[j]["yolo_class"],
                })
        next_gid += 1

    return group_id, merges


def preprocess_for_stage1(crop_bgr, size=640):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(crop_rgb)
    img = letterbox(img, size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).unsqueeze(0)


def draw_overlay(image_bgr, instances, alpha=0.45):
    canvas = image_bgr.copy()
    fill = image_bgr.copy()
    for inst in instances:
        color = CLASS_COLORS.get(inst["yolo_class"], (255, 255, 255))
        fill[inst["_mask"] > 0] = color
        x1, y1, x2, y2 = [int(v) for v in inst["bbox"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f'{inst["yolo_class"]} {inst["yolo_conf"]:.2f}'
        if inst["stage1_class"] != inst["yolo_class"]:
            label += f'  s1:{inst["stage1_class"]} {inst["stage1_prob"]:.2f}'
        cv2.putText(canvas, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return cv2.addWeighted(fill, alpha, canvas, 1 - alpha, 0)


def process_image(image_path, yolo, stage1, stage4, device, args, do_cluster=True):
    result = yolo(str(image_path), conf=args.yolo_conf, verbose=False)[0]
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        print(f"  skip: could not read {image_path}")
        return None
    H, W = img_bgr.shape[:2]
    yolo_names = yolo.model.names

    instances = []
    if result.masks is not None and len(result.masks) > 0:
        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        for i in range(len(masks)):
            mask_full = cv2.resize(masks[i], (W, H), interpolation=cv2.INTER_NEAREST)
            mask_bool = (mask_full > 0.5).astype(np.uint8)

            x1, y1, x2, y2 = boxes[i]
            x1i = max(int(x1), 0)
            y1i = max(int(y1), 0)
            x2i = min(int(x2), W - 1)
            y2i = min(int(y2), H - 1)
            if x2i <= x1i or y2i <= y1i:
                continue

            crop = img_bgr[y1i:y2i, x1i:x2i].copy()
            x = preprocess_for_stage1(crop).to(device)
            with torch.no_grad():
                probs = torch.sigmoid(stage1(x))[0].cpu().numpy()
            top_idx = int(probs.argmax())

            embedding = embed_crop(crop, stage4, device) if stage4 is not None else None

            instances.append({
                "yolo_class": yolo_names[cls_ids[i]],
                "yolo_conf": round(float(confs[i]), 4),
                "stage1_class": CLASSES[top_idx],
                "stage1_prob": round(float(probs[top_idx]), 4),
                "stage1_positive": [CLASSES[j] for j, p in enumerate(probs)
                                    if p >= args.stage1_threshold],
                "stage1_all_probs": {c: round(float(probs[j]), 4)
                                     for j, c in enumerate(CLASSES)},
                "mask_area_px": int(mask_bool.sum()),
                "bbox": [round(float(v), 1) for v in [x1, y1, x2, y2]],
                "_mask": mask_bool,
                "_embedding": embedding,
            })

    group_ids, merges = ([], [])
    if do_cluster and stage4 is not None and instances:
        group_ids, merges = cluster_panels(instances, args.stage4_sim_threshold)
        for idx, gid in enumerate(group_ids):
            instances[idx]["panel_group_id"] = int(gid)

    return {"image_bgr": img_bgr, "instances": instances, "panel_merges": merges}


def write_outputs(out_dir, image_path, result_bundle):
    stem = image_path.stem
    instances = result_bundle["instances"]

    overlay = draw_overlay(result_bundle["image_bgr"], instances)
    cv2.imwrite(str(out_dir / f"{stem}_overlay.jpg"), overlay)

    json_instances = [{k: v for k, v in inst.items() if k not in ("_mask", "_embedding")}
                      for inst in instances]
    agree = sum(1 for i in instances if i["yolo_class"] == i["stage1_class"])
    merges = result_bundle.get("panel_merges", [])
    n_unique_panels = len({inst.get("panel_group_id") for inst in instances}) if instances else 0
    summary = {
        "image": image_path.name,
        "instance_count": len(json_instances),
        "unique_panel_count": n_unique_panels,
        "stage1_top1_agreement": f"{agree}/{len(json_instances)}" if instances else "0/0",
        "panel_merges": merges,
        "instances": json_instances,
    }
    if "fraud" in result_bundle:
        summary["fraud"] = result_bundle["fraud"]
    with open(out_dir / f"{stem}_instances.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {device}")
    print(f"yolo:   {args.yolo_ckpt}")
    print(f"stage1: {args.classifier_ckpt}")

    yolo = YOLO(args.yolo_ckpt)
    stage1 = DamageClassifier(num_classes=len(CLASSES), pretrained=False).to(device)
    state = torch.load(args.classifier_ckpt, map_location=device)
    stage1.load_state_dict(state["model"])
    stage1.eval()
    print(f"stage1 ckpt loaded (epoch={state.get('epoch','?')} "
          f"trainF1={state.get('macro_f1','?')})")

    stage4 = None
    if not args.skip_stage4:
        print(f"stage4: {args.stage4_ckpt}")
        stage4 = load_stage4(args.stage4_ckpt, device)
        print(f"stage4 loaded (sim threshold = {args.stage4_sim_threshold})")

    input_path = Path(args.image)
    if input_path.is_dir():
        image_paths = sorted([p for p in input_path.iterdir()
                              if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    else:
        image_paths = [input_path]
    print(f"processing {len(image_paths)} image(s) → {out_dir}\n")

    combined_mode = args.combined_output is not None

    if combined_mode:
        # Multi-photo mode: process each image WITHOUT per-image Stage 4 clustering,
        # then run cluster_panels once on the union of all detections so identical
        # damage photographed from different angles collapses to one panel.
        all_instances = []
        per_image_bundles = []
        per_image_fraud = []

        for p in image_paths:
            print(f"→ {p.name}")
            bundle = process_image(p, yolo, stage1, stage4, device, args, do_cluster=False)
            if bundle is None:
                continue
            if not args.skip_fraud:
                fraud = check_fraud(p)
                bundle["fraud"] = fraud
                per_image_fraud.append({"image": p.name, **fraud})
            # Tag each instance with its source image so downstream stages
            # (severity uses per-image car area, cost aggregates globally) can
            # look up the origin.
            for local_idx, inst in enumerate(bundle["instances"]):
                inst["source_image"] = p.name
                inst["source_local_index"] = local_idx
                all_instances.append(inst)
            per_image_bundles.append((p, bundle))

        # Global clustering
        merges = []
        if stage4 is not None and all_instances:
            group_ids, merges = cluster_panels(all_instances, args.stage4_sim_threshold)
            for idx, gid in enumerate(group_ids):
                all_instances[idx]["panel_group_id"] = int(gid)
                # Propagate the group id back into the per-image bundle so overlays
                # can colour by panel group if desired later.
                src = all_instances[idx]["source_image"]
                local = all_instances[idx]["source_local_index"]
                for pth, bundle in per_image_bundles:
                    if pth.name == src:
                        bundle["instances"][local]["panel_group_id"] = int(gid)
                        break

        # Write per-image overlays (so the UI can still show each photo)
        for pth, bundle in per_image_bundles:
            overlay = draw_overlay(bundle["image_bgr"], bundle["instances"])
            cv2.imwrite(str(out_dir / f"{pth.stem}_overlay.jpg"), overlay)

        # Aggregate fraud across images (max score wins — if any photo is suspicious,
        # the claim is flagged).
        combined_fraud = None
        if per_image_fraud:
            worst = max(per_image_fraud, key=lambda f: f.get("fraud_score", 0))
            combined_fraud = {
                **{k: v for k, v in worst.items() if k != "image"},
                "worst_image": worst["image"],
                "per_image": per_image_fraud,
            }

        # Vehicle-consistency HARD GATE — if any pair of photos in this claim
        # look like different vehicles, force fraud_score to 1.0 regardless of
        # the weighted-signal score. This is a definitive claim-breaker.
        vehicle_check = None
        if not args.skip_vehicle_check and len(image_paths) >= 2:
            try:
                coco_yolo = YOLO(args.coco_yolo)
                veri_model = load_veri_model(device=device)
                vehicle_check = check_vehicle_consistency(
                    image_paths, coco_yolo, veri_model,
                    device=device, threshold=args.vehicle_check_threshold,
                )
                if vehicle_check["triggered"]:
                    if combined_fraud is None:
                        combined_fraud = {"per_image": [], "weights": {}}
                    combined_fraud["fraud_score"] = 1.0
                    combined_fraud["flagged"] = True
                    combined_fraud["flag_threshold"] = 0.5
                    combined_fraud["hard_gate"] = "vehicle_consistency"
            except Exception as e:
                vehicle_check = {"triggered": False, "error": str(e)}

        # Strip runtime-only fields before dumping
        json_instances = [
            {k: v for k, v in inst.items() if k not in ("_mask", "_embedding")}
            for inst in all_instances
        ]
        agree = sum(1 for i in all_instances if i["yolo_class"] == i["stage1_class"])
        n_unique_panels = len({inst.get("panel_group_id") for inst in all_instances}) if all_instances else 0

        combined = {
            "combined": True,
            "images": [pth.name for pth, _ in per_image_bundles],
            "image_count": len(per_image_bundles),
            "instance_count": len(json_instances),
            "unique_panel_count": n_unique_panels,
            "stage1_top1_agreement": f"{agree}/{len(json_instances)}" if json_instances else "0/0",
            "panel_merges": merges,
            "instances": json_instances,
        }
        if combined_fraud is not None:
            combined["fraud"] = combined_fraud
        if vehicle_check is not None:
            combined["vehicle_consistency"] = vehicle_check

        combined_path = Path(args.combined_output)
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        with open(combined_path, "w") as f:
            json.dump(combined, f, indent=2)

        s4 = f", {n_unique_panels} unique panels ({len(merges)} cross-image merges)" if stage4 is not None else ""
        fraud_note = ""
        if combined_fraud is not None:
            flag = " [FLAGGED]" if combined_fraud.get("flagged") else ""
            fraud_note = f", worst fraud_score={combined_fraud.get('fraud_score')}{flag} (from {combined_fraud.get('worst_image')})"
        print(f"\ncombined: {len(json_instances)} total instances across {len(per_image_bundles)} images{s4}{fraud_note}")
        print(f"combined JSON → {combined_path}")
        print(f"per-image overlays → {out_dir}")
    else:
        for p in image_paths:
            print(f"→ {p.name}")
            bundle = process_image(p, yolo, stage1, stage4, device, args)
            if bundle is None:
                continue
            if not args.skip_fraud:
                fraud = check_fraud(p)
                bundle["fraud"] = fraud
            write_outputs(out_dir, p, bundle)
            n = len(bundle["instances"])
            agree = sum(1 for i in bundle["instances"]
                        if i["yolo_class"] == i["stage1_class"])
            n_panels = len({i.get("panel_group_id") for i in bundle["instances"]}) if bundle["instances"] else 0
            n_merges = len(bundle.get("panel_merges", []))
            s4 = f", {n_panels} unique panels ({n_merges} merges)" if stage4 is not None else ""
            fraud_note = ""
            if "fraud" in bundle:
                flag = " [FLAGGED]" if bundle["fraud"]["flagged"] else ""
                fraud_note = f", fraud_score={bundle['fraud']['fraud_score']}{flag}"
            print(f"  {n} instances, stage1↔yolo agreement {agree}/{n}{s4}{fraud_note}")

        print(f"\ndone. outputs in {out_dir}")


if __name__ == "__main__":
    main()
