import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.cardd_dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, letterbox
from src.models.damage_classifier import DamageClassifier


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
    p.add_argument("--out-dir", default="outputs/pipeline_demo")
    p.add_argument("--yolo-conf", type=float, default=0.25,
                   help="YOLO min confidence to keep an instance")
    p.add_argument("--stage1-threshold", type=float, default=0.5,
                   help="stage 1 sigmoid threshold for positive class list")
    return p.parse_args()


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


def process_image(image_path, yolo, stage1, device, args):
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
            })

    return {"image_bgr": img_bgr, "instances": instances}


def write_outputs(out_dir, image_path, result_bundle):
    stem = image_path.stem
    instances = result_bundle["instances"]

    overlay = draw_overlay(result_bundle["image_bgr"], instances)
    cv2.imwrite(str(out_dir / f"{stem}_overlay.jpg"), overlay)

    json_instances = [{k: v for k, v in inst.items() if k != "_mask"}
                      for inst in instances]
    agree = sum(1 for i in instances if i["yolo_class"] == i["stage1_class"])
    summary = {
        "image": image_path.name,
        "instance_count": len(json_instances),
        "stage1_top1_agreement": f"{agree}/{len(json_instances)}" if instances else "0/0",
        "instances": json_instances,
    }
    with open(out_dir / f"{stem}_instances.json", "w") as f:
        json.dump(summary, f, indent=2)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    input_path = Path(args.image)
    if input_path.is_dir():
        image_paths = sorted([p for p in input_path.iterdir()
                              if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    else:
        image_paths = [input_path]
    print(f"processing {len(image_paths)} image(s) → {out_dir}\n")

    for p in image_paths:
        print(f"→ {p.name}")
        bundle = process_image(p, yolo, stage1, device, args)
        if bundle is None:
            continue
        write_outputs(out_dir, p, bundle)
        n = len(bundle["instances"])
        agree = sum(1 for i in bundle["instances"]
                    if i["yolo_class"] == i["stage1_class"])
        print(f"  {n} instances, stage1↔yolo agreement {agree}/{n}")

    print(f"\ndone. outputs in {out_dir}")


if __name__ == "__main__":
    main()
