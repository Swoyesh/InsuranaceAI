"""Stage 4 — AUROC-on-pairs eval on CarDD val split.

Loads the fine-tuned Stage 4 model, samples same-panel and different-panel pairs
from CarDD's held-out validation split, computes cosine similarity per pair, and
reports AUROC overall + hard-negative-only.

Positive pair    = same damage mask, two random augmentations.
Easy negative    = two masks from two different images.
Hard negative    = two different masks from the SAME image (same lighting/car).

Usage:
    python scripts/eval_stage4_pairs.py
    python scripts/eval_stage4_pairs.py --device cuda
    python scripts/eval_stage4_pairs.py --n-pos 200 --n-easy-neg 200 --n-hard-neg 200
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchreid
import torchvision.transforms as T
from PIL import Image
from pycocotools.coco import COCO
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = REPO_ROOT / "checkpoints/same_part_detection/model_cardd_final.pth"
CARDD_ROOT = REPO_ROOT / "data/cardd/CarDD_release/CarDD_COCO"
VAL_IMAGES = CARDD_ROOT / "val2017"
VAL_ANNOTATIONS = CARDD_ROOT / "annotations/instances_val2017.json"
REPORT_DIR = REPO_ROOT / "reports"

IMAGE_SIZE = 256
PADDING = 0.10  # 10% bbox padding
RANDOM_SEED = 42

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-pos", type=int, default=500)
    p.add_argument("--n-easy-neg", type=int, default=500)
    p.add_argument("--n-hard-neg", type=int, default=500)
    return p.parse_args()


def load_model(device):
    print(f"[model] loading checkpoint from {CKPT_PATH}")
    model = torchreid.models.build_model(
        name="resnet50",
        num_classes=1000,  # dummy — we ignore the classifier head at inference
        loss="triplet",
        pretrained=False,
    )
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    # Drop classifier head — checkpoint has 6211 CarDD panel classes, we ignore it
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("classifier.")}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[model]   missing keys: {len(missing)} (expected — classifier head skipped)")
    print(f"[model]   unexpected keys: {len(unexpected)}")
    return model.to(device).eval()


def build_transform(augment: bool):
    tfms = [T.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32))]
    if augment:
        tfms += [
            T.RandomCrop(IMAGE_SIZE),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    else:
        tfms.append(T.CenterCrop(IMAGE_SIZE))
    tfms += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(tfms)


def crop_panel(image: Image.Image, bbox):
    """Crop image to COCO bbox [x, y, w, h] with 10% padding."""
    x, y, w, h = bbox
    pad_x = w * PADDING
    pad_y = h * PADDING
    left = max(0, int(x - pad_x))
    top = max(0, int(y - pad_y))
    right = min(image.width, int(x + w + pad_x))
    bottom = min(image.height, int(y + h + pad_y))
    return image.crop((left, top, right, bottom))


def load_instances():
    coco = COCO(str(VAL_ANNOTATIONS))
    img_ids = coco.getImgIds()
    instances = []
    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        img_path = VAL_IMAGES / img_info["file_name"]
        if not img_path.exists():
            continue
        for ann_id in coco.getAnnIds(imgIds=img_id):
            ann = coco.loadAnns(ann_id)[0]
            bbox = ann["bbox"]
            if bbox[2] < 8 or bbox[3] < 8:
                continue
            instances.append(
                {
                    "image_id": img_id,
                    "ann_id": ann_id,
                    "bbox": bbox,
                    "image_path": str(img_path),
                }
            )
    return instances


def sample_pairs(instances, n_pos, n_easy_neg, n_hard_neg, rng):
    by_image = {}
    for inst in instances:
        by_image.setdefault(inst["image_id"], []).append(inst)

    pos_anchors = rng.sample(instances, min(n_pos, len(instances)))
    pos_pairs = [(inst, inst) for inst in pos_anchors]

    easy_neg_pairs = []
    for _ in range(n_easy_neg):
        a, b = rng.sample(instances, 2)
        while a["image_id"] == b["image_id"]:
            a, b = rng.sample(instances, 2)
        easy_neg_pairs.append((a, b))

    multi_inst_images = [im for im, insts in by_image.items() if len(insts) >= 2]
    hard_neg_pairs = []
    if multi_inst_images:
        for _ in range(n_hard_neg):
            img_id = rng.choice(multi_inst_images)
            a, b = rng.sample(by_image[img_id], 2)
            hard_neg_pairs.append((a, b))
    else:
        print("[sample] WARNING: no multi-instance val images — hard negatives skipped")

    return pos_pairs, easy_neg_pairs, hard_neg_pairs


def embed(model, image, bbox, transform, device):
    crop = crop_panel(image, bbox)
    tensor = transform(crop).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
    feat = out[0] if isinstance(out, tuple) else out
    feat = F.normalize(feat, dim=1)
    return feat.squeeze(0).cpu().numpy()


def pair_similarity(model, inst_a, inst_b, device, same_instance, augment):
    """Load images, crop, embed both, return cosine similarity."""
    tf = build_transform(augment)
    img_a = Image.open(inst_a["image_path"]).convert("RGB")
    img_b = img_a if same_instance else Image.open(inst_b["image_path"]).convert("RGB")
    emb_a = embed(model, img_a, inst_a["bbox"], tf, device)
    emb_b = embed(model, img_b, inst_b["bbox"], tf, device)
    return float(np.dot(emb_a, emb_b))


def score_pairs(model, pairs, device, label, same_instance, augment):
    scores = []
    n = len(pairs)
    for i, (a, b) in enumerate(pairs):
        sim = pair_similarity(model, a, b, device, same_instance=same_instance, augment=augment)
        scores.append(sim)
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"[score]   {label} {i + 1}/{n}")
    return np.array(scores)


def main():
    args = parse_args()
    rng = random.Random(RANDOM_SEED)
    device = args.device
    print(f"[cfg] device={device}  seed={RANDOM_SEED}")
    print(f"[cfg] pairs: pos={args.n_pos}  easy_neg={args.n_easy_neg}  hard_neg={args.n_hard_neg}")

    model = load_model(device)

    print(f"[data] loading val instances from {VAL_ANNOTATIONS}")
    instances = load_instances()
    print(f"[data]   {len(instances)} valid mask instances")

    print("[sample] building pair sets")
    pos, easy_neg, hard_neg = sample_pairs(
        instances, args.n_pos, args.n_easy_neg, args.n_hard_neg, rng
    )
    print(f"[sample]   pos={len(pos)}  easy_neg={len(easy_neg)}  hard_neg={len(hard_neg)}")

    print("[score] computing cosine similarities")
    scores_pos = score_pairs(model, pos, device, "pos", same_instance=True, augment=True)
    scores_easy = score_pairs(model, easy_neg, device, "easy_neg", same_instance=False, augment=False)
    scores_hard = score_pairs(model, hard_neg, device, "hard_neg", same_instance=False, augment=False)

    print()
    print("[stats] cosine similarity distributions:")
    print(f"        positive   mean={scores_pos.mean():.4f}  std={scores_pos.std():.4f}")
    print(f"        easy neg   mean={scores_easy.mean():.4f}  std={scores_easy.std():.4f}")
    if len(scores_hard):
        print(f"        hard neg   mean={scores_hard.mean():.4f}  std={scores_hard.std():.4f}")

    # AUROC overall: positives vs all negatives
    all_neg = np.concatenate([scores_easy, scores_hard]) if len(scores_hard) else scores_easy
    all_scores = np.concatenate([scores_pos, all_neg])
    all_labels = np.concatenate([np.ones_like(scores_pos), np.zeros_like(all_neg)])
    auroc_overall = roc_auc_score(all_labels, all_scores)
    fpr_o, tpr_o, _ = roc_curve(all_labels, all_scores)

    # AUROC hard only
    auroc_hard = None
    if len(scores_hard):
        hard_scores = np.concatenate([scores_pos, scores_hard])
        hard_labels = np.concatenate([np.ones_like(scores_pos), np.zeros_like(scores_hard)])
        auroc_hard = roc_auc_score(hard_labels, hard_scores)
        fpr_h, tpr_h, _ = roc_curve(hard_labels, hard_scores)

    print()
    print("[results]")
    print(f"        AUROC (overall):        {auroc_overall:.4f}")
    if auroc_hard is not None:
        print(f"        AUROC (hard-neg only): {auroc_hard:.4f}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_o, tpr_o, linewidth=2, label=f"Overall (AUROC={auroc_overall:.3f})")
    if auroc_hard is not None:
        plt.plot(fpr_h, tpr_h, linewidth=2, label=f"Hard-neg only (AUROC={auroc_hard:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Stage 4 — Same-panel vs different-panel discrimination")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = REPORT_DIR / "stage4_auroc.png"
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"        ROC curve saved: {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
