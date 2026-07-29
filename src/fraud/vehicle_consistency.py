"""Vehicle-consistency hard gate for multi-photo claims.

Detects when a claim contains photos of DIFFERENT vehicles — e.g. someone
photographs their own lightly-damaged car from 3 angles then slips in one
photo of a totaled car found online. Current per-image fraud signals cannot
catch this because each photo passes on its own merits.

Approach:
  - Load the VeRi-776 pretrained ResNet50 (vehicle-level ReID by design).
  - Per image: detect the largest car/truck bbox via COCO YOLO, crop, embed
    to 2048-d, L2-normalize.
  - Pairwise cosine similarity across all photos in the claim.
  - If ANY pair falls below threshold → triggered (fraud_score forced to 1.0,
    claim rejected). Not a weighted signal — this is a definitive claim-breaker.

Why VeRi (not the CarDD fine-tune): CarDD fine-tuning specialized the
embedding for PANEL-level similarity (same-panel-across-views). VeRi is
trained for VEHICLE identity by design and stays generic to full-car crops.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchreid
import torchvision.transforms as T
from PIL import Image

VERI_CKPT = Path("checkpoints/same_part_detection/model.pth.tar-30")
COCO_CAR_CLASSES = {2, 7}  # car, truck
DEFAULT_THRESHOLD = 0.80

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 256

_TRANSFORM = T.Compose([
    T.Resize((INPUT_SIZE + 32, INPUT_SIZE + 32)),
    T.CenterCrop(INPUT_SIZE),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_veri_model(ckpt_path=VERI_CKPT, device="cpu"):
    """Load VeRi-776 pretrained ResNet50 (torchreid triplet format)."""
    model = torchreid.models.build_model(
        name="resnet50", num_classes=1000, loss="triplet", pretrained=False,
    )
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("classifier.")}
    model.load_state_dict(state_dict, strict=False)
    return model.to(device).eval()


def largest_car_crop(image_bgr, coco_yolo):
    """Return the largest car/truck crop from COCO YOLO detection.

    Falls back to the whole image if no car detected — caller can still embed
    it and compare, though similarity will be lower quality on non-car crops.
    """
    result = coco_yolo(image_bgr, verbose=False, conf=0.25)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return image_bgr, False

    h, w = image_bgr.shape[:2]
    best_area = 0
    best_box = None
    for box, cls in zip(result.boxes.xyxy.cpu().numpy(),
                        result.boxes.cls.cpu().numpy().astype(int)):
        if cls not in COCO_CAR_CLASSES:
            continue
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best_box = (int(x1), int(y1), int(x2), int(y2))

    if best_box is None:
        return image_bgr, False

    x1, y1, x2, y2 = best_box
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w, x2); y2 = min(h, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return image_bgr, False
    return image_bgr[y1:y2, x1:x2], True


def embed_car(crop_bgr, model, device):
    """Return L2-normalized 2048-d embedding."""
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(crop_rgb)
    tensor = _TRANSFORM(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
    feat = out[0] if isinstance(out, tuple) else out
    feat = F.normalize(feat, dim=1)
    return feat.squeeze(0).cpu().numpy()


def check_vehicle_consistency(image_paths, coco_yolo, veri_model=None,
                              device="cpu", threshold=DEFAULT_THRESHOLD):
    """Run pairwise vehicle-identity check across all photos in a claim.

    Returns a dict with the pairwise similarity matrix, min similarity,
    the offending pair (if any), and a triggered flag. Single-image claims
    return triggered=False by definition (nothing to compare against).
    """
    paths = [Path(p) for p in image_paths]
    n = len(paths)
    base = {
        "triggered": False,
        "threshold": threshold,
        "image_count": n,
        "image_names": [p.name for p in paths],
    }
    if n < 2:
        base["reason"] = "single-image claim — pairwise check not applicable"
        return base

    if veri_model is None:
        veri_model = load_veri_model(device=device)

    embeddings = []
    car_detected = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            embeddings.append(None)
            car_detected.append(False)
            continue
        crop, found = largest_car_crop(img, coco_yolo)
        car_detected.append(found)
        embeddings.append(embed_car(crop, veri_model, device))

    valid_idx = [i for i, e in enumerate(embeddings) if e is not None]
    if len(valid_idx) < 2:
        base["reason"] = "not enough valid embeddings to compare"
        base["car_detected"] = car_detected
        return base

    embs = np.stack([embeddings[i] for i in valid_idx])
    sim_matrix = embs @ embs.T  # cosine — L2-normalized

    full_matrix = [[None] * n for _ in range(n)]
    for a, i in enumerate(valid_idx):
        for b, j in enumerate(valid_idx):
            full_matrix[i][j] = round(float(sim_matrix[a, b]), 4)

    min_sim = 1.0
    offending = None
    for a in range(len(valid_idx)):
        for b in range(a + 1, len(valid_idx)):
            s = float(sim_matrix[a, b])
            if s < min_sim:
                min_sim = s
                offending = (valid_idx[a], valid_idx[b], round(s, 4))

    triggered = min_sim < threshold
    result = {
        **base,
        "triggered": triggered,
        "min_similarity": round(min_sim, 4),
        "pairwise_similarity": full_matrix,
        "car_detected": car_detected,
    }
    if triggered and offending is not None:
        i, j, s = offending
        result["offending_pair"] = {
            "image_a_index": i,
            "image_b_index": j,
            "image_a_name": paths[i].name,
            "image_b_name": paths[j].name,
            "cosine_similarity": s,
        }
        result["verdict"] = "different vehicles detected — claim rejected"
    else:
        result["verdict"] = "all photos consistent with a single vehicle"
    return result
