# Auto Insurance Damage AI

Two-stage computer vision pipeline that turns a photo of a damaged car into per-instance damage segments with a cross-validated damage type label.

**Week 1 status (Jul 6, 2026):** Stage 1 (damage classifier) + Stage 2 (instance segmentation) both trained on CarDD, both evaluated on the held-out test split, and chained end-to-end into a single script that emits an overlay image + a structured JSON per input photo.

- **Stage 1 — Multi-label damage classifier.** ResNet50, 6 sigmoid heads, focal BCE (γ=2). **Test macro-F1 = 0.862** on 374 held-out images.
- **Stage 2 — Instance segmentation.** YOLOv8n-seg, 50 epochs on Colab T4. **Test mask mAP50-95 = 0.536**, box mAP50-95 = 0.559.
- **Stage 1+2 integration.** YOLO produces masks + boxes → each crop is fed through Stage 1 → agreement rate reported as a triage signal.

## Pipeline demo

Four test images picked to span the class mix. Overlays render Stage 2's masks + bounding boxes; when Stage 1 disagrees with the YOLO label, both are shown side-by-side (`yolo_label  s1:stage1_label`).

**Multi-damage crash (glass shatter + dent + lamp broken):**

![multi-damage](docs/screenshots/000042_overlay.jpg)

**Glass shatter, clean solo case (Stage 2's strongest class):**

![glass shatter solo](docs/screenshots/000090_overlay.jpg)

**Tire flat + dents (rare class, but Stage 1 and Stage 2 agreed 4/4):**

![tire flat](docs/screenshots/000237_overlay.jpg)

**Crack (weakest class) — three of five instances triggered Stage 1 disagreements. These are the *useful* disagreements: the classifier saw the crop and voted "scratch" or "dent" instead. That signal is exactly what a human triager should double-check:**

![crack disagreements](docs/screenshots/000550_overlay.jpg)

Across the 5-image demo run: **22 instances. Top-1 agreement between Stage 2 and Stage 1: 12/22 (55%).** But top-1 tells only half the story — Stage 1's most-confident class was below 0.5 on **9/22 crops (41%)**, meaning the whole-image-trained classifier genuinely didn't recognize those tight damage crops. That 41% silent rate is the honest measure of the distribution shift baked into the design (see below). On the 13 crops where Stage 1 was confident enough to vote, it agreed with YOLO on 10 (77%). Disagreements are concentrated on crack and diffuse-boundary damage — dent vs. scratch on a crumpled panel is genuinely ambiguous, which is exactly the kind of instance a triage system should flag.

## Stage 1 — damage classifier

**Architecture:** ResNet50 pretrained on ImageNet, `backbone.fc` replaced with a 6-output linear head. 640×640 letterboxed input. Focal BCE loss (α=0.25, γ=2) on top of sigmoid — chosen from EDA that flagged 38% multi-label images and an 11× class imbalance.

**Test set (374 images, 555 positive labels, uniform threshold 0.5):**

| class          | support | precision | recall | F1    | AP    |
| -------------- | ------: | --------: | -----: | ----: | ----: |
| scratch        | 183     | 0.896     | 0.896  | 0.896 | 0.961 |
| dent           | 157     | 0.855     | 0.866  | 0.861 | 0.948 |
| crack          |  48     | 0.806     | 0.604  | **0.690** | 0.791 |
| lamp broken    |  65     | 0.851     | 0.877  | 0.864 | 0.912 |
| glass shatter  |  71     | 0.985     | 0.944  | 0.964 | 0.990 |
| tire flat      |  31     | 0.963     | 0.839  | 0.897 | 0.954 |
| **macro-F1**   |         |           |        | **0.8619** |       |

**Val→test drop = 0.032** (val macro-F1 was 0.8942 @ epoch 26). Two per-class notes worth reporting:

- **Tire flat is the rarest class in training (319 instances), but landed at test F1 0.897.** Focal γ=2 does what it's supposed to. This was the class most likely to collapse.
- **Crack is the one real weakness — test recall 0.604, meaning the model misses roughly 40% of cracks it should catch.** For an insurance use case that's costly (cracks = expensive repairs), and the model knows: crack AP is the lowest at 0.791, so no threshold tweak recovers it. The planned fix is synthetic Blender-rendered crack augmentation in Week 3.

### Threshold tuning: tried and rejected (kept as a negative result)

Sweeping per-class thresholds on val (via `scripts/tune_thresholds.py`) picked non-0.5 optima for every class, and pushed val macro-F1 from 0.8942 to 0.8995 (+0.005 — noise-floor). But on test, the same thresholds regressed macro-F1 from 0.8619 to 0.8478 (−0.014). Classic val-set overfitting via thresholds. Production uses uniform threshold 0.5. `configs/thresholds.json` and `reports/best_full_e30_test/per_class_metrics.csv` (which stores the tuned-threshold breakdown) both stay in the repo as documented ablation.

## Stage 2 — instance segmentation

**Architecture:** YOLOv8n-seg (~3.4M params, ~12 GFLOPs), pretrained on COCO, fine-tuned on CarDD's COCO polygon annotations converted to YOLO seg format. 50 epochs, batch 16, imgsz 640, Colab T4 (~1.6 hours wall clock).

**Choice of nano over small:** CarDD only has 2,816 training images — larger variants overfit. Nano also exports to a ~10 MB ONNX, which is what Week 3 mobile inference needs. Fallback trigger was "if mask mAP < 0.4 by epoch 25, bump to yolov8s-seg" — never fired.

**Test set (374 images, 785 instances):**

| class          | test mask mAP50-95 | val mask mAP50-95 | val→test |
| -------------- | -----------------: | ----------------: | -------: |
| glass shatter  | 0.902              | 0.934             | −0.032   |
| tire flat      | 0.864              | 0.921             | −0.057   |
| lamp broken    | 0.687              | 0.756             | −0.069   |
| dent           | 0.321              | 0.296             | +0.025   |
| scratch        | 0.273              | 0.266             | +0.007   |
| crack          | **0.167**          | 0.115             | +0.052   |
| **overall**    | **0.536**          | 0.548             | −0.012   |

**Val→test overall drop of 0.012 is well inside the ≤0.02 gold standard**, and the *diffuse* classes (scratch/dent/crack) actually improved on test — the val split had a slightly harder draw of them, not a val-overfit model. Box mAP50-95 was 0.559.

Two things stand out:

- **Glass shatter and tire flat are basically solved as segmentation targets** (mAP > 0.86 on test).
- **Crack is the shared weakness of both stages.** Its 0.167 mask mAP50-95 partly reflects that crack instances are pixel-thin lines with hard-to-pin polygon boundaries; even the ground-truth masks are debatable at that scale. The recall issue in Stage 1 has the same root cause. Same Week 3 augmentation fix should benefit both stages.

## Stage 1+2 integration

Running `scripts/pipeline_end_to_end.py` on a single image or a directory produces, per image:

- `<stem>_overlay.jpg` — masks (filled + colored per class), bounding boxes, per-instance labels. Stage 1's label only appears when it disagrees with Stage 2, which keeps the overlay clean on agreements.
- `<stem>_instances.json` — one entry per instance with YOLO class + confidence, Stage 1 top-1 class + probability, Stage 1 multi-label positives (≥0.5), full 6-way probability vector, mask area in pixels, and bbox. Plus a summary field `stage1_top1_agreement` for quick triage.

```bash
python scripts/pipeline_end_to_end.py --image path/to/photo.jpg
# or a directory:
python scripts/pipeline_end_to_end.py --image path/to/dir/ --out-dir outputs/pipeline_demo
```

### Honest limitation: distribution shift on the crops

Stage 1 was trained on **whole letterboxed 640×640 images** — the network's field of view during training was the entire car. In the pipeline it's called on **tightly-cropped damage regions** — same preprocessing, but a very different distribution of what's in the frame. The 41% silent rate on crops (Stage 1 assigning no class above 0.5) is the direct measurement of this shift, and it's the honest reason top-1 agreement sits at 55% rather than 95%.

I'm keeping Stage 1 in the pipeline anyway for three reasons:
1. **Portfolio narrative** — two independently trained models cross-validating is a better story than one model doing everything.
2. **Disagreement itself is useful.** A crack instance where Stage 1 says "dent 0.41 / scratch 0.70" is a genuine uncertainty signal that a human triager should look at. That's a feature, not noise.
3. **Both models are already built** — the marginal cost of chaining them is 5ms per instance at inference, and the JSON output makes the disagreements queryable downstream.

Framing this as **"verification / second opinion"** rather than **"authoritative reclassification"** is the correct read of what the pipeline does.

## Repo structure

```
├── data/                            # (gitignored)
│   ├── cardd/                       # CarDD raw release
│   └── cardd_yolo/                  # YOLO-format labels + image junctions
├── checkpoints/                     # (gitignored)
│   ├── best_full_e30.pt             # Stage 1 checkpoint
│   └── yolov8n_seg_e50_best.pt      # Stage 2 checkpoint
├── configs/
│   └── thresholds.json              # Tuned per-class thresholds (ablation)
├── data/
│   └── cardd.yaml                   # YOLO dataset config (tracked)
├── docs/screenshots/                # README overlays
├── notebooks/
│   └── 01_eda.ipynb                 # CarDD EDA (Jun 19)
├── outputs/pipeline_demo/           # (gitignored) Pipeline runs
├── reports/
│   ├── best_full_e30/               # Stage 1 val eval artifacts
│   └── best_full_e30_test/          # Stage 1 test eval artifacts
├── runs/segment/val-2/              # (gitignored) Stage 2 test eval plots
├── scripts/
│   ├── coco_to_yolo_seg.py          # CarDD COCO polygons → YOLO seg .txt
│   ├── link_yolo_images.py          # images/ dir junction for YOLO layout
│   ├── train_classifier.py          # Stage 1 training (local; Colab notebook is authoritative)
│   ├── eval.py                      # Stage 1 val/test eval + artifacts
│   ├── tune_thresholds.py           # Per-class threshold sweep (ablation)
│   └── pipeline_end_to_end.py       # Stage 1+2 chained inference
└── src/
    ├── data/cardd_dataset.py        # Dataset, letterbox, CLASSES
    └── models/damage_classifier.py  # ResNet50 + 6-way sigmoid head
```

## Reproduce

**Setup (Windows / venv):**
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

**Get CarDD** — request the release from the [CarDD authors](https://github.com/CarDD-USTC/CarDD) and extract to `data/cardd/CarDD_release/CarDD_COCO/` (annotations/, train2017/, val2017/, test2017/).

**Stage 1 eval (needs Stage 1 checkpoint):**
```bash
python scripts/eval.py \
  --ckpt checkpoints/best_full_e30.pt \
  --data-root data/cardd/CarDD_release/CarDD_COCO \
  --split test
```
Writes `reports/best_full_e30_test/` — per-class metrics CSV, PR curves, co-occurrence heatmap, misclassified CSV, cached `raw.npz`.

**Stage 2 eval (needs Stage 2 checkpoint + `cardd_yolo/` labels):**
```bash
python scripts/coco_to_yolo_seg.py    # first time only
python scripts/link_yolo_images.py    # Windows dir junctions
yolo segment val \
  model=checkpoints/yolov8n_seg_e50_best.pt \
  data=data/cardd.yaml \
  split=test
```

**Stage 1+2 pipeline:**
```bash
python scripts/pipeline_end_to_end.py --image outputs/pipeline_demo/inputs
```

## Design decisions (why these numbers)

- **Multi-label sigmoid + focal BCE, not softmax cross-entropy.** EDA showed 38.25% of CarDD images have multiple co-occurring damage types on the same photo. Softmax would force a single winner and silently drop half the labels.
- **Focal γ=2, not resampling.** Class imbalance is only ~11×, well within focal's strong regime. Oversampling tire flat 11× would have poisoned val with duplicates.
- **YOLOv8-seg over Mask R-CNN.** Week 3 requires clean ONNX export for mobile inference. YOLOv8 wins on phones. Mask R-CNN would have been the more "standard" pick but doesn't survive the deployment target.
- **Nano over small.** CarDD's 2,816 training images are on the low end for anything bigger. Fallback trigger to `yolov8s-seg` never fired.
- **Two independently trained models over one multi-task head.** A two-task head would have shared representations, but I wanted the pipeline to give me a second opinion / disagreement signal — that only works if the two models were trained separately.

## What's next (Week 2 – Week 4)

- **Week 2 — Cost regression + severity.** Add a per-mask severity regressor (light/moderate/severe) and a calibrated cost head. Dollar-MAE, not accuracy, becomes the evaluation metric. Calibration plots matter more than mean error for the insurance use case.
- **Week 2 — Multi-view fusion.** Same damaged panel photographed from 3-4 angles should collapse to one instance, not four. Panel-embedding + Hungarian matching across views.
- **Week 3 — Mobile inference.** ONNX export of both models, plus a FastAPI wrapper for a demo. Target sub-2-second inference on a mid-range phone.
- **Week 3 — Crack augmentation.** Blender-rendered synthetic cracks pasted on clean car photos, retrain Stage 1 + Stage 2 with the augmented set. Target: crack test F1 ≥ 0.80, crack mask mAP50-95 ≥ 0.30.
- **Week 3 — Image quality gate.** Small MobileNet that rejects garbage inputs (blur, non-car, extreme angle) before either damage model runs.
- **Week 4 — Fraud signal.** Stock-photo / screenshot / duplicate detection. Uses image hashing + a small classifier over EXIF and JPEG-recompression artifacts.

## Dataset

**CarDD** — 4,000 images, 8,740 damage instances, 6 classes: scratch (3,595), dent (2,543), crack (898), lamp broken (704), glass shatter (681), tire flat (319). Split 2,816 / 810 / 374 images (train / val / test). Median resolution 1000×667, 38% multi-label. Full EDA is in `notebooks/01_eda.ipynb`.
