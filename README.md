# Auto Insurance Damage AI

Multi-stage computer vision pipeline that turns a photo of a damaged car into per-instance damage segments, a cross-validated damage type label, a class-normalized severity bucket, a USD cost estimate with a confidence-scaled uncertainty band, and a fraud-risk score across three orthogonal detection signals.

### 🔗 [Live demo → insurance-ai-lyart.vercel.app](https://insurance-ai-lyart.vercel.app/)

The frontend runs three bundled demo cases (heavy damage, minor damage, multi-angle fraud rejection) against real pipeline output so recruiters see the full audit-style UI without needing a live backend. Uploading a fresh photo requires the backend to be running — that path is wired up but not currently deployed.

**Watch it run:**

<table>
<tr>
<td width="50%">

https://github.com/Swoyesh/InsuranceAI/raw/main/docs/videos/full_single_car.mp4

**Single-photo claim** — upload → 6-stage pipeline → cost estimate + fraud audit.

</td>
<td width="50%">

https://github.com/Swoyesh/InsuranceAI/raw/main/docs/videos/different_cars.mp4

**Fraud rejection** — two photos of *different* cars submitted as one claim. Vehicle-consistency hard gate fires, score forced to 1.0, verdict = REJECTED.

</td>
</tr>
</table>

**Status:** Full 6-stage pipeline + React frontend shipped. Backend can run locally (`python app.py`) or on a self-hosted VPS; hosted-tier free deploys are not currently viable (HF now paywalls CPU-basic; Cloud Run works but requires setup).

- **Stage 1 — Multi-label damage classifier.** ResNet50, 6 sigmoid heads, focal BCE (γ=2). **Test macro-F1 = 0.862** on 374 held-out images.
- **Stage 2 — Instance segmentation.** YOLOv8n-seg, 50 epochs on Colab T4. **Test mask mAP50-95 = 0.536**, box mAP50-95 = 0.559.
- **Stage 3 — Severity (v1.2).** Class-normalized size percentiles with dual calibration (`car_area` + `image_area`). Null-severity fallback eliminated.
- **Stage 4 — Panel embedding + duplicate collapse.** ResNet50 (ImageNet → VeRi-776 → CarDD transfer). **AUROC 0.9997 overall, 0.9994 hard-negative-only** on held-out CarDD val pairs. Collapses overlapping YOLO detections into unique panels before Stage 5 counts them.
- **Stage 5 — Cost estimator (v1.3).** Config-driven base rates × severity × per-class FRED inflation × region, with a `[low, high]` band scaled by a pipeline-confidence heuristic.
- **Stage 6 — Fraud head.** Three-signal fraud detection stack — EXIF anomaly (0.55), perceptual hashing against a 2,816-image reference DB (0.30), Error Level Analysis (0.15). Aggregated `fraud_score` with a 0.5 flag threshold for human review.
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

## Stage 3 — Severity (v1.3)

**Problem:** "How bad is this dent?" isn't answered by class or mask area alone. A large scratch on a small photo and a small scratch on a wide shot both have the same pixel count but very different real-world severity.

**Approach:** class-normalized size percentiles. For each damage class, calibrate the empirical distribution of `damage_area / reference_area` across the full training set, then bucket each new instance into severity 1–4 by where it lands in that class's own distribution (p25 / p50 / p75 / p95 splits).

**The dual-percentile fix (v1.2).** v1.0 used `damage_area / car_area`, with a COCO-pretrained YOLO to find the car. Clean when a car is detected, but roughly half of CarDD test images fail COCO car detection (tight crops, close-ups, night shots). Those instances got a `[FALLBACK]` null severity — which then leaked into the cost estimator as an authoritative-looking 1.0× default.

v1.2 calibrates **two** independent percentile sets in one pass:
- `car_area` percentiles — used when a car is detected
- `image_area` percentiles — used when it isn't

Both are stored side-by-side in `configs/severity_percentiles.json`. Every instance now gets a real severity from *some* distribution, with the `severity_denominator` field tagging which regime it used. **Null severities on the 5-image demo dropped from 5/22 → 0/22.**

The reusable idea here is **tagged dual-calibration**, not "add a fallback". When a bimodal input distribution can't be unified, calibrate against both modes separately and record which one fired. Downstream stages read the tag and know what to trust — the tag is what makes the cost estimator's uncertainty band possible (see Stage 5).

**Calibration N (training set):**

| class          | n (car_area) | n (image_area) |
| -------------- | -----------: | -------------: |
| scratch        | 1,682        | 3,288          |
| dent           | 1,381        | 2,307          |
| crack          |   437        |   828          |
| lamp broken    |   355        |   635          |
| glass shatter  |   350        |   610          |
| tire flat      |   219        |   287          |

`image_area` sees ~2× the samples because it doesn't filter out no-car images. Image-area percentiles run systematically lower than car-area (background pixels inflate the denominator), which is expected — the two axes calibrate on their own scale.

### Aggregate-severity override (v1.3)

**The failure mode.** Class-normalized percentiles are inherently local — they compare each detection against its own class distribution. On a car with many different-class damage regions spread across the body, no single detection crosses p95 for its class, and severity 4 never fires. Empirically: a Gemini-generated catastrophic Golf case (6 unique panels, obvious total loss on visual inspection) was assigned max severity 3 across all detections. The Stage 5 compound-damage multiplier, which triggers on ≥2 sev-4 panel groups, then stayed dormant on exactly the cases it was designed to catch.

**The extension.** After the per-instance bucket runs, a second pass checks for spread-damage patterns that the local percentiles can't see. The override fires only when **all three** signals align:

- `aggregate_damage_fraction > 0.15` — 15%+ of the visible car surface shows damage (spread signal)
- `unique_panel_groups ≥ 5` — damage clustered by Stage 4 into ≥5 physical panels (multi-panel signal)
- `avg_stage1_confidence ≥ 0.6` — Stage 1 classifier is confident enough to trust its own labels (quality gate)

When all three pass, the two largest detections per `panel_group_id` are promoted to severity 4. The Stage 5 compound-damage multiplier then engages naturally on the resulting ≥2 sev-4 panel groups.

**Why AND, not OR.** An initial OR-based design triggered spuriously on close-up shots. Geometry-inflated aggregate fraction (because the car fills the frame) or Stage-4 over-splitting adjacent regions into multiple "panels" would each individually fire on legitimate single-corner damage. Requiring all three signals simultaneously filters the false positives.

**Why the confidence gate.** Empirical test: a close-up of a single damaged fender produced 5 "panels" (Stage 4 over-splitting adjacent regions) with 80% Stage-1/Stage-2 class disagreement. Without a confidence gate, the override would have promoted 3 detections to sev-4 and stacked a ×1.5 compound multiplier on an image where the two classifiers can't even agree on what they're looking at. That's how heuristic patches produce worse outputs than doing nothing. The 0.6 confidence floor blocks it.

**Combined-mode integration.** In multi-photo claims, the override runs **once** across the whole claim (not per-image), using the sum of per-image car areas as the denominator. This prevents double-promoting when the same physical damage appears in multiple photos.

**Limitation.** The thresholds (0.15, 5, 0.6) are gut estimates calibrated on a handful of internal test cases, not a body-shop-quoted validation set. Post-ship work: sweep these against ground-truth repair quotes to defensibly set the numbers.

## Stage 4 — Panel embedding + duplicate collapse

**Problem:** YOLOv8-seg sometimes emits two overlapping detections for a single physical damage — a glass-shatter mask and a scratch mask on the same shattered region, or two crack masks along the same fracture line. Without deduplication, Stage 5 double-counts these as separate panels and inflates the cost.

**Approach:** train a viewpoint-invariant embedding on car crops, then collapse per-image panels by cosine similarity. Two segmentation instances whose embeddings land close in space are the same physical panel, regardless of what YOLO called them.

### Transfer learning: ImageNet → VeRi-776 → CarDD

CarDD gives us ~2,800 damage masks but zero true multi-view pairs — we have no *"same panel from a second camera"* ground truth to learn viewpoint invariance from. VeRi-776 does: **~49k images of 776 vehicles across 20 traffic cameras**, with per-image `vehicle_id` and `camera_id` labels. Every vehicle appears from many angles.

The pretraining ladder:

1. **ImageNet → VeRi-776 (pretraining).** ResNet50 initialized from ImageNet weights, fine-tuned on VeRi-776 with triplet + softmax loss, 30 epochs on Kaggle T4 (~3h 50min wall clock). The network learns: *same vehicle across cameras → close embedding; different vehicle → far embedding.* Final numbers on VeRi-776 test split: **mAP 64.0%, Rank-1 88.4%, Rank-5 95.1%**.
2. **VeRi-776 → CarDD (fine-tuning).** Reused checkpoint, replaced the classifier head to match CarDD's 6,211 panel identities (each damage mask = one identity), 30 epochs on Kaggle T4 with the same triplet head. Softmax training accuracy climbed to 97% — a memorization flag we validated separately via AUROC on held-out pairs.

**Honest note on approach — Track A vs Track B.** The original plan was Track A: load `fast-reid`'s SBS(R50-ibn) checkpoint (published 82% mAP on VeRi-776) and skip pretraining. We pivoted to Track B (train from scratch on Kaggle) after `fast-reid` hit a chain of Windows + Python 3.13 + local CUDA compatibility issues that would have taken longer to patch than to train from scratch. Track B's 64% mAP is below `fast-reid`'s public 82% baseline, but the downstream skill we actually need — *"produce close embeddings for same-panel views"* — was validated separately via AUROC (see below) and lands where we need it.

### Validation: AUROC-on-pairs

torchreid's built-in Market-1501 evaluator doesn't fit CarDD's single-view-per-panel structure (its junk filter removes every candidate match). We built a domain-native eval instead — for 500 positive pairs (same mask, two random augmentations), 500 easy negatives (different masks, different images), and 500 hard negatives (different masks, same image), compute cosine similarity and measure ROC.

| Pair type | N | Mean cosine sim | Std |
| ---: | ---: | ---: | ---: |
| Positive (same mask, augmented) | 500 | 0.9874 | 0.0110 |
| Easy negative (different masks, different images) | 500 | 0.4137 | 0.0982 |
| Hard negative (different masks, same image — same lighting, same car) | 500 | 0.6250 | 0.1669 |

| Metric | Value |
| --- | ---: |
| **AUROC (overall)** | **0.9997** |
| **AUROC (hard-negative only)** | **0.9994** |

![Stage 4 ROC](reports/stage4_auroc.png)

The hard-negative-only AUROC is the honest measurement — it tests whether the embedding can distinguish two genuinely different damage regions on the same car under identical lighting. 0.9994 is comfortably above the 0.85 target.

**Caveat worth flagging.** Positive pairs come from augmentations of the same physical crop, not from truly independent multi-view captures (we don't have that data for CarDD). The measured skill is *"augmentation-invariant panel embedding,"* not *"real cross-camera panel identity."* This is exactly what the pipeline needs — collapsing overlapping YOLO detections on a single input photo — but a stronger multi-view claim would require a CarDD-successor with genuine multi-camera annotations.

### Pipeline integration

`scripts/pipeline_end_to_end.py` runs Stage 4 after Stage 2's segmentation. For each image:

1. For every YOLO instance, crop the bbox (with 10% padding), resize to 256×256, run through Stage 4 → get a 2048-d L2-normalized embedding.
2. Compute pairwise cosine similarity across all instances in this image.
3. Greedy cluster by descending YOLO confidence: any pair with `cos_sim ≥ 0.85` collapses into the higher-confidence instance's panel group.
4. Emit `panel_group_id` per instance and a `panel_merges` audit log.

Stage 5's cost estimator groups by `panel_group_id`, so each physical panel gets one cost entry regardless of how many raw YOLO detections it triggered.

### Real behavior on the demo images

Running the pipeline against the 5 demo images produces **2 legitimate merges**, both worth flagging:

| Image | YOLO instances | Unique panels after Stage 4 | Merge details |
| :--- | ---: | ---: | :--- |
| 000042 | 7 | 6 | glass shatter (`conf=0.83`) + scratch (`conf=0.61`), `cos_sim=0.9996` — **YOLO produced two overlapping detections on the same shattered glass and couldn't agree on the class label; Stage 4 recognized them as one panel** |
| 000550 | 5 | 4 | two crack detections along the same fracture, `cos_sim=0.9211` — **classic overlapping-YOLO-mask case** |
| 000044 / 000090 / 000237 | 5 / 1 / 4 | 5 / 1 / 4 | no merges — Stage 2 produced clean, non-overlapping detections |

The 000042 case is the stronger portfolio moment: not only did Stage 4 collapse a duplicate, it silently resolved a YOLO class disagreement in the process. Stage 5 now bills that region as one glass-shatter panel, not one glass shatter + one scratch.

### Sample instance JSON

```json
{
  "image": "000042.jpg",
  "instance_count": 7,
  "unique_panel_count": 6,
  "stage1_top1_agreement": "4/7",
  "panel_merges": [
    {
      "kept_index": 4,
      "merged_index": 5,
      "cosine_sim": 0.9996,
      "kept_class": "glass shatter",
      "merged_class": "scratch"
    }
  ],
  "instances": [
    {
      "yolo_class": "glass shatter",
      "yolo_conf": 0.8321,
      "stage1_class": "glass shatter",
      "stage1_prob": 0.9645,
      "panel_group_id": 4,
      "bbox": [412.1, 208.4, 793.7, 466.9]
    }
  ]
}
```

`panel_group_id` is the field downstream stages (severity, cost) group by.

## Stage 5 — Cost estimator (v1.3)

Per-instance USD estimate plus a confidence-scaled uncertainty band. All rates and adjustments live in `configs/cost_rates.json`, so retuning is a config change, not a code change.

**Formula per instance:**
```
cost = base_rate[class] × severity_multiplier[severity] × class_inflation_factor × region_factor
```

Aggregated to a per-image `total_estimated_cost_usd`, then wrapped in a `[low, high]` band (v1.3).

### Per-class inflation via FRED

Body-repair cost moves for two very different reasons: labor rates (services) and parts prices (commodities). CPI headline conflates them, so this stage pulls **two** FRED series and maps each damage class to the right one:

- `CUSR0000SETD` — Motor Vehicle Services (labor-driven). Applies to scratch, dent, crack, lamp broken, glass shatter.
- `CUSR0000SETC` — Motor Vehicle Parts and Equipment (commodity-driven). Applies to tire flat.

**Empirical Jan → May 2026:** services inflated **2.77%**, parts **0.17%**. Labor-heavy classes get marked up ~2.8% off their 2026-01-01 base rate; tires basically don't. That's real economic signal, not a hardcoded constant.

**3-tier fallback chain** — never crashes on FRED downtime:

1. `fred_live` — live API call succeeds → cache to disk (30-day TTL)
2. `fred_cache` — API fails or already fetched today → use cached value
3. `hardcoded_fallback` — no cache and no network → compound the config's `inflation_annual_pct` (default 3.2%)

Each fallback is independent per series, so a broken series ID only degrades its own classes — the rest keep running live. Every image records which tier fired per class in `cost_meta.class_inflation[cls].inflation_source`. Auditable end-to-end.

### Uncertainty band (v1.3)

Costs are wrapped in a `[low, high]` window scaled by a confidence factor `k`:

```
k = 0.05                                      # baseline (always some uncertainty)
  + 0.15 × frac_instances_using_image_area    # framing-regime penalty
  + 0.10 × (1 − avg_stage1_prob)              # low-confidence classifier
  + 0.10 × yolo_stage1_disagreement_rate      # cross-stage disagreement
  + 0.05 × frac_non_fred_live_inflation       # stale inflation source
                                              # capped at 0.40
```

Each term maps to a signal already tracked in the pipeline JSON. Nothing invented — it's a heuristic weighted by which uncertainty sources matter most for this domain. The cap is there because past ±40% the band stops carrying information; the right response at that point is a human review flag, not a wider dollar range.

**5-image demo (Jul 13, cache tier active):**

| image  | instances | total   | ±k    | main driver                      |
| ------ | --------: | ------: | ----: | -------------------------------- |
| 000090 |         1 |   $822  | 10.1% | tightest (high conf, agreement)  |
| 000237 |         4 | $2,952  | 12.0% | low disagreement, high conf      |
| 000042 |         7 | $3,237  | 17.1% | moderate disagreement            |
| 000044 |         5 | $2,312  | 23.1% | high disagreement rate           |
| 000550 |         5 | $1,542  | 34.8% | image_area + 3/5 disagreements   |

000550 is widest because three signals compound: image_area denominator (+0.15), 3/5 YOLO/Stage-1 class disagreements (+0.06), and low average Stage 1 confidence (+~0.04). It doesn't hit the 0.40 cap — meaning the pipeline is genuinely uncertain but not "flag for human" uncertain.

Every image on this demo run picked up a flat `+0.05` because inflation was served from the cache, not live FRED. That's intentional: a cached CPI is stale-by-definition, and the model is a little less confident using it. Rerun with `configs/cpi_cache.json` deleted and every k drops by 0.05.

### Sample instance JSON

```json
{
  "image": "000090.jpg",
  "instance_count": 1,
  "stage1_top1_agreement": "1/1",
  "instances": [{
    "yolo_class": "glass shatter",
    "yolo_conf": 0.9252,
    "stage1_class": "glass shatter",
    "stage1_prob": 0.9917,
    "mask_area_px": 254663,
    "damage_frac": 0.4605,
    "severity": 2,
    "estimated_cost_usd": 822.19
  }],
  "severity_denominator": "car_area",
  "total_estimated_cost_usd": 822.19,
  "total_cost_low_usd": 739.29,
  "total_cost_high_usd": 905.09,
  "cost_uncertainty": {
    "k_final": 0.1008,
    "k_raw": 0.1008,
    "capped_at": 0.40,
    "terms": {
      "baseline": 0.05,
      "image_area_fraction": 0.0,
      "avg_stage1_uncertainty": 0.0083,
      "yolo_stage1_disagreement_rate": 0.0,
      "non_fred_live_inflation_rate": 1.0
    }
  },
  "cost_meta": {
    "class_inflation": {
      "glass shatter": {
        "inflation_source": "fred_cache",
        "inflation_factor": 1.0277,
        "meta": {
          "series_id": "CUSR0000SETD",
          "latest_cpi": 452.383,
          "latest_cpi_date": "2026-05-01"
        }
      }
    }
  }
}
```

Every field is auditable: which YOLO class fired, what Stage 1 thought, which denominator regime the severity used, which FRED series priced the inflation, and which of the five terms drove k.

## Stage 6 — Fraud head

**Problem:** insurance fraud on damage claims usually falls into a small number of attack patterns — a Photoshopped scratch pasted onto an intact car photo, a stock damage photo scraped from Google Images and submitted as personal damage, a screenshot of an internet-hosted claim photo, or the same photo reused across multiple claims by a fraud ring. Stage 5's cost estimator is trained to trust its input; without a fraud check, a claimant can walk a fake into a real dollar figure. Stage 6 is that check.

### Three orthogonal signals, one aggregated score

Instead of building one giant "is this image real" classifier, Stage 6 stacks three cheap, interpretable detectors that each attack a different fraud vector. Failures on one signal don't correlate with failures on the others, so an attacker has to defeat all three simultaneously to sneak a claim through.

| Signal | What it inspects | Fraud vector it catches | Weight |
| --- | --- | --- | ---: |
| EXIF anomaly | Metadata inside the JPEG header (camera Make/Model, DateTime, Software tag) | Photoshop / GIMP / Snapseed edits (editor signature leaks into EXIF), screenshots (no EXIF at all), platform-stripped uploads (WhatsApp/Facebook) | 0.55 |
| Perceptual hash (pHash) | Pixel content, reduced to a 64-bit fingerprint | Stock damage photos, previously-submitted claim images, fraud rings reusing the same photo across claims | 0.30 |
| Error Level Analysis (ELA) | Local JPEG compression artifacts | Copy-paste splicing (regions compressed twice show elevated error) — narrow but sometimes catches obvious splices | 0.15 |

Aggregation:

```
fraud_score = 0.55 × exif_score + 0.30 × phash_score + 0.15 × ela_score
```

Threshold: `fraud_score ≥ 0.5` flags the image for human review before the Stage 5 dollar amount is accepted.

### EXIF anomaly — the primary signal

Every fresh phone/camera photo carries 30-50 EXIF tags — `Make`, `Model`, `DateTimeOriginal`, GPS coordinates, ISO/aperture/shutter, and an autogenerated `Software` tag identifying the capture device (`iOS 18.2`, `Android 14`, `Canon EOS ...`). Editing an image almost always mutates this metadata: Photoshop stamps `Adobe Photoshop 24.0` into the `Software` tag, screenshots have zero EXIF at all, WhatsApp / Facebook / iMessage strip most fields for privacy.

`src/fraud/exif_check.py` runs four independent checks and accumulates them into a score capped at 1.0:

- **`NO_EXIF`** (+0.90) — screenshot or platform-stripped upload
- **`SPARSE_EXIF`** (+0.30) — fewer than 10 tags, well below a real capture's 30-50
- **`EDITOR_SIGNATURE`** (+0.60) — `Software` tag contains any of Photoshop, GIMP, Snapseed, Lightroom, Affinity Photo, Pixlr, Paint.NET, Topaz, Luminar
- **`MISSING_CAMERA_TAGS`** (up to +0.45) — missing `Make`, `Model`, or `DateTimeOriginal`, weighted at 0.15 per missing tag

HEIC support is optional but included via `pillow_heif` — iPhone photos come through cleanly. Verified empirically:

| Image | Result |
| --- | --- |
| CarDD training image (research-stripped EXIF) | `score=0.90, flags=[NO_EXIF]` |
| Fresh iPhone 16 Pro HEIC capture | `score=0.15, flags=[MISSING_CAMERA_TAGS (DateTimeOriginal)]` |

The 0.75-point gap between a real capture and a stripped image is what makes EXIF the strongest single signal — hardest to fake, easiest to check.

### Perceptual hashing — content-match against a known-suspicious DB

Perceptual hashing reduces an image to a 64-bit fingerprint that's robust to small edits (resize, crop, brightness shift) but changes sharply if the underlying scene changes. Two images with the same content produce hashes with a small Hamming distance; unrelated images have distances of 20-30+ out of 64 bits.

The reference database is any set of images we consider "known-fraudulent to submit." For the current build, that's the **CarDD training set — 2,816 hashes**. Anyone who submits a photo lifted from a public research dataset is caught immediately, at essentially zero engineering cost. A production build would extend this with stock damage photos from image search sites and a rolling database of previously-submitted claim photos to catch fraud rings.

`src/fraud/phash_check.py` computes the input image's pHash, searches for the closest reference match, and maps Hamming distance → score:

| Hamming distance | Score | Interpretation |
| ---: | ---: | :--- |
| ≤ 5 | 0.90 | Near-identical to a reference image |
| ≤ 10 | 0.60 | Visually similar |
| ≤ 15 | 0.30 | Weakly similar |
| > 15 | 0.00 | Unrelated |

Empirical checks:

- Self-match (CarDD image vs itself in the DB) → `dist=0, score=0.90` ✓
- Unrelated iPhone HEIC vs the 2,816-hash DB → `dist=18, closest=000028.jpg, score=0.00` ✓

Building the DB from scratch on CarDD takes ~3 minutes of CPU (see `scripts/build_reference_hashes.py`). Lookup is ~2,816 XOR-popcounts per query, so millisecond-fast at inference.

### Error Level Analysis — bonus signal with an honest limitation

ELA re-saves the input as JPEG at a known quality, diffs the re-saved version against the original pixel-wise, and looks for regions with elevated compression error. Copy-pasted content that was compressed twice (once in the source, once in the composite) shows brighter than singly-compressed background — visible as a hot spot in the ELA heatmap.

`src/fraud/ela.py` reduces the heatmap to a single number via `p95 − p50` (the 95th-percentile intensity minus the median), which catches spatially-concentrated hot spots better than global standard deviation. That was the second scoring formula tried after the first (global std) turned out to get diluted by large dark backgrounds.

**Honest empirical result — ELA is weak in modern practice.** Testing on a manually-tampered CarDD image (paste from another CarDD image via Paint.NET, saved at Windows' default quality of ~95) produced `score=0.20, concentration=3.0` — essentially indistinguishable from the untouched original at `score=0.20, concentration=3.33`. Testing on a Windows Snipping Tool screenshot of the same image gave `score=0.00, concentration=0.67` — even weaker.

The reason is well-documented: ELA needs a JPEG **quality mismatch** between the paste source and the composite output. Modern tools (iPhone, screenshot utilities, Photoshop defaults, Paint.NET) save at quality 90-95+, which produces near-uniform compression across the whole image and leaves ELA nothing to work with. The signal only fires reliably on legacy low-quality JPEG chains (an image that was saved somewhere at quality 75, then pasted into a target saved at 90) — a narrow but real fraud pattern, mostly from web-scraped stock photos and older editing workflows.

ELA is kept in the stack for three reasons: (1) it's the industry-standard tampering-detection technique so its absence would be surprising, (2) the amplified heatmap image is diagnostically valuable even when the score is low — a human reviewer can visually confirm a suspected paste, and (3) it costs almost nothing to run. But it's weighted at 0.15, not 0.30, to reflect its real strength: the aggregated fraud score doesn't over-rely on a signal that's known to miss modern edits.

This is the kind of tradeoff worth stating out loud rather than papering over: the primary discriminators here are EXIF and pHash. ELA is a supplementary signal, useful when it fires but honestly weak on the modern iPhone-photo threat model.

### End-to-end integration + demo output

The pipeline (`scripts/pipeline_end_to_end.py`) runs all three checks per image after Stage 4's panel clustering and adds a `fraud` block to the per-image JSON. Sample output on a CarDD demo image (`000042.jpg`):

```json
{
  "image": "000042.jpg",
  "instance_count": 7,
  "unique_panel_count": 6,
  "fraud": {
    "fraud_score": 0.525,
    "flagged": true,
    "flag_threshold": 0.5,
    "weights": { "exif": 0.55, "phash": 0.30, "ela": 0.15 },
    "signals": {
      "exif":  { "score": 0.90, "flags": ["NO_EXIF"] },
      "phash": { "score": 0.00, "closest_match": "000028.jpg", "hamming_distance": 18 },
      "ela":   { "score": 0.20, "concentration": 3.33 }
    }
  }
}
```

Running the pipeline against all 5 demo images:

| image | fraud_score | primary trigger |
| :--- | ---: | :--- |
| 000042.jpg | 0.525 (FLAGGED) | EXIF stripped (CarDD research preprocessing) |
| 000044.jpg | 0.525 (FLAGGED) | EXIF stripped |
| 000090.jpg | 0.525 (FLAGGED) | EXIF stripped |
| 000237.jpg | 0.525 (FLAGGED) | EXIF stripped |
| 000550.jpg | 0.525 (FLAGGED) | EXIF stripped |

Every CarDD demo image is correctly flagged — not because the model got lucky, but because in a real insurance context, submitting a public research dataset image *is* fraud. The primary signal (EXIF at weight 0.55) does the heavy lifting; the fact that the 2,816-image reference DB doesn't match these particular files (they're a separate re-processed subset) means pHash correctly contributes zero. That's the aggregation design working as intended: one strong signal is enough to flag, no single point of failure required.

The three-signal architecture is what makes this defensible. An attacker who strips EXIF still trips pHash if they used a known image. An attacker who uses an original photo still trips EXIF if they edited it in Photoshop. And when both fail, ELA still occasionally catches the paste. Different failure modes, aggregated into one number.

### AI-footprint rule — closing the sub-threshold leak

The three-signal design has one empirical failure mode. An AI-generated car damage image (Midjourney, Gemini, Stable Diffusion, etc.) hits:

- **NO_EXIF** → exif contribution = 0.55 × 0.9 = 0.495
- **pHash = 0** (novel content, no reference match) → 0.0
- **ELA = 0** (PNG output has no JPEG compression artifacts to analyze) → 0.0

Aggregate: **0.495** — 0.005 short of the 0.5 flag threshold. The signals individually can't distinguish "AI-generated fake" from "phone photo with EXIF stripped by messaging," but the three-signal *combination* is a distinctive fingerprint that neither of those legitimate cases fully matches.

`src/fraud/aggregate.py` applies a post-sum bump when all three fingerprint conditions co-occur:

```
if NO_EXIF flag present
AND phash_score == 0
AND (ela_score == 0 OR file extension is .png)
→ fraud_score += 0.10 (capped at 1.0)
```

The "OR PNG" clause matters because PNG files can't legitimately produce non-zero ELA (ELA analyzes JPEG compression); without it the rule would only fire on files where ELA happened to score exactly 0.

The rule is a rule, not a fourth weighted signal, because it captures a joint pattern rather than a single independent measurement. Adding it as a post-sum bump keeps the existing weight math and the audit trail transparent — the JSON records the weighted sum, the bump amount, which conditions were met, and the final capped score.

**Empirical validation:** the same 0.495 leak case → after bump = **0.595, FLAGGED**. Confirmed on Gemini-generated multi-photo test claims that were previously slipping through.

**What the rule doesn't catch:** an AI-generated image saved as a JPEG with plausible fake EXIF injected. That's a separate, harder problem — a real production build would want an ML-based AI-image detector alongside this rule, not instead of it. The rule closes a specific empirical leak observed on current-gen consumer AI tools that default to PNG output.

### Vehicle-consistency hard gate — the multi-photo fraud vector

Multi-photo claims introduce a fraud pattern that no per-image signal can catch: two of the photos are real, one is a different-car photo with pre-existing damage lifted from somewhere else. The three per-image signals each see legitimate-looking data; the fraud only emerges at the *claim* level, when you compare photos to each other and notice they're not the same vehicle.

`src/fraud/vehicle_consistency.py` handles this as a **hard gate** — not a weighted signal contributing to the fraud score, but a binary override that rejects the claim outright when it fires:

1. **Whole-car detection.** COCO YOLO (`yolov8s-seg.pt`, classes 2=car / 7=truck) runs on each photo. The largest car bounding box wins. When no car is detected — close-up damage crops, unusual angles — the model falls back to embedding the whole image, and the JSON records a fallback note so downstream reviewers know the similarity is less reliable.
2. **Vehicle re-identification embeddings.** Each car crop passes through the VeRi-776 pretrained ResNet50 (`checkpoints/same_part_detection/model.pth.tar-30` — the same file reused from Stage 4, since the same VeRi checkpoint doubles as a whole-vehicle ReID model). Output is a 2048-dim L2-normalized embedding per photo.
3. **Pairwise cosine similarity.** Full N×N matrix computed across all photos in the claim. If **any** pair drops below the threshold, the gate fires.
4. **Hard-gate action.** `fraud_score` is forced to 1.0 (regardless of the weighted-signal score), `flagged = true`, and the verdict text flips from "FLAGGED for review" to **"REJECTED — different vehicles detected"**. The offending pair and its cosine value are surfaced in the audit block.

**Threshold: 0.80.** Calibrated on the following empirical data:

| Pair | Cosine similarity |
| :--- | ---: |
| Same car, cross-angle (front-quarter ↔ side) | 0.908 |
| Different car (wide shot) vs same car photo A | 0.776 |
| Different car (wide shot) vs same car photo B | 0.856 |

Same-car margin above threshold: **+0.108**. Diff-car margin below (worst case): **−0.024** on the closer pair. Tight — but the gate fires if *any* pair breaks the threshold, so a single below-threshold pair (0.776) is enough to trigger rejection even when the other diff-car pair (0.856) sneaks above.

**Honest calibration limitation.** n=1 same-car cross-angle, n=2 different-car pairs. A production deployment should sweep the threshold on 20+ pairs of each category — same-car same-view, same-car cross-angle (day/night, front/rear), different-car (color-matched, model-matched, and mismatched). The current threshold is a defensible starting point on a small dataset; it is not statistically validated.

**Known limitation: close-up photos degrade the signal.** If one photo in the claim is a close-up damage shot with no full car visible, COCO YOLO won't find a car and the model falls back to embedding the whole image. Similarity in that case is measuring "damage close-up ↔ full car" which is a different distribution than "car ↔ car" and can produce misleadingly low similarity even between photos of the same vehicle. The fallback note in the JSON warns downstream reviewers when this happens; long-term fix is either a separate close-up classifier or a per-photo weighting scheme.

The gate is single-image-safe: claims with fewer than 2 photos short-circuit and return `triggered = false` by definition. Nothing to compare against, nothing to reject.

## Repo structure

```
├── data/                            # (gitignored)
│   ├── cardd/                       # CarDD raw release
│   └── cardd_yolo/                  # YOLO-format labels + image junctions
├── checkpoints/                     # (gitignored)
│   ├── best_full_e30.pt             # Stage 1 checkpoint
│   ├── yolov8n_seg_e50_best.pt      # Stage 2 checkpoint
│   └── same_part_detection/         # Stage 4 embedding (VeRi + CarDD checkpoints)
├── configs/
│   ├── thresholds.json              # Tuned per-class thresholds (ablation)
│   ├── severity_percentiles.json    # Stage 3 dual-percentile calibration
│   ├── cost_rates.json              # Stage 5 base rates + FRED series map
│   ├── cpi_cache.json               # (gitignored) FRED CPI cache, 30-day TTL
│   └── fraud_reference_hashes.json  # Stage 6 pHash reference DB (2816 CarDD hashes)
├── data/
│   └── cardd.yaml                   # YOLO dataset config (tracked)
├── docs/screenshots/                # README overlays
├── notebooks/
│   └── 01_eda.ipynb                 # CarDD EDA (Jun 19)
├── outputs/pipeline_demo/           # (gitignored) Pipeline runs
├── reports/
│   ├── best_full_e30/               # Stage 1 val eval artifacts
│   ├── best_full_e30_test/          # Stage 1 test eval artifacts
│   └── stage4_auroc.png             # Stage 4 ROC curve (AUROC 0.9997)
├── runs/segment/val-2/              # (gitignored) Stage 2 test eval plots
├── scripts/
│   ├── coco_to_yolo_seg.py                 # CarDD COCO polygons → YOLO seg .txt
│   ├── link_yolo_images.py                 # images/ dir junction for YOLO layout
│   ├── train_classifier.py                 # Stage 1 training (local; Colab notebook is authoritative)
│   ├── eval.py                             # Stage 1 val/test eval + artifacts
│   ├── tune_thresholds.py                  # Per-class threshold sweep (ablation)
│   ├── pipeline_end_to_end.py              # Stage 1+2 chained inference
│   ├── compute_severity_percentiles.py     # Stage 3 dual calibration (car + image area)
│   ├── severity_v1.py                      # Stage 3 percentile → severity bucketing
│   ├── train_stage4_veri_kaggle.py         # Stage 4 VeRi-776 pretraining (Kaggle T4)
│   ├── eval_stage4_pairs.py                # Stage 4 AUROC-on-pairs eval
│   ├── cost_v1.py                          # Stage 5 cost estimator + uncertainty band
│   └── build_reference_hashes.py           # Stage 6 pHash reference DB builder
└── src/
    ├── data/cardd_dataset.py        # Dataset, letterbox, CLASSES
    ├── models/damage_classifier.py  # ResNet50 + 6-way sigmoid head
    ├── cost/cpi.py                  # FRED per-class CPI fetch + 3-tier fallback
    └── fraud/                       # Stage 6 fraud detection stack
        ├── exif_check.py            #   metadata anomaly detector
        ├── phash_check.py           #   perceptual hash duplicate detector
        ├── ela.py                   #   error level analysis
        └── aggregate.py             #   weighted aggregation → fraud_score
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

## What's next

Done: Stage 3 severity (v1.3 with aggregate-severity override), Stage 4 panel embedding + duplicate collapse (AUROC 0.9997), Stage 5 cost estimator (v1.3 with per-class FRED inflation + uncertainty bands), Stage 6 fraud head (EXIF + pHash + ELA aggregation + AI-footprint rule + vehicle-consistency hard gate).

- **Production deployment.** FastAPI wrapper mounted with a Gradio frontend, single-process deploy on Hugging Face Spaces free CPU tier. Portfolio-visible endpoint with the full 6-stage pipeline live, plus a `/api/analyze` endpoint for programmatic access.
- **Image quality gate (Stage 0 successor).** Small MobileNet that rejects garbage inputs (blur, non-car, extreme angle) before any of the six stages run. Cheap compute-save and reduces false fraud flags on unreadable images.
- **Crack augmentation.** Blender-rendered synthetic cracks pasted on clean car photos, retrain Stage 1 + Stage 2. Target: crack test F1 ≥ 0.80, crack mask mAP50-95 ≥ 0.30.
- **Stage 4 upgrade path.** Current positive pairs are augmentation-based. If a multi-view CarDD successor becomes available, retrain with real cross-view pairs and re-measure hard-negative AUROC on unseen panels.
- **Stage 6 upgrade path.** Curated stock-photo reference set (Google Images damage stock, Adobe Stock previews) added to the pHash DB. ELA re-evaluated on a controlled dataset with known quality-mismatch tampering to confirm the empirical weakness holds.

## Dataset

**CarDD** — 4,000 images, 8,740 damage instances, 6 classes: scratch (3,595), dent (2,543), crack (898), lamp broken (704), glass shatter (681), tire flat (319). Split 2,816 / 810 / 374 images (train / val / test). Median resolution 1000×667, 38% multi-label. Full EDA is in `notebooks/01_eda.ipynb`.
