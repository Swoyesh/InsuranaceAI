"""Insurance Damage AI — Gradio + FastAPI deployment entry point.

Serves two things from one process:
  - Gradio UI at `/`          — recruiter-visible browser demo
  - FastAPI at `/api/analyze` — JSON endpoint for programmatic clients

Runs the full 6-stage pipeline per uploaded image:
    Stage 1 (classifier) + Stage 2 (segmentation) + Stage 4 (panel clustering)
    + Stage 6 (fraud) via scripts/pipeline_end_to_end.py
    Stage 3 (severity)   via scripts/severity_v1.py
    Stage 5 (cost)       via scripts/cost_v1.py

Each request runs the three scripts as subprocesses on a per-request temp dir.
Not the fastest — models reload per request (~5-10 sec cold) — but keeps the
deployment code tiny and matches how the CLI already works, so nothing new
needs to be tested. Good enough for portfolio demos; can be optimised later
by refactoring the pipeline into an in-process module.

Local run:
    python app.py

Deploy target: Hugging Face Spaces (free CPU tier, 16 GB RAM).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent
PIPELINE_SCRIPT = REPO_ROOT / "scripts" / "pipeline_end_to_end.py"
SEVERITY_SCRIPT = REPO_ROOT / "scripts" / "severity_v1.py"
COST_SCRIPT = REPO_ROOT / "scripts" / "cost_v1.py"

WEB_DIST = REPO_ROOT / "web" / "dist"
OVERLAY_ROOT = REPO_ROOT / "outputs" / "api_runs"
OVERLAY_ROOT.mkdir(parents=True, exist_ok=True)

PYTHON = sys.executable


def _run(cmd: list[str], step_name: str) -> None:
    """Run a subprocess, raise with captured output on failure."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"  # explicitly no GPUs visible (empty string is inconsistent across PyTorch versions on Windows)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{step_name} failed (exit {proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
        )


def run_full_pipeline(image_paths: list[Path], overlay_dir: Path | None = None) -> dict[str, Any]:
    """Run all 6 stages on one OR multiple images.

    Multi-photo mode: Stage 4 clusters detections ACROSS images, so the same
    physical damage photographed from multiple angles collapses to one panel
    and is only priced once by the (panel_group_id, yolo_class) dedup.

    overlay_dir: where per-image overlays are copied for the caller to serve.
    If None, defaults to outputs/gradio_last_run/ (single-slot, cleared each run).

    Returns: {"data": <combined JSON>, "overlay_paths": [<jpg paths>]}.
    """
    if not image_paths:
        raise ValueError("no images provided")

    if overlay_dir is None:
        overlay_dir = REPO_ROOT / "outputs" / "gradio_last_run"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        # Single-slot: clear previous run so stale files don't linger.
        for f in overlay_dir.glob("*_overlay.jpg"):
            f.unlink(missing_ok=True)
    else:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="damage_ai_") as workdir:
        workdir = Path(workdir)
        inputs_dir = workdir / "inputs"
        inputs_dir.mkdir()

        for src in image_paths:
            shutil.copy(src, inputs_dir / src.name)

        combined_json_path = workdir / "combined_instances.json"

        _run(
            [PYTHON, str(PIPELINE_SCRIPT),
             "--image", str(inputs_dir),
             "--out-dir", str(workdir),
             "--combined-output", str(combined_json_path),
             "--device", "cpu"],
            "pipeline_end_to_end (combined stages 1/2/4/6)",
        )

        _run(
            [PYTHON, str(SEVERITY_SCRIPT),
             "--combined-json", str(combined_json_path),
             "--image-dir", str(inputs_dir)],
            "severity_v1 (stage 3, combined)",
        )

        _run(
            [PYTHON, str(COST_SCRIPT),
             "--combined-json", str(combined_json_path)],
            "cost_v1 (stage 5, combined)",
        )

        if not combined_json_path.exists():
            raise FileNotFoundError("combined pipeline output missing")

        with open(combined_json_path) as f:
            result = json.load(f)

        persistent_overlays = []
        for src in image_paths:
            src_overlay = workdir / f"{src.stem}_overlay.jpg"
            if src_overlay.exists():
                dst = overlay_dir / f"{src.stem}_overlay.jpg"
                shutil.copy(src_overlay, dst)
                persistent_overlays.append(str(dst))

    return {"data": result, "overlay_paths": persistent_overlays}


def _format_summary(result: dict) -> str:
    """Detailed audit-style summary with explanation of every number."""
    parts = []
    is_combined = bool(result.get("combined"))

    # --- Overview ------------------------------------------------------------
    n_instances = result.get("instance_count", 0)
    n_panels = result.get("unique_panel_count", n_instances)
    n_merges = len(result.get("panel_merges", []))
    n_images = result.get("image_count", 1)
    parts.append("### Overview")
    overview = [
        f"| Metric | Value |",
        f"| --- | --- |",
    ]
    if is_combined:
        overview.append(f"| Photos in this claim | {n_images} |")
    overview.extend([
        f"| Damage detections (Stage 2) | {n_instances} |",
        f"| Unique panels after Stage 4 merge | {n_panels} |",
        f"| Cross-image / cross-detection merges | {n_merges} |" if is_combined
            else f"| Panels merged by embedding similarity | {n_merges} |",
    ])
    dedup = result.get("stage4_dedup", {})
    if dedup.get("dropped_count"):
        overview.append(
            f"| Duplicates dropped by Stage 4 dedup | {dedup['dropped_count']} "
            f"(same panel, same class → kept highest-confidence) |"
        )
    if result.get("total_estimated_cost_usd") is not None:
        low = result.get("total_cost_low_usd")
        high = result.get("total_cost_high_usd")
        if low is not None and high is not None:
            overview.append(f"| Repair cost range | **\\${low:,.0f} — \\${high:,.0f}** (point estimate \\${result['total_estimated_cost_usd']:,.0f}) |")
        else:
            overview.append(f"| Estimated cost | \\${result['total_estimated_cost_usd']:,.2f} |")
    if "fraud" in result:
        f = result["fraud"]
        if f.get("hard_gate") == "vehicle_consistency":
            verdict = "**REJECTED — different vehicles detected**"
        elif f.get("flagged"):
            verdict = "FLAGGED for review"
        else:
            verdict = "clean"
        worst = f" (worst photo: {f['worst_image']})" if f.get("worst_image") else ""
        overview.append(f"| Fraud verdict | {verdict} (score {f['fraud_score']:.3f}, threshold {f['flag_threshold']}){worst} |")
    parts.append("\n".join(overview))

    # --- Per-panel damage breakdown ------------------------------------------
    instances = result.get("instances", [])
    if instances:
        parts.append("### Damage breakdown (per detection)")
        if is_combined:
            header = "| # | Photo | Class (YOLO) | Class (Stage 1 review) | Severity | Est. cost | Panel | Counted? |"
            sep = "| --- | --- | --- | --- | --- | --- | --- | --- |"
        else:
            header = "| # | Class (YOLO) | Class (Stage 1 review) | Severity | Est. cost | Panel | Counted? |"
            sep = "| --- | --- | --- | --- | --- | --- | --- |"
        rows = [header, sep]
        for i, inst in enumerate(instances):
            yolo_class = inst.get("yolo_class", "?")
            yolo_conf = inst.get("yolo_conf", 0)
            s1_class = inst.get("stage1_class", "?")
            s1_prob = inst.get("stage1_prob", 0)
            sev_current = inst.get("severity", "?")
            sev_original = inst.get("severity_original")
            sev = f"{sev_original} → {sev_current}" if sev_original is not None else sev_current
            cost = inst.get("estimated_cost_usd")
            panel = inst.get("panel_group_id", "?")
            counted = inst.get("counted_in_total", True)
            cost_str = f"\\${cost:,.0f}" if isinstance(cost, (int, float)) else "—"
            if not counted:
                cost_str = f"~~{cost_str}~~"  # strikethrough for dedup-dropped
            agreement = "✓" if yolo_class == s1_class else "✗ disagreement"
            s1_display = f"{s1_class} ({s1_prob:.2f}) {agreement}"
            counted_tag = "yes" if counted else "no (dedup)"
            if is_combined:
                photo = inst.get("source_image", "?")
                rows.append(
                    f"| {i} | {photo} | {yolo_class} ({yolo_conf:.2f}) | {s1_display} | {sev} | {cost_str} | {panel} | {counted_tag} |"
                )
            else:
                rows.append(
                    f"| {i} | {yolo_class} ({yolo_conf:.2f}) | {s1_display} | {sev} | {cost_str} | {panel} | {counted_tag} |"
                )
        parts.append("\n".join(rows))

        # Show dedup detail if anything was dropped
        dedup = result.get("stage4_dedup", {})
        if dedup.get("dropped_count"):
            parts.append("### Why Stage 4 dedup dropped detections")
            dedup_intro = (
                "When Stage 4 clusters multiple detections onto the same panel AND they share "
                "the same YOLO class, they represent the same physical damage detected redundantly "
                "(especially common when the same panel is photographed from multiple angles). "
                "The highest-confidence detection is kept for cost; the rest are marked below."
            )
            parts.append(dedup_intro)
            dedup_rows = ["| Dropped # | Class | Panel | Kept # | Reason |", "| --- | --- | --- | --- | --- |"]
            for d in dedup["dropped"]:
                dedup_rows.append(
                    f"| {d.get('dropped_index')} | {d.get('dropped_class', '?')} | {d.get('panel_group_id', '?')} "
                    f"| {d.get('kept_index')} | {d.get('reason', '?')} |"
                )
            parts.append("\n".join(dedup_rows))

    # --- Aggregate-severity override explanation -----------------------------
    override = result.get("aggregate_severity_override", {})
    if override.get("applied"):
        parts.append("### Why severity was overridden")
        override_intro = (
            "Class-normalized per-instance severities can miss catastrophic damage "
            "that's spread across many medium regions — no single detection crosses "
            "the p95 threshold for its class, but the car as a whole is severely "
            "damaged. The aggregate override fires only when all three gates pass, "
            "so close-ups and noisy single-panel cases don't trigger it."
        )
        parts.append(override_intro)

        gates = override.get("gates_passed", {})
        gate_mark = lambda passed: "✓" if passed else "✗"
        gates_rows = [
            "| Gate | Value | Threshold | Passed |",
            "| --- | --- | --- | --- |",
            f"| Aggregate damaged car fraction | {override.get('aggregate_frac', 0):.3f} "
            f"| > {override.get('area_threshold', 0.15)} | {gate_mark(gates.get('area'))} |",
            f"| Unique panel groups | {override.get('unique_panels', 0)} "
            f"| ≥ {override.get('panel_threshold', 5)} | {gate_mark(gates.get('panels'))} |",
            f"| Mean Stage 1 confidence | {override.get('avg_stage1_conf', 0):.3f} "
            f"| ≥ {override.get('confidence_threshold', 0.6)} | {gate_mark(gates.get('confidence'))} |",
        ]
        parts.append("\n".join(gates_rows))

        promoted = override.get("promoted_indices", [])
        if promoted:
            promoted_lines = ["**Promoted to severity 4:**"]
            for idx in promoted:
                if 0 <= idx < len(instances):
                    inst = instances[idx]
                    sev_orig = inst.get("severity_original", "?")
                    photo_tag = f" in `{inst.get('source_image', '?')}`" if is_combined else ""
                    promoted_lines.append(
                        f"- Detection **#{idx}**{photo_tag}: {inst.get('yolo_class', '?')} "
                        f"on panel {inst.get('panel_group_id', '?')} — severity **{sev_orig} → 4**"
                    )
            promoted_lines.append("")
            promoted_lines.append(
                f"_Rule: {override.get('rule', 'top detection per panel_group promoted to sev 4, capped at 2 per claim')}_"
            )
            parts.append("\n".join(promoted_lines))

    # --- Cost breakdown explanation ------------------------------------------
    if result.get("total_estimated_cost_usd") is not None:
        cost_meta = result.get("cost_meta", {})
        cost_uncertainty = result.get("cost_uncertainty", {})
        parts.append("### Why this cost?")
        explain = [
            f"Repair cost per instance = **base rate × severity multiplier × class inflation × region factor**.",
            f"",
            f"- Region: `{cost_meta.get('region', 'us_average')}` (factor {cost_meta.get('region_factor', 1.0)})",
            f"- Inflation as-of: {cost_meta.get('as_of_date', '?')} → {cost_meta.get('computed_on', 'today')} ({cost_meta.get('years_elapsed', '?')} years)",
        ]
        # Per-class inflation — only show classes actually present in this image
        class_inf = cost_meta.get("class_inflation", {})
        present_classes = {inst.get("yolo_class") for inst in instances if inst.get("yolo_class")}
        relevant_inf = {k: v for k, v in class_inf.items() if k in present_classes}
        if relevant_inf:
            explain.append("- Inflation factors applied (from FRED, only classes present in this image):")
            for cls, info in relevant_inf.items():
                explain.append(
                    f"    - **{cls}**: {info.get('inflation_factor', '?')}× "
                    f"(source: `{info.get('inflation_source', '?')}`, series `{info.get('meta', {}).get('series_id', '?')}`)"
                )
        parts.append("\n".join(explain))

        # Compound-damage multiplier — only shown when it actually fired
        compound = result.get("compound_damage", {})
        mult = compound.get("multiplier", 1.0)
        if mult > 1.0:
            base_total = result.get("base_estimated_cost_usd", 0)
            final_total = result.get("total_estimated_cost_usd", 0)
            severe_ids = compound.get("severe_panel_group_ids", [])
            severe_ids_str = ", ".join(str(i) for i in severe_ids)
            parts.append("### Compound-damage multiplier applied")
            compound_lines = [
                f"Per-instance costs sum to **\\${base_total:,.0f}**, but real body-shop repairs cost more than the sum of parts when severe damage spans multiple panels. Extra work not captured by per-instance rates: paint blend into adjacent panels, frame/structural alignment, ADAS recalibration, hidden-damage supplements after teardown.",
                "",
                f"| Item | Value |",
                f"| --- | --- |",
                f"| Panels with severity-4 damage | {compound.get('severe_panel_group_count', 0)} (panel groups: {severe_ids_str}) |",
                f"| Multiplier applied | ×{mult} |",
                f"| Rule | {compound.get('rule', '?')} |",
                f"| Base total (sum of per-instance costs) | \\${base_total:,.0f} |",
                f"| **Adjusted total** | **\\${final_total:,.0f}** |",
                "",
                "_Multiplier magnitudes (×1.2, ×1.5) are conservative gut estimates; real-world compound multipliers for catastrophic multi-panel damage can go higher. See README operating envelope for known limits._",
            ]
            parts.append("\n".join(compound_lines))

        # Uncertainty breakdown
        if cost_uncertainty:
            k = cost_uncertainty.get("k_final", 0)
            terms = cost_uncertainty.get("terms", {})
            parts.append("### Why this cost range?")
            uncertainty = [
                f"Cost band width uses confidence factor **k = {k:.3f}** (capped at 0.40), applied as ±k × total.",
                f"",
                f"k breakdown (each term contributes to the ±band width):",
                f"- baseline: {terms.get('baseline', '?')}",
                f"- image_area denominator fraction: {terms.get('image_area_fraction', '?')} → +{terms.get('image_area_fraction', 0) * 0.15:.3f}",
                f"- Stage 1 uncertainty (1 − avg prob): {terms.get('avg_stage1_uncertainty', '?')} → +{terms.get('avg_stage1_uncertainty', 0) * 0.10:.3f}",
                f"- YOLO / Stage 1 disagreement rate: {terms.get('yolo_stage1_disagreement_rate', '?')} → +{terms.get('yolo_stage1_disagreement_rate', 0) * 0.10:.3f}",
                f"- Non-live FRED inflation rate: {terms.get('non_fred_live_inflation_rate', '?')} → +{terms.get('non_fred_live_inflation_rate', 0) * 0.05:.3f}",
            ]
            parts.append("\n".join(uncertainty))

    # --- Panel merges explanation --------------------------------------------
    merges = result.get("panel_merges", [])
    if merges:
        parts.append("### Why Stage 4 merged detections")
        merge_lines = [
            "The panel-embedding model collapsed overlapping YOLO detections into single panels when their cosine similarity exceeded 0.85.",
            "",
            "| Kept | Merged into it | Cosine similarity |",
            "| --- | --- | --- |",
        ]
        for m in merges:
            merge_lines.append(
                f"| detection {m.get('kept_index', '?')} ({m.get('kept_class', '?')}) "
                f"| detection {m.get('merged_index', '?')} ({m.get('merged_class', '?')}) "
                f"| {m.get('cosine_sim', '?')} |"
            )
        parts.append("\n".join(merge_lines))

    # --- Vehicle consistency (multi-photo hard gate) -------------------------
    vc = result.get("vehicle_consistency")
    if vc and vc.get("image_count", 0) >= 2:
        parts.append("### Vehicle consistency check")
        if vc.get("error"):
            parts.append(f"_Check skipped — error: {vc['error']}_")
        else:
            names = vc.get("image_names", [])
            matrix = vc.get("pairwise_similarity", [])
            triggered = vc.get("triggered", False)
            threshold = vc.get("threshold", 0.55)
            min_sim = vc.get("min_similarity", 1.0)

            intro_parts = [
                "Pairwise cosine similarity between whole-car crops from each photo, "
                f"embedded with the VeRi-776 pretrained ReID model. Threshold: **{threshold}**. "
                f"Minimum pairwise similarity in this claim: **{min_sim:.3f}**."
            ]
            if triggered:
                op = vc.get("offending_pair", {})
                intro_parts.append(
                    f"**Verdict: {vc.get('verdict', 'different vehicles detected')}** "
                    f"(offending pair: `{op.get('image_a_name', '?')}` vs `{op.get('image_b_name', '?')}` "
                    f"at cosine {op.get('cosine_similarity', '?')}). Fraud score forced to 1.0 — claim rejected."
                )
            else:
                intro_parts.append(f"_{vc.get('verdict', 'all photos consistent')}._")
            parts.append(" ".join(intro_parts))

            if matrix and names:
                header = "| | " + " | ".join(f"`{n}`" for n in names) + " |"
                sep = "| --- |" + " --- |" * len(names)
                rows = [header, sep]
                for i, name in enumerate(names):
                    cells = []
                    for j in range(len(names)):
                        val = matrix[i][j] if i < len(matrix) and j < len(matrix[i]) else None
                        if val is None:
                            cells.append("—")
                        elif i == j:
                            cells.append("—")
                        elif val < threshold:
                            cells.append(f"**{val:.3f}** ✗")
                        else:
                            cells.append(f"{val:.3f}")
                    rows.append(f"| `{name}` | " + " | ".join(cells) + " |")
                parts.append("\n".join(rows))

            car_flags = vc.get("car_detected", [])
            missing = [names[i] for i, ok in enumerate(car_flags) if not ok and i < len(names)]
            if missing:
                parts.append(
                    "_Note: no COCO car/truck detected in "
                    + ", ".join(f"`{n}`" for n in missing)
                    + " — embedded whole-image as fallback, similarity may be less reliable._"
                )

    # --- Fraud analysis ------------------------------------------------------
    if "fraud" in result:
        f = result["fraud"]
        sigs = f.get("signals", {})
        weights = f.get("weights", {"exif": 0.55, "phash": 0.30, "ela": 0.15})
        parts.append("### Why this fraud score?")
        fraud_intro = (
            f"Three orthogonal signals weighted into a single score. "
            f"Threshold to flag: **{f.get('flag_threshold', 0.5)}**. "
            f"Aggregate this image: **{f.get('fraud_score', 0)}**."
        )
        parts.append(fraud_intro)

        fraud_rows = [
            "| Signal | Weight | Raw score | Contribution | Evidence |",
            "| --- | --- | --- | --- | --- |",
        ]
        exif = sigs.get("exif", {})
        exif_score = exif.get("score", 0)
        exif_evidence = ", ".join(exif.get("flags", [])) or "no anomalies"
        fraud_rows.append(
            f"| EXIF metadata | {weights['exif']} | {exif_score} | {weights['exif'] * exif_score:.3f} | {exif_evidence} |"
        )

        phash = sigs.get("phash", {})
        phash_score = phash.get("score", 0)
        phash_evidence = (
            f"closest match `{phash.get('closest_match', '?')}` at Hamming distance "
            f"{phash.get('hamming_distance', '?')}/64 (search over {phash.get('reference_size', '?')} references)"
        )
        fraud_rows.append(
            f"| pHash reference match | {weights['phash']} | {phash_score} | {weights['phash'] * phash_score:.3f} | {phash_evidence} |"
        )

        ela = sigs.get("ela", {})
        ela_score = ela.get("score", 0)
        ela_evidence = f"concentration = {ela.get('concentration', '?')} (p95 − p50 of ELA map)"
        fraud_rows.append(
            f"| ELA compression forensics | {weights['ela']} | {ela_score} | {weights['ela'] * ela_score:.3f} | {ela_evidence} |"
        )
        parts.append("\n".join(fraud_rows))

        ai_fp = f.get("ai_footprint", {})
        if ai_fp.get("triggered") and not f.get("hard_gate"):
            parts.append("### AI-footprint rule fired")
            weighted_sum = (
                weights["exif"] * exif_score
                + weights["phash"] * phash_score
                + weights["ela"] * ela_score
            )
            bump = ai_fp.get("bump", 0.0)
            final = f.get("fraud_score", weighted_sum + bump)
            parts.append(
                "Post-sum bump for the AI-generation fingerprint pattern — images with "
                "no camera metadata, no reference-DB match, and no usable ELA signal "
                "(either clean or PNG). Individually each signal stays below the flag "
                "threshold; together they're a strong tell for generated imagery."
            )
            conds = ai_fp.get("conditions_met", {})
            cond_rows = [
                "| Condition | Met |",
                "| --- | --- |",
                f"| NO_EXIF flag present | {'✓' if conds.get('no_exif') else '✗'} |",
                f"| pHash score = 0 | {'✓' if conds.get('phash_zero') else '✗'} |",
                f"| ELA = 0 OR file is PNG (`{ai_fp.get('file_extension', '?')}`) | {'✓' if conds.get('ela_zero_or_png') else '✗'} |",
            ]
            parts.append("\n".join(cond_rows))
            math_rows = [
                "| | Value |",
                "| --- | --- |",
                f"| Weighted sum (EXIF + pHash + ELA) | {weighted_sum:.3f} |",
                f"| AI-footprint bump | +{bump:.3f} |",
                f"| **Final fraud score** | **{final:.3f}** |",
            ]
            parts.append("\n".join(math_rows))
            parts.append(f"_Rule: {ai_fp.get('rule', '?')}_")

    return "\n\n".join(parts)


# --- Gradio side --------------------------------------------------------------

def analyze_for_gradio(files):
    """Gradio callback. Receives a list of file objects (multi-photo), returns UI outputs."""
    if not files:
        return [], "Upload one or more photos to begin.", "{}"

    # Normalise input to a list of file paths — gr.File(file_count='multiple') returns a list.
    if not isinstance(files, list):
        files = [files]

    staged_paths = []
    for i, f in enumerate(files):
        src_path = f.name if hasattr(f, "name") else f  # gr.File yields temp-file objects with .name
        src = Path(src_path)
        suffix = src.suffix.lower() or ".jpg"
        # Give each upload a stable stem so overlays and JSON references match
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False, prefix=f"upload{i:02d}_") as tmp:
            tmp_path = Path(tmp.name)
        # Re-encode to JPEG for consistency (Gradio may hand us HEIC etc.)
        try:
            img = Image.open(src).convert("RGB")
            img.save(tmp_path, "JPEG")
        except Exception:
            shutil.copy(src, tmp_path)
        staged_paths.append(tmp_path)

    try:
        result = run_full_pipeline(staged_paths)
    except Exception as e:
        return [], f"❌ Pipeline failed:\n\n```\n{e}\n```", "{}"
    finally:
        for p in staged_paths:
            p.unlink(missing_ok=True)

    overlays = result["overlay_paths"]
    summary = _format_summary(result["data"])
    raw_json = json.dumps(result["data"], indent=2, default=str)
    return overlays, summary, raw_json


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --chassis: #F4F6F9;
    --panel: #FFFFFF;
    --panel-2: #F5F7FA;
    --edge: #DDE2EA;
    --edge-2: #B9C2CC;
    --ink-100: #0F1520;
    --ink-300: #3A4553;
    --ink-500: #5F6B78;
    --ink-700: #8A97A5;
    --sig-cyan: #0891B2;
    --sig-red: #DC2626;
    --sig-amber: #D97706;
    --sig-green: #059669;
}

html, body, gradio-app, .gradio-container, .app, main {
    background: var(--chassis) !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
    color: var(--ink-100) !important;
}

.gradio-container, gradio-app > div, gradio-app main {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 0 24px !important;
}

/* Nuke Gradio's default block frame everywhere except where we want it */
.gradio-container .block, .gradio-container .form,
.gradio-container [class*="block-"], .gradio-container [class*="form-"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

/* Header */
#header-block {
    text-align: center;
    padding: 72px 24px 40px 24px;
    background: transparent;
}
#header-block .chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    border-radius: 999px;
    border: 1px solid var(--edge);
    background: var(--panel);
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    letter-spacing: 0.06em;
    color: var(--ink-300);
    margin-bottom: 28px;
}
#header-block .led {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 999px;
    background: var(--sig-cyan);
    box-shadow: 0 0 8px rgba(8,145,178,0.55);
    animation: pulse 1.1s ease-in-out infinite;
}
@keyframes pulse {
    0%,100% { transform: scale(1); opacity: 1; }
    50%     { transform: scale(1.25); opacity: 0.75; }
}
#header-block h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: clamp(48px, 7vw, 88px) !important;
    font-weight: 300 !important;
    line-height: 1 !important;
    letter-spacing: -0.025em !important;
    color: var(--ink-100) !important;
    margin: 0 !important;
}
#header-block h1 .accent {
    color: var(--sig-cyan);
    display: block;
}
#header-block p {
    max-width: 560px;
    margin: 28px auto 0 auto !important;
    font-size: 15.5px !important;
    line-height: 1.7 !important;
    color: var(--ink-300) !important;
}
#stages-ribbon {
    margin-top: 56px;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
#stages-ribbon .sr-label {
    display: inline-flex;
    align-items: center;
    gap: 12px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.28em;
    text-transform: uppercase;
    color: var(--ink-500);
    margin-bottom: 12px;
    width: 100%;
    justify-content: center;
}
#stages-ribbon .sr-label::before,
#stages-ribbon .sr-label::after {
    content: "";
    display: inline-block;
    width: 32px;
    height: 1px;
    background: var(--edge);
}
#stages-ribbon .stage {
    display: inline-flex;
    align-items: baseline;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--ink-300);
}
#stages-ribbon .stage .id {
    color: var(--sig-cyan);
    font-variant-numeric: tabular-nums;
}
#stages-ribbon .dot {
    color: var(--ink-700);
    margin: 0 4px;
}

/* Rule under header */
#rule {
    position: relative;
    height: 1px;
    background: var(--edge);
    margin: 40px 0 32px 0;
}
#rule::before, #rule::after {
    content: "";
    position: absolute;
    top: -3px;
    width: 1px;
    height: 7px;
    background: var(--edge-2);
}
#rule::before { left: 0; }
#rule::after  { right: 0; }

/* Main panel wrap */
#main-panel {
    background: transparent;
    padding: 0;
}

/* Section labels — quiet eyebrow */
.section-label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.24em !important;
    color: var(--ink-500) !important;
    margin-bottom: 10px !important;
}

/* File upload — panel style */
.gradio-container .file-preview,
.gradio-container [data-testid="file"] {
    background: var(--panel) !important;
    border: 1px solid var(--edge) !important;
    border-radius: 4px !important;
    box-shadow: 0 1px 2px rgba(15,21,32,0.04);
}

/* Buttons — dark ink pill with cyan hover */
#analyse-btn, #analyse-btn button {
    background: var(--ink-100) !important;
    color: var(--panel) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 500 !important;
    font-size: 11px !important;
    letter-spacing: 0.28em !important;
    text-transform: uppercase;
    padding: 14px 24px !important;
    border-radius: 4px !important;
    border: none !important;
    box-shadow: none !important;
    transition: background 0.2s !important;
    width: 100%;
}
#analyse-btn:hover, #analyse-btn button:hover {
    background: var(--sig-cyan) !important;
    transform: none;
}

/* Gallery — panel look */
.gradio-container .gallery,
.gradio-container [data-testid="gallery"] {
    background: var(--panel) !important;
    border: 1px solid var(--edge) !important;
    border-radius: 4px !important;
}

/* Summary panel — the analysis-results Markdown, styled to look like React sections */
#summary-panel {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    min-height: 200px;
    box-shadow: none !important;
}
#summary-panel > .prose,
#summary-panel > * {
    background: transparent !important;
    padding: 0 !important;
}

/* Turn every H3 into a React-style section marker + card top */
#summary-panel h3 {
    display: block !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.24em !important;
    text-transform: uppercase !important;
    color: var(--ink-500) !important;
    margin: 40px 0 12px 0 !important;
    padding-top: 24px !important;
    border-top: 1px solid var(--edge) !important;
    position: relative;
}
#summary-panel h3::before {
    content: "§";
    color: var(--sig-cyan);
    margin-right: 8px;
    font-weight: 600;
}
#summary-panel h3:first-child { border-top: none !important; padding-top: 0 !important; margin-top: 0 !important; }
#summary-panel h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    color: var(--ink-100) !important;
    margin: 20px 0 8px 0 !important;
}
#summary-panel p, #summary-panel li {
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
    color: var(--ink-300) !important;
}
#summary-panel strong {
    color: var(--ink-100) !important;
    font-weight: 600 !important;
}
#summary-panel code {
    background: var(--panel-2) !important;
    border: 1px solid var(--edge);
    padding: 1px 6px;
    border-radius: 3px;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    color: var(--sig-cyan) !important;
}
#summary-panel table {
    border-collapse: collapse;
    margin: 12px 0 20px 0;
    width: 100%;
    font-size: 13px;
    background: var(--panel) !important;
    border: 1px solid var(--edge);
    border-radius: 4px;
    overflow: hidden;
    box-shadow: 0 1px 2px rgba(15,21,32,0.04);
}
#summary-panel table th {
    background: var(--panel-2) !important;
    color: var(--ink-500) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    padding: 10px 14px !important;
    text-align: left;
    border-bottom: 1px solid var(--edge) !important;
}
#summary-panel table td {
    padding: 10px 14px !important;
    border-bottom: 1px solid var(--edge) !important;
    color: var(--ink-100) !important;
    background: var(--panel) !important;
    font-variant-numeric: tabular-nums;
}
#summary-panel table tr:last-child td { border-bottom: none !important; }

/* Accordion (JSON drawer) */
.gradio-container .accordion, .gradio-container [class*="accordion"] {
    background: var(--panel) !important;
    border: 1px solid var(--edge) !important;
    border-radius: 4px !important;
}

/* Code block */
.gradio-container [class*="code"] pre {
    background: var(--panel-2) !important;
    border: 1px solid var(--edge) !important;
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11.5px !important;
    color: var(--ink-100) !important;
}

/* Footer */
.footer-note {
    text-align: center;
    color: var(--ink-500);
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    padding-top: 32px;
    border-top: 1px solid var(--edge);
    margin-top: 48px;
    padding-bottom: 32px;
}

/* Hide default Gradio labels that clutter the look */
.gradio-container label > span:first-child {
    color: var(--ink-500) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.16em !important;
    text-transform: uppercase;
    font-weight: 500 !important;
}
"""


HEADER_HTML = """
<div id="header-block">
    <div class="chip"><span class="led"></span> Diagnostic instrument</div>
    <h1>See the damage.<span class="accent">Cost the claim.</span></h1>
    <p>Upload a photo of a damaged car and get a full claim in under a minute — segmentation, damage type, severity, deduplicated panels, repair cost with an uncertainty band, and a fraud audit. Every number is traceable back to the pixels.</p>
    <div id="stages-ribbon">
        <div class="sr-label">Pipeline · six stages</div>
        <span class="stage"><span class="id">S1</span>Classify</span><span class="dot">·</span>
        <span class="stage"><span class="id">S2</span>Segment</span><span class="dot">·</span>
        <span class="stage"><span class="id">S3</span>Severity</span><span class="dot">·</span>
        <span class="stage"><span class="id">S4</span>Merge</span><span class="dot">·</span>
        <span class="stage"><span class="id">S5</span>Cost</span><span class="dot">·</span>
        <span class="stage"><span class="id">S6</span>Fraud</span>
    </div>
</div>
<div id="rule"></div>
"""


_theme = gr.themes.Base(
    primary_hue=gr.themes.colors.cyan,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#F4F6F9",
    body_text_color="#0F1520",
    background_fill_primary="#FFFFFF",
    background_fill_secondary="#F5F7FA",
    border_color_primary="#DDE2EA",
    block_background_fill="#FFFFFF",
    block_border_width="1px",
    block_border_color="#DDE2EA",
    block_radius="4px",
    block_shadow="0 1px 2px rgba(15,21,32,0.04)",
    block_label_background_fill="transparent",
    block_label_text_color="#5F6B78",
    block_label_text_size="10px",
    block_label_text_weight="500",
    button_primary_background_fill="#0F1520",
    button_primary_background_fill_hover="#0891B2",
    button_primary_text_color="#FFFFFF",
    button_primary_border_color="#0F1520",
    button_large_radius="4px",
    button_large_padding="14px 24px",
    input_background_fill="#FFFFFF",
    input_border_color="#DDE2EA",
)

_FONT_LINKS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
"""

with gr.Blocks(title="Insurance Damage AI", theme=_theme, css=CUSTOM_CSS) as demo:
    gr.HTML(_FONT_LINKS)
    gr.HTML(HEADER_HTML)

    with gr.Column(elem_id="main-panel"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                gr.Markdown("§ 00 · Intake", elem_classes=["section-label"])
                input_files = gr.File(
                    label="Upload one or more photos of the same car",
                    file_count="multiple",
                    file_types=["image"],
                    height=200,
                )
                run_btn = gr.Button(
                    "Run diagnostic →",
                    variant="primary",
                    elem_id="analyse-btn",
                )

            with gr.Column(scale=1):
                gr.Markdown("§ 01 · Evidence overlays", elem_classes=["section-label"])
                output_overlay = gr.Gallery(
                    label="Segmentation + panel merges rendered on each photo",
                    columns=2,
                    height=380,
                    object_fit="contain",
                    preview=True,
                )

        gr.Markdown("§ 02 · Findings", elem_classes=["section-label"])
        output_summary = gr.Markdown(
            value="Upload a car photo and click **Run diagnostic** to see the analysis here.",
            elem_id="summary-panel",
        )

        with gr.Accordion("§ 03 · Raw transcript — pipeline JSON", open=False):
            output_json = gr.Code(language="json", label="", lines=20)

        gr.HTML(
            '<div class="footer-note">'
            'Six-stage pipeline · CarDD-trained · Fraud head EXIF + pHash + ELA'
            '</div>'
        )

    run_btn.click(
        fn=analyze_for_gradio,
        inputs=input_files,
        outputs=[output_overlay, output_summary, output_json],
        api_name="analyze",
    )


# --- FastAPI side -------------------------------------------------------------

app = FastAPI(
    title="Insurance Damage AI",
    description="6-stage CV pipeline with fraud detection. See / for the Gradio demo.",
    version="1.0",
)

# CORS so the React frontend (hosted on Vercel) can call this backend.
# Wildcard is fine here — endpoint is public read/write on a demo.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/analyze")
async def api_analyze(images: list[UploadFile] = File(...)):
    """Programmatic endpoint. POST image files (form field name 'images'),
    returns {"data": <pipeline JSON>, "overlays": [<url>...]} with overlays served
    from /overlays/<request_id>/."""
    request_id = uuid.uuid4().hex[:12]
    overlay_dir = OVERLAY_ROOT / request_id

    staged = []
    try:
        for i, uf in enumerate(images):
            suffix = Path(uf.filename or f"upload{i}.jpg").suffix or ".jpg"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False, prefix=f"upload{i:02d}_") as tmp:
                tmp_path = Path(tmp.name)
                tmp_path.write_bytes(await uf.read())
            staged.append(tmp_path)
        result = run_full_pipeline(staged, overlay_dir=overlay_dir)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in staged:
            p.unlink(missing_ok=True)

    overlay_urls = [
        f"/overlays/{request_id}/{Path(p).name}"
        for p in result["overlay_paths"]
    ]
    return {"data": result["data"], "overlays": overlay_urls}


# Static routes — order matters, mount specific paths before catch-all "/".
app.mount("/overlays", StaticFiles(directory=OVERLAY_ROOT), name="overlays")

# React frontend at "/" when built; Gradio moves to "/gradio". If dist not built
# yet, Gradio stays at "/" so the fallback keeps working during development.
if WEB_DIST.exists():
    app = gr.mount_gradio_app(app, demo, path="/gradio")
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
else:
    app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
