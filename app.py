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
from pathlib import Path
from typing import Any

import gradio as gr
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent
PIPELINE_SCRIPT = REPO_ROOT / "scripts" / "pipeline_end_to_end.py"
SEVERITY_SCRIPT = REPO_ROOT / "scripts" / "severity_v1.py"
COST_SCRIPT = REPO_ROOT / "scripts" / "cost_v1.py"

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


def run_full_pipeline(image_paths: list[Path]) -> dict[str, Any]:
    """Run all 6 stages on one OR multiple images.

    Multi-photo mode: Stage 4 clusters detections ACROSS images, so the same
    physical damage photographed from multiple angles collapses to one panel
    and is only priced once by the (panel_group_id, yolo_class) dedup.

    Returns: {"data": <combined JSON>, "overlay_paths": [<jpg paths>]}.
    """
    if not image_paths:
        raise ValueError("no images provided")

    with tempfile.TemporaryDirectory(prefix="damage_ai_") as workdir:
        workdir = Path(workdir)
        inputs_dir = workdir / "inputs"
        inputs_dir.mkdir()

        for src in image_paths:
            shutil.copy(src, inputs_dir / src.name)

        combined_json_path = workdir / "combined_instances.json"

        # Stages 1, 2, 4, 6 in combined mode (per-image overlays + one combined JSON)
        _run(
            [PYTHON, str(PIPELINE_SCRIPT),
             "--image", str(inputs_dir),
             "--out-dir", str(workdir),
             "--combined-output", str(combined_json_path),
             "--device", "cpu"],
            "pipeline_end_to_end (combined stages 1/2/4/6)",
        )

        # Stage 3 severity — combined mode caches car area per source image
        _run(
            [PYTHON, str(SEVERITY_SCRIPT),
             "--combined-json", str(combined_json_path),
             "--image-dir", str(inputs_dir)],
            "severity_v1 (stage 3, combined)",
        )

        # Stage 5 cost — dedup by (panel, class) now spans images
        _run(
            [PYTHON, str(COST_SCRIPT),
             "--combined-json", str(combined_json_path)],
            "cost_v1 (stage 5, combined)",
        )

        if not combined_json_path.exists():
            raise FileNotFoundError("combined pipeline output missing")

        with open(combined_json_path) as f:
            result = json.load(f)

        # Copy per-image overlays out of the tempdir so Gradio can display them
        persistent_overlays = []
        overlay_root = REPO_ROOT / "outputs" / "gradio_last_run"
        overlay_root.mkdir(parents=True, exist_ok=True)
        # Clear previous run so stale files don't linger
        for f in overlay_root.glob("*_overlay.jpg"):
            f.unlink(missing_ok=True)
        for src in image_paths:
            src_overlay = workdir / f"{src.stem}_overlay.jpg"
            if src_overlay.exists():
                dst = overlay_root / f"{src.stem}_overlay.jpg"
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
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
#header-block {
    text-align: center;
    padding: 32px 24px 16px 24px;
    background: linear-gradient(135deg, #1e3a5f 0%, #2c5282 100%);
    color: white;
    border-radius: 16px 16px 0 0;
    margin-bottom: 0 !important;
}
#header-block h1 {
    color: white !important;
    font-size: 2.3em !important;
    font-weight: 700 !important;
    margin: 0 0 8px 0 !important;
    letter-spacing: -0.02em !important;
}
#header-block p {
    color: rgba(255,255,255,0.85) !important;
    font-size: 1.05em !important;
    margin: 0 !important;
    max-width: 750px;
    margin: 0 auto !important;
    line-height: 1.5;
}
#stages-badge {
    display: inline-flex;
    gap: 8px;
    margin-top: 16px;
    flex-wrap: wrap;
    justify-content: center;
}
#stages-badge span {
    background: rgba(255,255,255,0.15);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.85em;
    color: white;
    border: 1px solid rgba(255,255,255,0.2);
}
#main-panel {
    background: white;
    border-radius: 0 0 16px 16px;
    padding: 24px;
    box-shadow: 0 2px 20px rgba(0,0,0,0.05);
}
.section-label {
    font-size: 0.75em !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748b !important;
    margin-bottom: 8px !important;
}
#analyse-btn {
    background: linear-gradient(135deg, #2c5282 0%, #1e3a5f 100%) !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 14px 32px !important;
    font-size: 1.05em !important;
    border-radius: 10px !important;
    border: none !important;
    box-shadow: 0 4px 12px rgba(44,82,130,0.25) !important;
    transition: all 0.2s !important;
}
#analyse-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(44,82,130,0.35) !important;
}
#summary-panel {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 20px;
    min-height: 200px;
}
#summary-panel p, #summary-panel li {
    line-height: 1.7 !important;
    color: #1e293b !important;
}
#summary-panel strong {
    color: #0f172a !important;
    font-weight: 600 !important;
}
.footer-note {
    text-align: center;
    color: #64748b;
    font-size: 0.85em;
    padding-top: 24px;
    border-top: 1px solid #e2e8f0;
    margin-top: 24px;
}
"""


HEADER_HTML = """
<div id="header-block">
    <h1>Insurance Damage AI</h1>
    <p>Upload one or more photos of a damaged car (multiple angles of the same claim are welcome). A 6-stage CV pipeline segments the damage, cross-validates the damage type, buckets severity, estimates repair cost with an uncertainty band, collapses duplicate detections across photos, and checks the images for fraud signals.</p>
    <div id="stages-badge">
        <span>Damage classifier</span>
        <span>Instance segmentation</span>
        <span>Severity bucketing</span>
        <span>Panel embedding (cross-photo)</span>
        <span>Cost estimator</span>
        <span>Fraud head</span>
    </div>
</div>
"""


with gr.Blocks(title="Insurance Damage AI") as demo:
    # Inject CSS as an HTML <style> block — works regardless of Gradio version
    # or whether we call launch() vs mount into FastAPI.
    gr.HTML(f"<style>{CUSTOM_CSS}</style>")
    gr.HTML(HEADER_HTML)

    with gr.Column(elem_id="main-panel"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                gr.Markdown("**Input**", elem_classes=["section-label"])
                input_files = gr.File(
                    label="Upload one or more photos (multi-angle of the same claim)",
                    file_count="multiple",
                    file_types=["image"],
                    height=200,
                )
                run_btn = gr.Button(
                    "Run full pipeline →",
                    variant="primary",
                    elem_id="analyse-btn",
                )

            with gr.Column(scale=1):
                gr.Markdown("**Damage overlays (per photo)**", elem_classes=["section-label"])
                output_overlay = gr.Gallery(
                    label="Stages 1 + 2 + 4 output",
                    columns=2,
                    height=380,
                    object_fit="contain",
                    preview=True,
                )

        gr.Markdown("**Analysis results**", elem_classes=["section-label"])
        output_summary = gr.Markdown(
            value="Upload an image and click **Run full pipeline** to see results here.",
            elem_id="summary-panel",
        )

        with gr.Accordion("View full pipeline JSON", open=False):
            output_json = gr.Code(language="json", label="", lines=20)

        gr.HTML(
            '<div class="footer-note">'
            '6-stage pipeline · CarDD-trained models · Fraud detection via EXIF + perceptual hashing + ELA'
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


@app.post("/api/analyze")
async def api_analyze(images: list[UploadFile] = File(...)):
    """Programmatic endpoint. POST one or more image files (form field name 'images'),
    get the combined multi-photo pipeline JSON back."""
    staged = []
    try:
        for i, uf in enumerate(images):
            suffix = Path(uf.filename or f"upload{i}.jpg").suffix or ".jpg"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False, prefix=f"upload{i:02d}_") as tmp:
                tmp_path = Path(tmp.name)
                tmp_path.write_bytes(await uf.read())
            staged.append(tmp_path)
        result = run_full_pipeline(staged)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in staged:
            p.unlink(missing_ok=True)
    return result["data"]


# Mount Gradio at "/" so a single-process deploy serves both the UI and the API.
app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
