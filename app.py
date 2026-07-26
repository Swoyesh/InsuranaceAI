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


def run_full_pipeline(image_path: Path) -> dict[str, Any]:
    """Run all 6 stages on one image. Returns dict with pipeline JSON + overlay path."""
    with tempfile.TemporaryDirectory(prefix="damage_ai_") as workdir:
        workdir = Path(workdir)
        inputs_dir = workdir / "inputs"
        inputs_dir.mkdir()

        # Stage the input where the pipeline expects to find images
        local_image = inputs_dir / image_path.name
        shutil.copy(image_path, local_image)

        # Stages 1, 2, 4, 6 (also writes overlay)
        _run(
            [PYTHON, str(PIPELINE_SCRIPT),
             "--image", str(inputs_dir),
             "--out-dir", str(workdir),
             "--device", "cpu"],
            "pipeline_end_to_end (stages 1/2/4/6)",
        )

        # Stage 3 severity — needs image-dir pointer alongside json-dir
        _run(
            [PYTHON, str(SEVERITY_SCRIPT),
             "--json-dir", str(workdir),
             "--image-dir", str(inputs_dir)],
            "severity_v1 (stage 3)",
        )

        # Stage 5 cost
        _run(
            [PYTHON, str(COST_SCRIPT),
             "--json-dir", str(workdir)],
            "cost_v1 (stage 5)",
        )

        # Collect result — the pipeline names JSONs <stem>_instances.json
        stem = image_path.stem
        json_path = workdir / f"{stem}_instances.json"
        overlay_path = workdir / f"{stem}_overlay.jpg"
        if not json_path.exists():
            raise FileNotFoundError(f"expected pipeline output missing: {json_path.name}")

        with open(json_path) as f:
            result = json.load(f)

        # Copy overlay out of the tempdir so caller can display it after cleanup
        persistent_overlay = None
        if overlay_path.exists():
            persistent_overlay = REPO_ROOT / "outputs" / "gradio_last_overlay.jpg"
            persistent_overlay.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(overlay_path, persistent_overlay)

    return {"data": result, "overlay_path": str(persistent_overlay) if persistent_overlay else None}


def _format_summary(result: dict) -> str:
    """Detailed audit-style summary with explanation of every number."""
    parts = []

    # --- Overview ------------------------------------------------------------
    n_instances = result.get("instance_count", 0)
    n_panels = result.get("unique_panel_count", n_instances)
    n_merges = len(result.get("panel_merges", []))
    parts.append("### Overview")
    overview = [
        f"| Metric | Value |",
        f"| --- | --- |",
        f"| Damage detections (Stage 2) | {n_instances} |",
        f"| Unique panels after Stage 4 merge | {n_panels} |",
        f"| Panels merged by embedding similarity | {n_merges} |",
    ]
    if result.get("total_estimated_cost_usd") is not None:
        low = result.get("total_cost_low_usd")
        high = result.get("total_cost_high_usd")
        if low is not None and high is not None:
            overview.append(f"| Repair cost range | **\\${low:,.0f} — \\${high:,.0f}** (point estimate \\${result['total_estimated_cost_usd']:,.0f}) |")
        else:
            overview.append(f"| Estimated cost | \\${result['total_estimated_cost_usd']:,.2f} |")
    if "fraud" in result:
        f = result["fraud"]
        verdict = "FLAGGED for review" if f.get("flagged") else "clean"
        overview.append(f"| Fraud verdict | {verdict} (score {f['fraud_score']:.3f}, threshold {f['flag_threshold']}) |")
    parts.append("\n".join(overview))

    # --- Per-panel damage breakdown ------------------------------------------
    instances = result.get("instances", [])
    if instances:
        parts.append("### Damage breakdown (per detection)")
        rows = [
            "| # | Class (YOLO) | Class (Stage 1 review) | Severity | Est. cost | Panel |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for i, inst in enumerate(instances):
            yolo_class = inst.get("yolo_class", "?")
            yolo_conf = inst.get("yolo_conf", 0)
            s1_class = inst.get("stage1_class", "?")
            s1_prob = inst.get("stage1_prob", 0)
            sev = inst.get("severity", "?")
            cost = inst.get("estimated_cost_usd")
            panel = inst.get("panel_group_id", "?")
            cost_str = f"\\${cost:,.0f}" if isinstance(cost, (int, float)) else "—"
            agreement = "✓" if yolo_class == s1_class else "✗ disagreement"
            s1_display = f"{s1_class} ({s1_prob:.2f}) {agreement}"
            rows.append(
                f"| {i} | {yolo_class} ({yolo_conf:.2f}) | {s1_display} | {sev} | {cost_str} | {panel} |"
            )
        parts.append("\n".join(rows))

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

    return "\n\n".join(parts)


# --- Gradio side --------------------------------------------------------------

def analyze_for_gradio(image):
    """Gradio callback. Receives a PIL image or file path, returns UI outputs."""
    if image is None:
        return None, "Upload an image to begin.", "{}"

    # Gradio can hand us either a PIL image or a filepath depending on component config.
    # Normalise: always save to a temp file so the pipeline scripts can read it.
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    if isinstance(image, str):
        shutil.copy(image, tmp_path)
    else:
        img = image if isinstance(image, Image.Image) else Image.open(image)
        img.convert("RGB").save(tmp_path, "JPEG")

    try:
        result = run_full_pipeline(tmp_path)
    except Exception as e:
        return None, f"❌ Pipeline failed:\n\n```\n{e}\n```", "{}"
    finally:
        tmp_path.unlink(missing_ok=True)

    overlay = result["overlay_path"]
    summary = _format_summary(result["data"])
    raw_json = json.dumps(result["data"], indent=2, default=str)
    return overlay, summary, raw_json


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
    <p>Upload a photo of a damaged car. A 6-stage computer vision pipeline segments the damage, cross-validates the damage type, buckets severity, estimates repair cost with an uncertainty band, collapses duplicate detections, and checks the image for fraud signals.</p>
    <div id="stages-badge">
        <span>Damage classifier</span>
        <span>Instance segmentation</span>
        <span>Severity bucketing</span>
        <span>Panel embedding</span>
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
                input_image = gr.Image(
                    type="pil",
                    label="Upload a damaged car photo",
                    height=380,
                    sources=["upload", "clipboard"],
                )
                run_btn = gr.Button(
                    "Run full pipeline →",
                    variant="primary",
                    elem_id="analyse-btn",
                )

            with gr.Column(scale=1):
                gr.Markdown("**Damage overlay**", elem_classes=["section-label"])
                output_overlay = gr.Image(
                    label="Stages 1 + 2 + 4 output",
                    type="filepath",
                    height=380,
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
        inputs=input_image,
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
async def api_analyze(image: UploadFile = File(...)):
    """Programmatic endpoint. POST an image file, get the full pipeline JSON back."""
    suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp_path.write_bytes(await image.read())
    try:
        result = run_full_pipeline(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)
    return result["data"]


# Mount Gradio at "/" so a single-process deploy serves both the UI and the API.
app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
