"""Generate a demo bundle from a folder of car photos.

Calls the 3 pipeline scripts directly (no app.py import) so the parent process
stays lean and Windows pagefile is happier under 2-image loads.

Example:
    python scripts/make_demo.py --input C:/Users/swoye/gemini_car --slug multi
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run(cmd, step):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT), env=env)
    if p.returncode != 0:
        sys.exit(f"{step} failed (exit {p.returncode}):\nstdout:\n{p.stdout}\n\nstderr:\n{p.stderr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--web-demo-dir", default=str(REPO_ROOT / "web" / "public" / "demo"))
    args = ap.parse_args()

    input_dir = Path(args.input)
    photos = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".webp")
    )
    if not photos:
        sys.exit(f"no images in {input_dir}")
    print(f"found {len(photos)} images")

    with tempfile.TemporaryDirectory(prefix="make_demo_") as tmp:
        tmp = Path(tmp)
        inputs = tmp / "inputs"
        inputs.mkdir()
        for src in photos:
            shutil.copy(src, inputs / src.name)

        combined_json = tmp / "combined_instances.json"

        # Stage 1 + 2 + 4 + 6 (combined multi-image mode)
        run([
            PYTHON, "scripts/pipeline_end_to_end.py",
            "--image", str(inputs),
            "--out-dir", str(tmp),
            "--combined-output", str(combined_json),
            "--device", "cpu",
        ], "pipeline_end_to_end")

        # Stage 3 severity (updates combined_json in place)
        run([
            PYTHON, "scripts/severity_v1.py",
            "--combined-json", str(combined_json),
            "--image-dir", str(inputs),
        ], "severity_v1")

        # Stage 5 cost (updates combined_json in place)
        run([
            PYTHON, "scripts/cost_v1.py",
            "--combined-json", str(combined_json),
        ], "cost_v1")

        result = json.loads(combined_json.read_text())

        demo_dir = Path(args.web_demo_dir)
        demo_dir.mkdir(parents=True, exist_ok=True)
        (demo_dir / f"{args.slug}.json").write_text(json.dumps(result, indent=2))
        print(f"wrote {demo_dir / f'{args.slug}.json'}")

        overlays = sorted(tmp.glob("*_overlay.jpg"))
        for i, ov in enumerate(overlays):
            dst = demo_dir / f"{args.slug}_overlay_{i}.jpg"
            shutil.copy(ov, dst)
            print(f"wrote {dst}")

    print(f"done — {len(overlays)} overlays")


if __name__ == "__main__":
    main()
