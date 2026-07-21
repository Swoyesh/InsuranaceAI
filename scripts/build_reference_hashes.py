"""Stage 6 — build reference database of perceptual hashes.

Walks a directory of "suspicious/known" images, computes each one's pHash, and
writes them to a JSON reference file. This DB is what phash_check.py compares
new incoming images against.

Default source: CarDD train split (2,816 images) — any claimant submitting one
of these is caught immediately, since CarDD is a well-known public dataset.

Usage:
    python scripts/build_reference_hashes.py
    python scripts/build_reference_hashes.py --input-dir data/other/refs --output configs/other_hashes.json
"""

import argparse
import datetime as dt
import json
from pathlib import Path

import imagehash
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "data/cardd/CarDD_release/CarDD_COCO/train2017"
DEFAULT_OUTPUT = REPO_ROOT / "configs/fraud_reference_hashes.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                   help="folder of reference images to hash")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="output JSON file with the hash dict")
    p.add_argument("--source-name", default="cardd_train",
                   help="label identifying this reference set (stored in metadata)")
    p.add_argument("--print-every", type=int, default=200,
                   help="progress print interval")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.input_dir.exists():
        raise SystemExit(f"input dir not found: {args.input_dir}")

    image_paths = sorted(
        p for p in args.input_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    n = len(image_paths)
    print(f"[input]  {args.input_dir}")
    print(f"[input]  found {n} image files")
    print(f"[output] {args.output}")

    hashes = {}
    failures = []
    for i, p in enumerate(image_paths):
        try:
            with Image.open(p) as img:
                h = imagehash.phash(img)
            hashes[p.name] = str(h)
        except Exception as e:
            failures.append((p.name, str(e)))
        if (i + 1) % args.print_every == 0 or (i + 1) == n:
            print(f"[hash]   {i + 1}/{n}  ({len(failures)} failures)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "source": args.source_name,
            "source_dir": str(args.input_dir.relative_to(REPO_ROOT))
            if args.input_dir.is_relative_to(REPO_ROOT) else str(args.input_dir),
            "hash_algorithm": "phash",
            "hash_bits": 64,
            "total_hashes": len(hashes),
            "failures": len(failures),
            "built_at": dt.datetime.now().isoformat(timespec="seconds"),
        },
        "hashes": hashes,
    }
    with open(args.output, "w") as f:
        json.dump(payload, f, indent=2)

    print()
    print(f"[done] wrote {len(hashes)} hashes → {args.output}")
    if failures:
        print(f"[warn] {len(failures)} images failed to hash (first 5):")
        for name, err in failures[:5]:
            print(f"       {name}: {err}")


if __name__ == "__main__":
    main()
