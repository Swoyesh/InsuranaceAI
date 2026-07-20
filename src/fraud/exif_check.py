"""Stage 6 fraud head — EXIF anomaly detector.

Detects images that don't look like fresh phone/camera captures:
    - No EXIF at all (screenshot or platform-stripped)
    - `Software` tag showing an image editor (Photoshop, GIMP, Snapseed, etc.)
    - Missing camera-identity tags (Make / Model / DateTimeOriginal)
    - Very sparse EXIF (fewer tags than a real capture would have)

Returns a suspicion score in [0, 1] plus a list of triggered flags and the
raw EXIF dict for audit.

CLI:
    python src/fraud/exif_check.py --image path/to/photo.jpg
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ExifTags

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass  # HEIC support optional — .jpg/.png still work without it


EDITOR_SIGNATURES = (
    "adobe photoshop",
    "photoshop",
    "gimp",
    "snapseed",
    "lightroom",
    "affinity photo",
    "pixlr",
    "paint.net",
    "windows paint",
    "photos 1.0",  # macOS Photos edits
    "topaz",
    "luminar",
)

REQUIRED_CAMERA_TAGS = ("Make", "Model", "DateTimeOriginal")

MIN_TAGS_FOR_REAL_CAPTURE = 10  # real phone photos have 30-50; <10 is suspicious


def extract_exif(image_path: Path) -> dict:
    """Return EXIF as a plain dict keyed by human-readable tag name."""
    try:
        img = Image.open(image_path)
    except Exception as e:
        return {"_error": f"could not open image: {e}"}

    raw = img.getexif() if hasattr(img, "getexif") else None
    if not raw:
        # PIL 9+ often needs _getexif for full data
        raw = getattr(img, "_getexif", lambda: None)() or {}

    out = {}
    for tag_id, value in raw.items():
        name = ExifTags.TAGS.get(tag_id, str(tag_id))
        # decode bytes / stringify non-JSON-safe values
        if isinstance(value, bytes):
            try:
                value = value.decode("utf-8", errors="replace").rstrip("\x00")
            except Exception:
                value = repr(value)
        try:
            json.dumps(value)  # test serialisability
        except (TypeError, ValueError):
            value = str(value)
        out[name] = value
    return out


def check_exif(image_path: Path) -> dict:
    """Return {"score": 0-1, "flags": [...], "raw_exif": {...}}.

    Score accumulates with cap at 1.0 — multiple flags stack but never exceed 1.
    """
    exif = extract_exif(image_path)

    if "_error" in exif:
        return {"score": 1.0, "flags": ["FILE_UNREADABLE"], "raw_exif": exif}

    score = 0.0
    flags = []

    # 1. Zero EXIF — very high suspicion
    if not exif:
        return {
            "score": 0.90,
            "flags": ["NO_EXIF"],
            "raw_exif": {},
        }

    # 2. Sparse EXIF (real photos have many tags; screenshots have few)
    if len(exif) < MIN_TAGS_FOR_REAL_CAPTURE:
        score += 0.30
        flags.append(f"SPARSE_EXIF ({len(exif)} tags)")

    # 3. Editor signature in Software tag
    software = str(exif.get("Software", "")).lower()
    for sig in EDITOR_SIGNATURES:
        if sig in software:
            score += 0.60
            flags.append(f"EDITOR_SIGNATURE ({exif.get('Software')!r})")
            break

    # 4. Missing camera-identity tags
    missing = [t for t in REQUIRED_CAMERA_TAGS if t not in exif]
    if missing:
        # Weight by how many are missing (0.15 per missing tag, cap at 0.45)
        score += min(0.15 * len(missing), 0.45)
        flags.append(f"MISSING_CAMERA_TAGS ({', '.join(missing)})")

    score = min(score, 1.0)
    return {
        "score": round(score, 4),
        "flags": flags,
        "raw_exif": exif,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--full", action="store_true",
                   help="print full raw EXIF dict (default prints only score + flags)")
    args = p.parse_args()

    result = check_exif(Path(args.image))
    print(f"score: {result['score']}")
    print(f"flags: {result['flags']}")
    if args.full:
        print(f"raw_exif:\n{json.dumps(result['raw_exif'], indent=2, default=str)}")
    else:
        n = len(result["raw_exif"])
        print(f"raw_exif: {n} tags (use --full to inspect)")


if __name__ == "__main__":
    main()
