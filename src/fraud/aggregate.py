"""Stage 6 fraud head — aggregate the three signals into one fraud_score.

Weighting rationale (locked 2026-07-22 based on empirical validation):
    EXIF   0.55   Hardest to fake, catches Photoshop `Software` tag + missing camera
                  tags. Primary discriminator.
    pHash  0.30   Catches stock/reused images regardless of compression. Bounded
                  by reference-DB coverage.
    ELA    0.15   Bonus signal for legacy low-quality-JPEG fraud. Modern high-
                  quality JPEG saves (iPhone, screenshots, Photoshop defaults)
                  render ELA effectively blind — validated on real screenshots
                  and Paint-based tampers. Kept for diagnostic heatmap value.

Final fraud_score in [0, 1]:
    fraud_score = 0.55 * exif_score + 0.30 * phash_score + 0.15 * ela_score

Threshold: fraud_score ≥ 0.5 → flag for human review.

CLI:
    python src/fraud/aggregate.py --image path/to/photo.jpg
    python src/fraud/aggregate.py --image photo.jpg --skip-ela  # if no JPEG source
"""

import argparse
import json
from pathlib import Path

from .exif_check import check_exif
from .phash_check import check_phash, DEFAULT_REFERENCE
from .ela import check_ela


WEIGHTS = {
    "exif": 0.55,
    "phash": 0.30,
    "ela": 0.15,
}
FLAG_THRESHOLD = 0.5

AI_FOOTPRINT_BUMP = 0.10
AI_FOOTPRINT_RULE = "NO_EXIF + pHash=0 + (ELA=0 OR PNG) → +0.10"


def check_all(image_path: Path, reference_hashes_path: Path = DEFAULT_REFERENCE,
              skip_ela: bool = False, save_ela_heatmap: Path = None) -> dict:
    """Run all three fraud signals and aggregate. Returns dict with fraud_score + breakdown."""
    signals = {}

    signals["exif"] = check_exif(image_path)

    try:
        signals["phash"] = check_phash(image_path, reference_hashes_path)
    except FileNotFoundError:
        signals["phash"] = {"score": 0.0, "error": "reference DB not found — skipped"}

    if skip_ela:
        signals["ela"] = {"score": 0.0, "skipped": True}
    else:
        try:
            signals["ela"] = check_ela(image_path, save_heatmap=save_ela_heatmap)
        except Exception as e:
            signals["ela"] = {"score": 0.0, "error": str(e)}

    weighted_score = (
        WEIGHTS["exif"] * signals["exif"]["score"]
        + WEIGHTS["phash"] * signals["phash"]["score"]
        + WEIGHTS["ela"] * signals["ela"]["score"]
    )

    no_exif = "NO_EXIF" in signals["exif"].get("flags", [])
    phash_zero = signals["phash"]["score"] == 0.0
    file_ext = image_path.suffix.lower()
    ela_zero_or_png = signals["ela"]["score"] == 0.0 or file_ext == ".png"

    ai_footprint_triggered = no_exif and phash_zero and ela_zero_or_png
    bump = AI_FOOTPRINT_BUMP if ai_footprint_triggered else 0.0

    fraud_score = round(min(weighted_score + bump, 1.0), 4)

    ai_footprint = {
        "triggered": ai_footprint_triggered,
        "bump": bump,
        "conditions_met": {
            "no_exif": no_exif,
            "phash_zero": phash_zero,
            "ela_zero_or_png": ela_zero_or_png,
        },
        "file_extension": file_ext,
        "rule": AI_FOOTPRINT_RULE,
    }

    return {
        "fraud_score": fraud_score,
        "flagged": fraud_score >= FLAG_THRESHOLD,
        "flag_threshold": FLAG_THRESHOLD,
        "weights": WEIGHTS,
        "signals": signals,
        "ai_footprint": ai_footprint,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE,
                   help="pHash reference DB path")
    p.add_argument("--skip-ela", action="store_true")
    p.add_argument("--save-ela-heatmap", type=Path, default=None)
    p.add_argument("--full", action="store_true", help="print all raw signal details")
    args = p.parse_args()

    result = check_all(
        args.image,
        reference_hashes_path=args.reference,
        skip_ela=args.skip_ela,
        save_ela_heatmap=args.save_ela_heatmap,
    )

    print(f"image:         {args.image}")
    print(f"fraud_score:   {result['fraud_score']}  ({'FLAGGED' if result['flagged'] else 'ok'})")
    print(f"flag_thresh:   {result['flag_threshold']}")
    print()
    print("signal breakdown:")
    for name, weight in WEIGHTS.items():
        s = result["signals"][name]
        print(f"  {name:6s} weight={weight}  score={s['score']}"
              + (f"  flags={s.get('flags', [])}" if name == 'exif' else "")
              + (f"  match={s.get('closest_match')!s} dist={s.get('hamming_distance')}" if name == 'phash' and 'closest_match' in s else "")
              + (f"  concentration={s.get('concentration')}" if name == 'ela' and 'concentration' in s else ""))

    if args.full:
        print("\nfull:")
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
