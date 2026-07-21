"""Stage 6 fraud head — perceptual hash duplicate/stock-photo detector.

Compares an input image's perceptual hash against a reference database of
"known" hashes (built by scripts/build_reference_hashes.py). Near-matches
indicate the claimant may have submitted a stock photo or a previously-seen
claim image.

Scoring (based on Hamming distance between 64-bit pHashes):
    dist <= 5    → score 0.90  (near-identical, very high suspicion)
    dist <= 10   → score 0.60  (visually similar, moderate suspicion)
    dist <= 15   → score 0.30  (weakly similar, low suspicion)
    dist  > 15   → score 0.00  (unrelated)

Returns:
    {
        "score": float,
        "closest_match": str,       # filename of best match in reference DB
        "hamming_distance": int,    # bits differing
        "reference_size": int,      # total hashes searched
    }

CLI:
    python src/fraud/phash_check.py --image path/to/photo.jpg
    python src/fraud/phash_check.py --image photo.jpg --top-k 5     # show 5 nearest
"""

import argparse
import json
from pathlib import Path

import imagehash
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = REPO_ROOT / "configs/fraud_reference_hashes.json"


def _load_reference(reference_path: Path):
    """Load reference DB. Returns list of (filename, imagehash.ImageHash) tuples."""
    with open(reference_path) as f:
        payload = json.load(f)
    hashes_dict = payload.get("hashes", payload)  # tolerate old flat format
    reference = [(name, imagehash.hex_to_hash(h)) for name, h in hashes_dict.items()]
    return reference, payload.get("meta", {})


def _score_from_distance(distance: int) -> float:
    if distance <= 5:
        return 0.90
    if distance <= 10:
        return 0.60
    if distance <= 15:
        return 0.30
    return 0.00


def check_phash(image_path: Path, reference_path: Path = DEFAULT_REFERENCE, top_k: int = 1):
    """Run pHash match against reference DB. Returns a dict per module docstring."""
    reference, meta = _load_reference(reference_path)

    with Image.open(image_path) as img:
        query_hash = imagehash.phash(img)

    # Compute distance to every reference hash
    dists = [(name, query_hash - h) for name, h in reference]
    dists.sort(key=lambda x: x[1])

    closest_name, closest_dist = dists[0]
    score = _score_from_distance(closest_dist)

    result = {
        "score": score,
        "closest_match": closest_name,
        "hamming_distance": int(closest_dist),
        "reference_size": len(reference),
        "query_hash": str(query_hash),
    }
    if top_k > 1:
        result["top_k"] = [
            {"file": name, "hamming_distance": int(d)} for name, d in dists[:top_k]
        ]
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    p.add_argument("--top-k", type=int, default=1, help="show K nearest matches")
    args = p.parse_args()

    if not args.reference.exists():
        raise SystemExit(
            f"reference DB not found: {args.reference}\n"
            f"build it first with: python scripts/build_reference_hashes.py"
        )

    result = check_phash(args.image, args.reference, top_k=args.top_k)
    print(f"query:         {args.image}")
    print(f"query_hash:    {result['query_hash']}")
    print(f"score:         {result['score']}")
    print(f"closest_match: {result['closest_match']}")
    print(f"hamming_dist:  {result['hamming_distance']}  (out of 64 bits)")
    print(f"reference:     {result['reference_size']} hashes")
    if "top_k" in result:
        print(f"top {args.top_k} nearest:")
        for m in result["top_k"]:
            print(f"  {m['file']:40s}  dist={m['hamming_distance']}")


if __name__ == "__main__":
    main()
