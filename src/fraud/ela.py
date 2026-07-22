"""Stage 6 fraud head — Error Level Analysis (ELA).

ELA exposes regions of an image that were pasted/edited from another source.
Method:
    1. Save the input as JPEG at a known quality (default 90).
    2. Diff the re-saved version against the original pixel-by-pixel.
    3. Uniformly-compressed content (a real camera photo) produces low, evenly-
       distributed error. Pasted/edited regions compressed twice show elevated
       error and cluster spatially — visible as bright "hot spots" in the diff.

We reduce the 2D error map to a single suspicion score via standard deviation:
    - Clean photo → low std (uniform error)
    - Tampered photo → high std (bright edited region vs dark background)

Returns:
    {
        "score": float,         # in [0, 1], suspicion
        "ela_std": float,       # raw ELA-map std dev, for calibration/debug
        "ela_mean": float,      # raw mean, for context
        "heatmap_path": str,    # amplified heatmap image saved to disk (optional)
    }

CLI:
    python src/fraud/ela.py --image path/to/photo.jpg
    python src/fraud/ela.py --image photo.jpg --save-heatmap out/ela.png
"""

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageEnhance

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass


ELA_QUALITY = 90        # JPEG quality for the reference re-save
ELA_AMPLIFY = 15        # heatmap brightness multiplier (for viz only)


def _score_from_concentration(concentration: float) -> float:
    """ELA concentration (top-percentile mean − median) → suspicion score.

    Catches spatially-concentrated hotspots (paste regions) that global std
    dilutes when surrounded by large dark backgrounds. Calibrated for JPEG-90.
    """
    if concentration < 3:
        return 0.00
    if concentration < 6:
        return 0.20
    if concentration < 10:
        return 0.50
    if concentration < 15:
        return 0.70
    return 0.90


def compute_ela(image_path: Path, quality: int = ELA_QUALITY, amplify: int = ELA_AMPLIFY):
    """Return (heatmap_pil, ela_array_uint8) where heatmap is amplified for viewing."""
    original = Image.open(image_path).convert("RGB")

    # Re-save at known quality via in-memory buffer
    buf = io.BytesIO()
    original.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    # Pixel-wise absolute difference
    diff = ImageChops.difference(original, resaved)

    # Amplify for visibility (heatmap output only)
    max_diff = max(pix[1] for pix in diff.getextrema()) or 1
    scale = min(255.0 / max_diff, amplify)
    heatmap = ImageEnhance.Brightness(diff).enhance(scale)

    ela_array = np.asarray(diff, dtype=np.float32)
    return heatmap, ela_array


def check_ela(image_path: Path, save_heatmap: Path = None,
              quality: int = ELA_QUALITY, amplify: int = ELA_AMPLIFY):
    """Run ELA. Returns dict per module docstring."""
    heatmap, ela_array = compute_ela(image_path, quality=quality, amplify=amplify)

    # Reduce to summary stats (mean across channels first, then over pixels)
    ela_luma = ela_array.mean(axis=2)  # (H, W)
    ela_mean = float(ela_luma.mean())
    ela_std = float(ela_luma.std())

    # Concentration signal: how much brighter is the top 5% vs the median?
    # Catches localized hotspots that global std misses when background is huge.
    p95 = float(np.percentile(ela_luma, 95))
    p50 = float(np.percentile(ela_luma, 50))
    concentration = p95 - p50

    score = _score_from_concentration(concentration)

    result = {
        "score": score,
        "concentration": round(concentration, 3),
        "ela_p95": round(p95, 3),
        "ela_p50": round(p50, 3),
        "ela_std": round(ela_std, 3),
        "ela_mean": round(ela_mean, 3),
        "heatmap_path": None,
    }

    if save_heatmap is not None:
        save_heatmap = Path(save_heatmap)
        save_heatmap.parent.mkdir(parents=True, exist_ok=True)
        heatmap.save(save_heatmap)
        result["heatmap_path"] = str(save_heatmap)

    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--save-heatmap", type=Path, default=None,
                   help="write amplified ELA heatmap image to this path")
    p.add_argument("--quality", type=int, default=ELA_QUALITY,
                   help="JPEG re-save quality (default 90)")
    p.add_argument("--amplify", type=int, default=ELA_AMPLIFY,
                   help="heatmap brightness multiplier (default 15)")
    args = p.parse_args()

    result = check_ela(args.image, save_heatmap=args.save_heatmap,
                       quality=args.quality, amplify=args.amplify)
    print(f"image:         {args.image}")
    print(f"score:         {result['score']}")
    print(f"concentration: {result['concentration']}  (p95 - p50, hotspot signal)")
    print(f"ela_p95:       {result['ela_p95']}")
    print(f"ela_p50:       {result['ela_p50']}")
    print(f"ela_std:       {result['ela_std']}  (kept for reference)")
    print(f"ela_mean:      {result['ela_mean']}  (kept for reference)")
    if result["heatmap_path"]:
        print(f"heatmap →      {result['heatmap_path']}")


if __name__ == "__main__":
    main()
