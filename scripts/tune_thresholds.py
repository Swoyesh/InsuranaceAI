import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.cardd_dataset import CLASSES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(REPO_ROOT / "reports" / "best_full_e30" / "raw.npz"),
                   help="path to cached val raw.npz (probs/targets)")
    p.add_argument("--out", default=str(REPO_ROOT / "configs" / "thresholds.json"),
                   help="output thresholds.json")
    p.add_argument("--grid-step", type=float, default=0.01,
                   help="threshold sweep step (default 0.01 → 0.05..0.95)")
    return p.parse_args()


def main():
    args = parse_args()
    raw = np.load(args.raw, allow_pickle=False)
    probs, targets = raw["probs"], raw["targets"]
    assert probs.shape[1] == len(CLASSES), f"expected {len(CLASSES)} classes, got {probs.shape[1]}"

    grid = np.arange(0.05, 0.95 + args.grid_step, args.grid_step)
    best_thr, best_f1, base_f1 = {}, {}, {}

    print(f"sweeping {len(grid)} thresholds per class on {targets.shape[0]} val images\n")
    print(f"{'class':<14}{'base@0.5':>10}{'best F1':>10}{'best thr':>10}{'Δ':>8}")

    for i, name in enumerate(CLASSES):
        y, p = targets[:, i], probs[:, i]
        base = f1_score(y, (p >= 0.5).astype(int), zero_division=0)
        scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
        j = int(np.argmax(scores))
        best_thr[name] = float(round(grid[j], 3))
        best_f1[name] = float(scores[j])
        base_f1[name] = float(base)
        delta = scores[j] - base
        print(f"{name:<14}{base:>10.3f}{scores[j]:>10.3f}{grid[j]:>10.3f}{delta:>+8.3f}")

    macro_base = float(np.mean(list(base_f1.values())))
    macro_best = float(np.mean(list(best_f1.values())))
    print(f"\nmacro F1 @ 0.5 (val): {macro_base:.4f}")
    print(f"macro F1 @ per-class thr (val): {macro_best:.4f}")
    print(f"Δ macro: {macro_best - macro_base:+.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "thresholds": best_thr,
        "tuned_on": args.raw,
        "val_macro_f1_at_0.5": macro_base,
        "val_macro_f1_tuned": macro_best,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
