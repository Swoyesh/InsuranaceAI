#

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.cardd_dataset import CLASSES, CarDDDataset
from src.models.damage_classifier import DamageClassifier


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="path to best_*.pt")
    p.add_argument("--data-root", required=True, help="CarDD_COCO directory")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument(
        "--out-dir", default=None, help="reports/<run_name>/ (auto if omitted)"
    )
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="single threshold for all classes (ignored if --thresholds given)")
    p.add_argument("--thresholds", default=None,
                   help="path to configs/thresholds.json with per-class thresholds")
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


def load_thresholds(args, classes):
    if args.thresholds is None:
        return np.full(len(classes), args.threshold, dtype=np.float32)
    with open(args.thresholds) as f:
        data = json.load(f)
    thr_map = data["thresholds"] if "thresholds" in data else data
    return np.array([float(thr_map[c]) for c in classes], dtype=np.float32)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_logits, all_targets = [], []
    for x, y in tqdm(loader, desc="inference", unit="batch"):
        x = x.to(device, non_blocking=True)
        all_logits.append(model(x).cpu())
        all_targets.append(y)
    return torch.cat(all_logits), torch.cat(all_targets)


def per_class_metrics(probs: np.ndarray, targets: np.ndarray, threshold: float):
    preds = (probs >= threshold).astype(int)
    rows = []
    for i, name in enumerate(CLASSES):
        rows.append(
            {
                "class": name,
                "support": int(targets[:, i].sum()),
                "precision": precision_score(
                    targets[:, i], preds[:, i], zero_division=0
                ),
                "recall": recall_score(targets[:, i], preds[:, i], zero_division=0),
                "f1": f1_score(targets[:, i], preds[:, i], zero_division=0),
                "ap": average_precision_score(targets[:, i], probs[:, i])
                if targets[:, i].sum()
                else float("nan"),
            }
        )
    return rows


def write_metrics_csv(rows, threshold, macro_f1, out_path: Path):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        thr_arr = np.atleast_1d(np.asarray(threshold))
        per_class = thr_arr.size > 1
        header = ["class", "support", "precision", "recall", "f1", "ap"]
        if per_class:
            header.append("threshold")
        w.writerow(header)
        for i, r in enumerate(rows):
            row = [
                r["class"],
                r["support"],
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
                f"{r['ap']:.4f}" if not np.isnan(r["ap"]) else "nan",
            ]
            if per_class:
                row.append(f"{thr_arr[i]:.3f}")
            w.writerow(row)
        w.writerow([])
        if not per_class:
            w.writerow(["threshold", float(thr_arr[0])])
        w.writerow(["macro_f1", f"{macro_f1:.4f}"])


def plot_pr_curves(probs, targets, out_path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, ax in enumerate(axes.flat):
        name = CLASSES[i]
        if targets[:, i].sum() == 0:
            ax.set_title(f"{name} (no positives)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            continue
        prec, rec, _ = precision_recall_curve(targets[:, i], probs[:, i])
        ap = average_precision_score(targets[:, i], probs[:, i])
        ax.plot(rec, prec, lw=1.6)
        ax.fill_between(rec, prec, alpha=0.15)
        ax.set_title(f"{name}  AP={ap:.3f}  n={int(targets[:, i].sum())}")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    fig.suptitle("Per-class precision-recall curves")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_cooccurrence(probs, targets, threshold, out_path: Path):
    preds = (probs >= threshold).astype(int)
    n = len(CLASSES)
    truth_pred = np.zeros((n, n), dtype=float)
    for t in range(n):
        truth_mask = targets[:, t] == 1
        denom = max(int(truth_mask.sum()), 1)
        for p in range(n):
            truth_pred[t, p] = preds[truth_mask, p].sum() / denom

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(truth_pred, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(CLASSES, rotation=40, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted (also)")
    ax.set_ylabel("ground truth")
    thr_arr = np.atleast_1d(np.asarray(threshold))
    thr_label = f"thr={float(thr_arr[0])}" if thr_arr.size == 1 else "per-class thr"
    ax.set_title(f"Multi-label co-occurrence (row-normalized)  {thr_label}")
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{truth_pred[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if truth_pred[i, j] > 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_misclassified_csv(probs, targets, threshold, samples, out_path: Path):
    preds = (probs >= threshold).astype(int)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "class", "error", "prob", "target"])
        for idx in range(targets.shape[0]):
            filename = samples[idx][0].name
            for c, name in enumerate(CLASSES):
                t, p = int(targets[idx, c]), int(preds[idx, c])
                if t == p:
                    continue
                err = "FN" if t == 1 else "FP"
                w.writerow([filename, name, err, f"{probs[idx, c]:.4f}", t])


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    out_dir = (
        Path(args.out_dir) if args.out_dir else REPO_ROOT / "reports" / ckpt_path.stem
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")
    print(f"ckpt:   {ckpt_path}")
    print(f"out:    {out_dir}")

    ds = CarDDDataset(args.data_root, split=args.split, img_size=args.img_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
    )
    print(f"{args.split}: {len(ds)} images")

    model = DamageClassifier(num_classes=len(CLASSES), pretrained=False).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model"])
    print(
        f"loaded checkpoint  epoch={state.get('epoch', '?')}  trainF1={state.get('macro_f1', '?')}"
    )

    raw_path = out_dir / "raw.npz"
    if raw_path.exists():
        print(f"\nloading cached inference from {raw_path} (delete to force re-run)...")
        cache = np.load(raw_path, allow_pickle=False)
        probs, targets = cache["probs"], cache["targets"]
    else:
        print(
            f"\nrunning inference on {len(ds)} images ({len(loader)} batches of {args.batch})..."
        )
        logits, targets_t = collect_predictions(model, loader, device)
        probs = torch.sigmoid(logits).numpy()
        targets = targets_t.int().numpy()
        print("caching raw.npz so re-runs are instant...")
        np.savez(
            raw_path,
            probs=probs,
            targets=targets,
            filenames=np.array([s[0].name for s in ds.samples]),
        )

    thresholds = load_thresholds(args, CLASSES)
    thr_mode = "per-class" if args.thresholds else f"single thr={args.threshold}"
    print(f"thresholds: {thr_mode}")

    print("computing per-class metrics...")
    rows = per_class_metrics(probs, targets, thresholds)
    macro_f1 = float(np.mean([r["f1"] for r in rows]))

    print(f"\nmacro F1 ({thr_mode}): {macro_f1:.4f}\n")
    header_thr = "thr" if args.thresholds else ""
    print(f"{'class':<14}{'support':>8}{'P':>8}{'R':>8}{'F1':>8}{'AP':>8}{header_thr:>8}")
    for i, r in enumerate(rows):
        ap = f"{r['ap']:.3f}" if not np.isnan(r["ap"]) else "  nan"
        thr_col = f"{thresholds[i]:.2f}" if args.thresholds else ""
        print(
            f"{r['class']:<14}{r['support']:>8}{r['precision']:>8.3f}{r['recall']:>8.3f}{r['f1']:>8.3f}{ap:>8}{thr_col:>8}"
        )

    print("writing per_class_metrics.csv...")
    write_metrics_csv(rows, thresholds, macro_f1, out_dir / "per_class_metrics.csv")
    print("plotting pr_curves.png...")
    plot_pr_curves(probs, targets, out_dir / "pr_curves.png")
    print("plotting cooccurrence.png...")
    plot_cooccurrence(probs, targets, thresholds, out_dir / "cooccurrence.png")
    print("writing misclassified.csv...")
    write_misclassified_csv(
        probs, targets, thresholds, ds.samples, out_dir / "misclassified.csv"
    )
    np.savez(
        out_dir / "raw.npz",
        probs=probs,
        targets=targets,
        filenames=np.array([s[0].name for s in ds.samples]),
    )
    print(f"\nartifacts written to {out_dir}")


if __name__ == "__main__":
    main()
