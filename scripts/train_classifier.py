import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.cardd_dataset import CLASSES, CarDDDataset
from src.models.damage_classifier import DamageClassifier, FocalBCELoss


def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_logits, all_targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x).cpu()
            all_logits.append(logits)
            all_targets.append(y)
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets).int().numpy()
    preds = (torch.sigmoid(logits) > threshold).int().numpy()
    macro = f1_score(targets, preds, average="macro", zero_division=0)
    per_class = f1_score(targets, preds, average=None, zero_division=0)
    return macro, per_class


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/cardd/CarDD_release/CarDD_COCO")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument(
        "--subset",
        type=int,
        default=0,
        help="if >0, train on first N samples (smoke test)",
    )
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--ckpt-dir", default="checkpoints")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    train_ds = CarDDDataset(args.data_root, "train")
    val_ds = CarDDDataset(args.data_root, "val")
    if args.subset > 0:
        train_ds = Subset(train_ds, range(min(args.subset, len(train_ds))))
        val_ds = Subset(val_ds, range(min(max(args.subset // 4, 8), len(val_ds))))
    print(f"train samples: {len(train_ds)}  val samples: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    model = DamageClassifier(num_classes=len(CLASSES)).to(device)
    loss_fn = FocalBCELoss(gamma=args.gamma)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=args.epochs)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True, parents=True)

    best_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n_seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
            n_seen += x.size(0)
        train_loss = running / max(n_seen, 1)
        sched.step()

        macro_f1, per_class = evaluate(model, val_loader, device)
        per_cls_str = "  ".join(f"{c[:6]}:{f:.2f}" for c, f in zip(CLASSES, per_class))
        print(
            f"epoch {epoch:3d}  loss {train_loss:.4f}  macroF1 {macro_f1:.4f}  | {per_cls_str}"
        )

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "macro_f1": macro_f1,
                    "classes": CLASSES,
                    "args": vars(args),
                },
                ckpt_dir / "best.pt",
            )
            print(f"  -> saved best.pt @ epoch {epoch}  macroF1 {macro_f1:.4f}")

    print(f"done. best val macroF1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
