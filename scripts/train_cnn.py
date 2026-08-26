"""
Train the topology predictor.

    python scripts/train_cnn.py --epochs 20 --per-class 400

Validation shapes come from a disjoint seed range, so the model is scored on
shapes it has genuinely never seen. Metrics reported:

    b0 acc     -- component count correct
    b1 acc     -- hole count correct
    exact acc  -- BOTH correct (the number that actually matters)

Exact accuracy is the headline because a model that nails b0 and guesses b1 is
not a topology predictor.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from morphogen.shapes2d import build_dataset
from morphogen.models.cnn import TopologyCNN, pick_device, B0_OFFSET, B1_OFFSET


def make_loader(n_per_class, size, seed, batch_size, shuffle):
    X, y = build_dataset(n_per_class=n_per_class, size=size, seed=seed)
    X = torch.from_numpy(X).unsqueeze(1)              # (N,1,H,W)
    t0 = torch.from_numpy(y[:, 0] - B0_OFFSET)
    t1 = torch.from_numpy(y[:, 1] - B1_OFFSET)
    ds = TensorDataset(X, t0, t1)
    # num_workers=0: data is already in memory, and workers add MPS friction.
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    c0 = c1 = both = total = 0
    confusion_b1 = np.zeros((3, 3), dtype=int)

    for x, y0, y1 in loader:
        x, y0, y1 = x.to(device), y0.to(device), y1.to(device)
        p0, p1 = model(x)
        p0, p1 = p0.argmax(1), p1.argmax(1)

        ok0, ok1 = (p0 == y0), (p1 == y1)
        c0 += ok0.sum().item()
        c1 += ok1.sum().item()
        both += (ok0 & ok1).sum().item()
        total += y0.numel()

        for t, p in zip(y1.cpu().numpy(), p1.cpu().numpy()):
            confusion_b1[t, p] += 1

    return c0 / total, c1 / total, both / total, confusion_b1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--val-per-class", type=int, default=80)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="outputs/topology_cnn.pt")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = pick_device(args.device)
    print(f"device: {device}")

    print("generating data (topology verified per shape)...")
    t0 = time.time()
    train_loader = make_loader(args.per_class, args.size, seed=1,
                               batch_size=args.batch_size, shuffle=True)
    val_loader = make_loader(args.val_per_class, args.size, seed=999,
                             batch_size=args.batch_size, shuffle=False)
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    print(f"  train {n_train}, val {n_val}  ({time.time()-t0:.1f}s)")

    model = TopologyCNN(image_size=args.size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    best = 0.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y0, y1 in train_loader:
            x, y0, y1 = x.to(device), y0.to(device), y1.to(device)
            opt.zero_grad()
            o0, o1 = model(x)
            loss = crit(o0, y0) + crit(o1, y1)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        sched.step()

        a0, a1, ex, _ = evaluate(model, val_loader, device)
        flag = ""
        if ex > best:
            best = ex
            torch.save({"state_dict": model.state_dict(),
                        "image_size": args.size}, args.out)
            flag = "  <- saved"
        print(f"epoch {epoch:3d}  loss {running/n_train:.4f}   "
              f"b0 {a0:.3f}  b1 {a1:.3f}  exact {ex:.3f}{flag}")

    print(f"\nbest exact accuracy: {best:.3f}   saved to {args.out}")

    *_, cm = evaluate(model, val_loader, device)
    print("\nb1 (hole count) confusion -- rows true, cols predicted:")
    print("        pred0  pred1  pred2")
    for i, row in enumerate(cm):
        print(f"  true{i}  " + "  ".join(f"{v:5d}" for v in row))
    print("\nOff-diagonal mass here is the real signal: holes are a non-local")
    print("property and are expected to be harder than component counting.")


if __name__ == "__main__":
    main()
