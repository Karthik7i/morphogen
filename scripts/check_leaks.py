"""
Detect label leaks in the generated dataset.

Run this after ANY change to shapes2d.py:

    python scripts/check_leaks.py

A "leak" is a trivial image statistic that predicts a topological label. If one
exists, the CNN will exploit it and report high accuracy while having learned
nothing about topology -- and the failure only becomes visible later, when the
model is tested on data with different statistics (e.g. real MNIST digits).

Two leaks were found this way already:
  * hole count readable from blob area  (radius scaled with hole count)
  * component count readable from area  (n blobs = n x the area)

Both are now defended against in shapes2d._attempt.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from morphogen.shapes2d import build_dataset

# Artifact leaks are our fault and must be fixed. Intrinsic correlations are
# genuine geometry -- three disjoint blobs cannot occupy the footprint of one
# small blob, so bounding box really does grow with component count. Forcing
# that to zero would mean generating unnatural shapes, so it is tracked rather
# than eliminated, and MNIST evaluation is the real test of whether the network
# learned topology or leaned on spread.
ARTIFACT_THRESHOLD = 0.30
INTRINSIC_THRESHOLD = 0.70
INTRINSIC = {"bounding-box w", "bounding-box h"}


def main():
    print("generating probe dataset...")
    X, y = build_dataset(n_per_class=80, size=96, seed=12345)

    flat = X.reshape(len(X), -1)
    stats = {
        "total area":      flat.sum(1),
        "bounding-box w":  np.array([np.any(im, axis=0).sum() for im in X]),
        "bounding-box h":  np.array([np.any(im, axis=1).sum() for im in X]),
        "row-variance":    flat.reshape(len(X), 96, 96).sum(2).var(1),
    }

    print(f"\n{'statistic':18} {'corr(.,b0)':>12} {'corr(.,b1)':>12}  kind       verdict")
    print("-" * 72)

    failed = []
    for name, s in stats.items():
        c0 = np.corrcoef(s, y[:, 0])[0, 1]
        c1 = np.corrcoef(s, y[:, 1])[0, 1]
        bad = max(abs(c0), abs(c1))
        intrinsic = name in INTRINSIC
        limit = INTRINSIC_THRESHOLD if intrinsic else ARTIFACT_THRESHOLD
        kind = "intrinsic" if intrinsic else "artifact"
        if bad > limit:
            verdict = "LEAK"
            failed.append(name)
        else:
            verdict = "noted" if intrinsic else "ok"
        print(f"{name:18} {c0:+12.3f} {c1:+12.3f}  {kind:10} {verdict}")

    print("-" * 72)
    if failed:
        print(f"\nFAIL: {', '.join(failed)} exceed their threshold.")
        print("The CNN can shortcut these labels. Fix the generator before training.")
        sys.exit(1)

    print("\nPASS: no artifact leaks.")
    print("Intrinsic correlations remain (component count genuinely affects")
    print("spread). MNIST evaluation is the real test of generalization.")


if __name__ == "__main__":
    main()
