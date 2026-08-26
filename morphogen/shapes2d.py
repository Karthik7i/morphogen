"""
Synthetic 2D shapes with verified ground-truth topology.

Design constraints that matter for the CNN downstream:

1. Blobs are irregular, not circular. If shapes were disks, a network could
   score well by measuring area or radius instead of learning topology.
2. Every shape is verified against its target with topology.compute_topology()
   and rejected on mismatch. Labels are measured, never assumed.
3. Hole count does not correlate with blob size in a learnable way -- blob
   radius scales with hole count only enough to fit them, and the scaling is
   jittered, so "bigger blob" is not a shortcut for "more holes".
"""

import numpy as np
from matplotlib.path import Path

from .topology import compute_topology


def _blob(size, center, radius, rng, wobble=0.25, n_points=14):
    """A filled, irregular closed curve rasterized to a boolean mask."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    radii = radius * (1 + wobble * (rng.random(n_points) * 2 - 1))

    xs = center[0] + radii * np.cos(angles)
    ys = center[1] + radii * np.sin(angles)

    yy, xx = np.mgrid[0:size, 0:size]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    return Path(np.column_stack([xs, ys])).contains_points(pts).reshape(size, size)


def _distribute(total, buckets):
    """Split `total` holes as evenly as possible across `buckets` blobs."""
    base, extra = divmod(total, buckets)
    return [base + (1 if i < extra else 0) for i in range(buckets)]


def _attempt(size, n_components, n_holes, rng):
    holes_per = _distribute(n_holes, n_components)
    rng.shuffle(holes_per)

    # Randomized placement field, independent of component count.
    half_field = size * rng.uniform(0.16, 0.44)

    placed = []
    for want_holes in holes_per:
        # CRITICAL -- two label leaks are defended against here, both found by
        # measuring correlations rather than by reasoning about the code:
        #
        # (1) b1 leak: radius must NOT scale with hole count, or a network
        #     reads hole count off blob area without learning what a hole is.
        #     Radius distribution is identical for 0, 1 or 2 holes.
        #
        # (2) b0 leak: without compensation, 3 blobs simply cover ~3x the area
        #     of 1, making component count trivially readable from total area
        #     (measured corr +0.89). Shrinking radius as n^-0.45 holds total
        #     foreground area roughly constant across component counts, and
        #     wide jitter makes per-shape area uninformative.
        #
        # Measured on the tuned values: corr(area, b0) = +0.08,
        # corr(area, b1) = -0.05. Re-run scripts/check_leaks.py after ANY
        # change to this function.
        r = size * 0.125 * (len(holes_per) ** -0.45) * rng.uniform(0.60, 1.55)

        # (3) bbox leak: 3 blobs naturally spread wider than 1, so the bounding
        # box predicts component count (measured +0.63). Confining all blobs to
        # a randomly-sized sub-region decouples spread from count -- sometimes
        # 3 blobs sit in a tight cluster, sometimes 1 blob sits in a large field.
        lo = size * 0.5 - half_field
        hi = size * 0.5 + half_field
        for _ in range(300):
            cx = rng.uniform(max(lo, r * 1.1), min(hi, size - r * 1.1))
            cy = rng.uniform(max(lo, r * 1.1), min(hi, size - r * 1.1))
            if all(np.hypot(cx - px, cy - py) > (r + pr) * 1.20
                   for px, py, pr, _ in placed):
                placed.append((cx, cy, r, want_holes))
                break
        else:
            return None  # could not place without overlap

    canvas = np.zeros((size, size), dtype=bool)
    for cx, cy, r, _ in placed:
        canvas |= _blob(size, (cx, cy), r, rng)

    for cx, cy, r, want_holes in placed:
        if want_holes == 0:
            continue
        # Even angular spacing keeps holes apart; small radius and modest
        # offset keep them clear of the blob boundary.
        offset = rng.uniform(0, 2 * np.pi)
        ring = r * (0.34 if want_holes > 1 else 0.0)
        for k in range(want_holes):
            ang = offset + 2 * np.pi * k / max(want_holes, 1)
            hx, hy = cx + ring * np.cos(ang), cy + ring * np.sin(ang)
            hr = r * rng.uniform(0.13, 0.18)
            canvas &= ~_blob(size, (hx, hy), hr, rng, wobble=0.18, n_points=10)

    return canvas


def generate_shape(size=96, n_components=1, n_holes=0, seed=0, max_tries=60):
    """
    Returns (mask, b0, b1) with (b0, b1) VERIFIED equal to the target,
    or (None, None, None) if the target could not be hit.
    """
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        canvas = _attempt(size, n_components, n_holes, rng)
        if canvas is None:
            continue
        b0, b1 = compute_topology(canvas)
        if (b0, b1) == (n_components, n_holes):
            return canvas, b0, b1
    return None, None, None


def build_dataset(n_per_class, size=96, comps=(1, 2, 3), holes=(0, 1, 2), seed=0):
    """
    Balanced dataset over the (b0, b1) grid.

    Returns:
        X : (N, size, size) float32 in [0, 1]
        y : (N, 2) int64 -- columns are [b0, b1]
    """
    X, y = [], []
    counter = seed * 1_000_000
    n_failed = 0

    for c in comps:
        for h in holes:
            made = 0
            while made < n_per_class:
                counter += 1
                mask, b0, b1 = generate_shape(size, c, h, seed=counter)
                if mask is None:
                    n_failed += 1
                    if n_failed > n_per_class * 200:
                        raise RuntimeError(f"cannot generate b0={c}, b1={h}")
                    continue
                X.append(mask.astype(np.float32))
                y.append((b0, b1))
                made += 1

    return np.stack(X), np.array(y, dtype=np.int64)
