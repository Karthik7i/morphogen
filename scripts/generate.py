"""
Phase 1, Step 1: synthetic 2D shape generator with KNOWN topology.

Every shape is labeled with (b0, b1):
    b0 = number of connected components (foreground blobs)
    b1 = number of holes (first Betti number, in 2D)

Rather than trusting the geometry to "just work", every generated shape is
verified by actually computing its topology from the pixels, and rejected/
retried if it doesn't match the intended target. This means the dataset
labels are guaranteed correct -- important once this feeds a CNN.

Digital-topology note: foreground uses 8-connectivity and background uses
4-connectivity (the standard convention). Using the same connectivity for
both can give inconsistent counts (e.g. a diagonal checkerboard can look
simultaneously connected and disconnected), so they're deliberately different.
"""

import matplotlib
matplotlib.use("Agg")

import numpy as np
from scipy import ndimage
from matplotlib.path import Path
import matplotlib.pyplot as plt

STRUCT_8 = np.ones((3, 3), dtype=int)                    # foreground: 8-connected
STRUCT_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])    # background: 4-connected


def make_blob_mask(size, center, radius, wobble, n_points, rng):
    """An organic (non-circular) filled blob, so a CNN can't cheat by just
    measuring radius instead of learning real topology."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    radii = radius * (1 + wobble * (rng.random(n_points) * 2 - 1))
    xs = center[0] + radii * np.cos(angles)
    ys = center[1] + radii * np.sin(angles)
    path = Path(np.column_stack([xs, ys]))
    yy, xx = np.mgrid[0:size, 0:size]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    return path.contains_points(pts).reshape(size, size)


def compute_topology(mask):
    """Ground-truth (b0, b1) computed directly from pixels."""
    _, b0 = ndimage.label(mask, structure=STRUCT_8)

    bg = ~mask
    labeled_bg, _ = ndimage.label(bg, structure=STRUCT_4)
    border = (set(labeled_bg[0, :]) | set(labeled_bg[-1, :]) |
              set(labeled_bg[:, 0]) | set(labeled_bg[:, -1]))
    border.discard(0)
    all_labels = set(np.unique(labeled_bg)) - {0}
    holes = all_labels - border  # background components NOT touching the edge

    return int(b0), int(len(holes))


def _try_generate(size, n_components, n_holes_total, rng):
    canvas = np.zeros((size, size), dtype=bool)
    centers = []
    attempts = 0
    while len(centers) < n_components and attempts < 300:
        attempts += 1
        cx = rng.uniform(size * 0.22, size * 0.78)
        cy = rng.uniform(size * 0.22, size * 0.78)
        r = rng.uniform(size * 0.09, size * 0.16)
        if all(np.hypot(cx - ex, cy - ey) > (r + er) * 1.5 for ex, ey, er in centers):
            centers.append((cx, cy, r))
    if len(centers) < n_components:
        return None

    for cx, cy, r in centers:
        canvas |= make_blob_mask(size, (cx, cy), r, wobble=0.25, n_points=14, rng=rng)

    holes_left = n_holes_total
    for i, (cx, cy, r) in enumerate(centers):
        n_here = holes_left // (n_components - i)
        holes_left -= n_here
        for _ in range(n_here):
            hr = r * rng.uniform(0.18, 0.32)
            angle = rng.uniform(0, 2 * np.pi)
            dist = r * rng.uniform(0, 0.25)
            hx, hy = cx + dist * np.cos(angle), cy + dist * np.sin(angle)
            hole = make_blob_mask(size, (hx, hy), hr, wobble=0.2, n_points=10, rng=rng)
            canvas &= ~hole

    return canvas


def generate_shape(size, n_components, n_holes_total, seed, max_tries=40):
    """Returns (mask, b0, b1) where (b0, b1) are VERIFIED, not assumed.
    Returns (None, None, None) if it couldn't hit the target after max_tries."""
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        canvas = _try_generate(size, n_components, n_holes_total, rng)
        if canvas is None:
            continue
        b0, b1 = compute_topology(canvas)
        if b0 == n_components and b1 == n_holes_total:
            return canvas, b0, b1
    return None, None, None


def build_sample_grid():
    size = 96
    configs = [(c, h) for c in [1, 2, 3] for h in [0, 1, 2]]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))

    passed = 0
    for idx, (c, h) in enumerate(configs):
        canvas, b0, b1 = generate_shape(size, c, h, seed=idx)
        ax = axes[idx // 3, idx % 3]
        if canvas is not None:
            ax.imshow(canvas, cmap="gray_r")
            ax.set_title(f"target b0={c},b1={h}  |  measured b0={b0},b1={b1}", fontsize=9)
            passed += 1
        else:
            ax.set_title(f"FAILED target b0={c},b1={h}", fontsize=9, color="red")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("/home/claude/topology_project/sample_grid.png", dpi=130)
    print(f"Success rate: {passed}/{len(configs)}")


if __name__ == "__main__":
    build_sample_grid()
