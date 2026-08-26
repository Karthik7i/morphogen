"""
Ground-truth topology, computed from data -- never assumed from construction.

This is the root module of the project. Every phase depends on it:

    Phase 1 (2D images)  -> b0 = components,  b1 = holes
    Phase 2 (3D voxels)  -> b0 = components,  b1 = tunnels,  b2 = enclosed voids
    Phase 3 (graphs)     -> b0 = components,  b1 = independent cycles

The reason it stays one module is that all three reduce to connected-component
counting on some notion of adjacency. Only the adjacency changes.

DIGITAL TOPOLOGY NOTE
---------------------
Foreground uses 8-connectivity, background uses 4-connectivity. This asymmetry
is the standard convention and it is not cosmetic: if both used 8-connectivity,
a diagonal checkerboard would count as one connected blob whose background is
also connected through the same diagonals, producing hole counts that violate
the Euler relation. Mixing the two makes counts consistent.
"""

import numpy as np
from scipy import ndimage

# Foreground: diagonals count as touching.
STRUCT_8 = np.ones((3, 3), dtype=int)

# Background: only edge-sharing neighbours count as touching.
STRUCT_4 = np.array([[0, 1, 0],
                     [1, 1, 1],
                     [0, 1, 0]], dtype=int)


def count_components(mask, structure=STRUCT_8):
    """Number of connected foreground components (b0)."""
    _, n = ndimage.label(mask, structure=structure)
    return int(n)


def count_holes(mask):
    """
    Number of holes (b1) in a 2D binary mask.

    A hole is a background component that does NOT touch the image border.
    Background touching the border is the outside world, not a hole -- this is
    why an unbounded background region must be excluded explicitly.
    """
    labeled_bg, _ = ndimage.label(~mask, structure=STRUCT_4)

    border_labels = set(labeled_bg[0, :]) | set(labeled_bg[-1, :]) \
                  | set(labeled_bg[:, 0]) | set(labeled_bg[:, -1])
    border_labels.discard(0)

    all_labels = set(np.unique(labeled_bg)) - {0}
    return int(len(all_labels - border_labels))


def compute_topology(mask):
    """Returns (b0, b1) measured directly from the pixels."""
    mask = np.asarray(mask, dtype=bool)
    return count_components(mask), count_holes(mask)


def euler_characteristic(mask):
    """
    chi = b0 - b1 for 2D. Provides an independent cross-check: computing chi a
    different way and comparing against b0 - b1 catches connectivity bugs that
    a single method would hide.
    """
    b0, b1 = compute_topology(mask)
    return b0 - b1


# --- Phase 3 preview: the same idea on graphs -------------------------------
def graph_topology(n_nodes, edges):
    """
    (b0, b1) for an undirected graph.

    b0 = connected components
    b1 = independent cycles = E - V + b0  (the cyclomatic number)

    Included now to make the point that the Phase 1 CNN is learning a quantity
    that is well defined on graphs too -- the representation changes, the
    target does not.
    """
    parent = list(range(n_nodes))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv

    b0 = len({find(i) for i in range(n_nodes)})
    b1 = len(edges) - n_nodes + b0
    return b0, b1
