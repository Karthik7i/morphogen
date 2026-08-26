"""
Tests for the topology core.

These use hand-built shapes whose (b0, b1) is obvious by inspection. If this
module is wrong, every label in the dataset is wrong and the CNN learns
nonsense -- so it is tested against ground truth we can reason about directly,
not against the generator (which would be circular).
"""

import numpy as np
import pytest

from morphogen.topology import compute_topology, euler_characteristic, graph_topology
from morphogen.shapes2d import generate_shape


def test_empty_image():
    assert compute_topology(np.zeros((20, 20), bool)) == (0, 0)


def test_single_square():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    assert compute_topology(m) == (1, 0)


def test_square_with_one_hole():
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    m[9:11, 9:11] = False
    assert compute_topology(m) == (1, 1)


def test_two_separate_squares():
    m = np.zeros((20, 30), bool)
    m[5:15, 2:10] = True
    m[5:15, 18:26] = True
    assert compute_topology(m) == (2, 0)


def test_annulus_touching_border_is_still_one_hole():
    """A shape spanning the full image: its interior hole must still count,
    while the outside background must not."""
    m = np.ones((20, 20), bool)
    m[8:12, 8:12] = False
    assert compute_topology(m) == (1, 1)


def test_background_notch_from_edge_is_not_a_hole():
    """A bite taken out of the edge connects to the outside -- not a hole.
    This is the case a naive 'count background regions' implementation fails."""
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    m[9:11, 5:10] = False  # notch open to the left edge of the square
    b0, b1 = compute_topology(m)
    assert b1 == 0


def test_diagonal_connectivity():
    """Two pixels touching only at a corner are ONE component under
    8-connectivity. This is the convention the whole project relies on."""
    m = np.zeros((10, 10), bool)
    m[4, 4] = True
    m[5, 5] = True
    assert compute_topology(m)[0] == 1


def test_euler_characteristic_matches():
    m = np.zeros((30, 30), bool)
    m[3:12, 3:12] = True
    m[6:9, 6:9] = False
    m[18:27, 18:27] = True
    b0, b1 = compute_topology(m)
    assert (b0, b1) == (2, 1)
    assert euler_characteristic(m) == b0 - b1 == 1


@pytest.mark.parametrize("c", [1, 2, 3])
@pytest.mark.parametrize("h", [0, 1, 2])
def test_generator_labels_are_truthful(c, h):
    """The generator must never return a shape whose measured topology
    disagrees with its label."""
    mask, b0, b1 = generate_shape(size=64, n_components=c, n_holes=h, seed=c * 10 + h)
    assert mask is not None, f"failed to generate b0={c}, b1={h}"
    assert (b0, b1) == (c, h)
    assert compute_topology(mask) == (c, h)


def test_graph_topology_tree_and_cycle():
    # path graph: no cycles
    assert graph_topology(4, [(0, 1), (1, 2), (2, 3)]) == (1, 0)
    # triangle: one cycle
    assert graph_topology(3, [(0, 1), (1, 2), (2, 0)]) == (1, 1)
    # two disjoint triangles
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    assert graph_topology(6, edges) == (2, 2)
