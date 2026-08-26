# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this project is

Predict, generate, compare, and visualize the **topology** of shapes.
CNN predicts topological invariants; a diffusion model generates shapes
conditioned on a target topology.

Phases: **2D images** (current) → 3D meshes/point clouds → abstract graphs.

Labels throughout:
- `b0` — number of connected components
- `b1` — number of holes (first Betti number)

## Non-negotiable invariants

These were established deliberately. Breaking them silently corrupts every
result downstream, so change them only with explicit discussion.

### 1. Topology is MEASURED, never assumed

`morphogen/topology.py` computes `(b0, b1)` from pixels. The generator asks for
a target, builds a candidate, measures it, and **rejects on mismatch**. Never
"optimize" this by trusting construction to imply the label — the whole
reliability of the dataset rests on measurement.

### 2. Connectivity convention is asymmetric on purpose

Foreground uses **8-connectivity**, background uses **4-connectivity**.
This is the standard digital-topology convention. Making them match looks
like a tidy-up and produces counts that violate the Euler relation
(a diagonal checkerboard becomes simultaneously connected and disconnected).

### 3. Label leaks must stay closed

`scripts/check_leaks.py` verifies that no trivial image statistic predicts the
labels. Three leaks were found by measurement, not by reading code:

| leak | cause | status |
|---|---|---|
| hole count from area (`+0.61`) | blob radius scaled with hole count | fixed — radius independent of holes |
| component count from area (`+0.89`) | n blobs ≈ n× area | fixed — radius shrinks as `n^-0.45` |
| component count from bbox (`+0.58`) | 3 blobs genuinely spread wider | intrinsic, tracked not fixed |

**Run `python scripts/check_leaks.py` after ANY change to `shapes2d.py`.**
It exits nonzero on artifact leaks. A CNN that exploits a leak reports high
accuracy while having learned nothing about topology, and the failure only
surfaces much later on real data.

### 4. Don't use global average pooling in the topology head

This is a counting task. GAP discards the spatial evidence separating "one big
blob" from "three small ones", leaving the head to infer count from mean
activation. `cnn.py` flattens a small spatial grid instead. See its docstring.

## Expected behaviour when training

`b0` should saturate quickly; `b1` should lag. Holes are non-local — the
network must establish that a background region is *enclosed*. **If `b1`
accuracy matches `b0` immediately, suspect a leak and run the leak checker**
before celebrating.

Known limitation: at 96px, holes in 3-component shapes are only a few pixels
wide because area compensation shrinks those blobs. If `b1` stalls around
0.6–0.7 while `b0` is near 1.0, the cause is likely resolution, not
architecture. Raise `--size` before redesigning the model.

## Commands

```bash
pytest -q                                    # 10 tests, all must pass
python scripts/check_leaks.py                # must print PASS
python scripts/train_cnn.py --epochs 20      # trains, saves best by exact acc
```

## Environment

macOS, Apple Silicon, Python 3.12 in `.venv`. Torch uses the **MPS** backend
(`pick_device()` in `models/cnn.py`). CUDA is not available; don't add
CUDA-specific code. `.venv/` is gitignored and must never be committed.

## Style

- Small, from-scratch, readable implementations. No pretrained weights.
- Comments explain *why*, especially where a choice looks wrong but isn't
  (asymmetric connectivity, no GAP, area compensation).
- Design 2D code so the 3D and graph phases can reuse it. `topology.py` is
  shared core — component counting generalizes from pixels to voxels to nodes.
