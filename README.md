# Topology + Diffusion/CNN Project

Predict, create, compare, and visualize the topology of shapes, across three
representations, built in phases:

1. **2D images** — shapes with holes/loops (Phase 1, in progress)
2. **3D meshes / point clouds** (Phase 2)
3. **Abstract graphs / simplicial complexes** (Phase 3)

## Phase 1 plan (2D images)
1. `generate.py` — synthetic shape generator with *verified* ground-truth
   topology: `b0` (connected components) and `b1` (holes), computed via
   digital-topology connected-component analysis (8-connected foreground,
   4-connected background — the standard convention that keeps Euler-style
   counts consistent).
2. CNN — predicts `(b0, b1)` from a shape image.
3. Small diffusion model — generates new shapes conditioned on a target `(b0, b1)`.
4. Comparison + visualization tooling — generated vs. target overlays, accuracy
   plots, an interactive browser.

## Environment note
This sandbox is CPU-only with no access to pretrained weights (no Hugging Face
Hub reachability), so the CNN/diffusion models built here will be small,
from-scratch, toy-scale — enough to prove the pipeline genuinely works, not
production-quality generation. Code is written plainly enough to port to a
GPU environment later if we want to scale up.

## Status
- [x] Phase 1.1 — shape generator + topology verifier
- [ ] Phase 1.2 — CNN topology predictor
- [ ] Phase 1.3 — toy diffusion generator
- [ ] Phase 1.4 — comparison + visualization
- [ ] Phase 2 — 3D meshes/point clouds
- [ ] Phase 3 — abstract graphs
