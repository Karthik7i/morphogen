#!/usr/bin/env bash
# Project bootstrap: Python 3.12 venv + deps + repo scaffold.
# Usage:  bash setup.sh
# Safe to re-run.

set -euo pipefail

PROJECT="${PROJECT:-morphogen}"   # override: PROJECT=bettiforge bash setup.sh
PYVER="3.12"

say() { printf "\n\033[1;36m==> %s\033[0m\n" "$1"; }
die() { printf "\n\033[1;31mERROR: %s\033[0m\n" "$1" >&2; exit 1; }

# ---------------------------------------------------------------- 1. Python
say "Checking for Python ${PYVER}"
if ! command -v "python${PYVER}" >/dev/null 2>&1; then
  command -v brew >/dev/null 2>&1 || die \
    "Homebrew not found. Install it from https://brew.sh then re-run this script."
  say "Installing Python ${PYVER} via Homebrew (leaving system Python 3.9 untouched)"
  brew install "python@${PYVER}"
  command -v "python${PYVER}" >/dev/null 2>&1 || die \
    "python${PYVER} still not on PATH. Try: brew link python@${PYVER}"
fi
echo "Found: $(python${PYVER} --version)"

# ---------------------------------------------------------------- 2. Project
say "Creating project '${PROJECT}'"
mkdir -p "${PROJECT}"
cd "${PROJECT}"

mkdir -p "${PROJECT}"/{models,viz} scripts data outputs tests
touch "${PROJECT}/__init__.py" "${PROJECT}/models/__init__.py" "${PROJECT}/viz/__init__.py"

# ---------------------------------------------------------------- 3. venv
say "Creating virtual environment"
[ -d .venv ] || "python${PYVER}" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
echo "venv Python: $(python --version)"

# ---------------------------------------------------------------- 4. Deps
say "Installing dependencies (torch is large — this may take a few minutes)"
python -m pip install --upgrade pip --quiet

cat > requirements.txt <<'EOF'
torch
torchvision
numpy
scipy
scikit-image
scikit-learn
matplotlib
diffusers
datasets
networkx
jupyter
pytest
EOF

python -m pip install -r requirements.txt

# ---------------------------------------------------------------- 5. Scaffold
say "Writing scaffold files"

cat > .gitignore <<'EOF'
.venv/
__pycache__/
*.py[cod]
data/
outputs/
.DS_Store
.ipynb_checkpoints/
*.pt
*.ckpt
*.safetensors
EOF

cat > README.md <<EOF
# ${PROJECT}

Predict, generate, compare, and visualize the topology of shapes.

CNN predicts topological invariants -> diffusion model generates new shapes
conditioned on a target topology.

## Phases
1. **2D images** — shapes with holes/loops. Labels: \`b0\` (connected
   components), \`b1\` (holes). *In progress.*
2. **3D meshes / point clouds** — adds \`b2\` (enclosed voids).
3. **Abstract graphs / simplicial complexes.**

\`${PROJECT}/topology.py\` is the shared core: ground-truth topology is
*computed from the data*, never assumed from how a shape was constructed.
Component counting generalizes from pixels to voxels to graph nodes, so the
verifier stays one module across all three phases.

## Setup
\`\`\`bash
source .venv/bin/activate
pytest -q
\`\`\`

## Status
- [ ] 1.1 shape generator + topology verifier
- [ ] 1.2 CNN topology predictor
- [ ] 1.3 diffusion generator (conditioned on target topology)
- [ ] 1.4 comparison + visualization
EOF

# ---------------------------------------------------------------- 6. Verify
say "Verifying install"
python - <<'EOF'
import platform, torch, numpy, scipy
print(f"python  {platform.python_version()}")
print(f"torch   {torch.__version__}")
print(f"numpy   {numpy.__version__}")
print(f"scipy   {scipy.__version__}")
mps = torch.backends.mps.is_available()
print(f"MPS GPU acceleration: {mps}")
if not mps:
    print("  (falling back to CPU — fine for this project's scale)")
EOF

# ---------------------------------------------------------------- 7. Git
say "Initializing git"
if [ ! -d .git ]; then
  git init -q
  git add -A
  git -c user.email=you@example.com -c user.name="setup" \
      commit -qm "Initial scaffold: project structure, deps, gitignore" || true
fi

say "Done. Next:"
cat <<EOF

  cd ${PROJECT}
  source .venv/bin/activate

The venv is NOT active in your shell yet — the line above activates it.

EOF
