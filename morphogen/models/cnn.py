"""
Topology predictor: image -> (b0, b1).

Two classification heads on a shared trunk. Classification rather than
regression because the targets are small non-negative integers, and because
"predicted 1.6 holes" is not a meaningful object -- we want a distribution over
counts and an accuracy we can read directly.

WHY NOT GLOBAL AVERAGE POOLING
------------------------------
GAP is the reflexive choice, but this is a counting task. Averaging discards
the spatial evidence that distinguishes "one big blob" from "three small ones",
leaving the head to infer count from mean activation intensity -- a fragile
proxy. A small flattened spatial grid keeps the layout, and since inputs are a
fixed size we lose nothing by flattening.

EXPECTED DIFFICULTY GAP
-----------------------
b1 should be markedly harder than b0. Components are a local property -- a
filter that fires on "blob" gets you most of the way. A hole is non-local: the
network must determine that a background region is *enclosed*, which requires
integrating information around a full loop. Expect b0 accuracy to saturate
early while b1 lags. If b1 tracks b0 exactly, be suspicious of a leak (e.g.
blob size correlating with hole count).
"""

import torch
import torch.nn as nn

# Label offsets: b0 starts at 1 (a shape has at least one component),
# b1 starts at 0. Class index = value - offset.
B0_OFFSET = 1
B1_OFFSET = 0


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class TopologyCNN(nn.Module):
    def __init__(self, image_size=96, n_b0=3, n_b1=3, width=32, dropout=0.3):
        super().__init__()
        self.image_size = image_size
        self.n_b0, self.n_b1 = n_b0, n_b1

        self.trunk = nn.Sequential(
            _block(1, width),           # /2
            _block(width, width * 2),   # /4
            _block(width * 2, width * 2),  # /8
            _block(width * 2, width * 4),  # /16
        )

        # Determine the flattened size empirically rather than by hand --
        # hardcoded shape arithmetic is the classic silent bug here.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, image_size, image_size)
            n_flat = self.trunk(dummy).flatten(1).shape[1]

        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(n_flat, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head_b0 = nn.Linear(256, n_b0)
        self.head_b1 = nn.Linear(256, n_b1)

    def forward(self, x):
        z = self.shared(self.trunk(x))
        return self.head_b0(z), self.head_b1(z)

    @torch.no_grad()
    def predict(self, x):
        """Returns (b0, b1) as actual counts, not class indices."""
        self.eval()
        l0, l1 = self(x)
        return (l0.argmax(1) + B0_OFFSET, l1.argmax(1) + B1_OFFSET)


def pick_device(prefer="auto"):
    """MPS on Apple Silicon, else CUDA, else CPU."""
    if prefer != "auto":
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
