"""Regression networks: a feature extractor followed by one linear layer W."""
import torch
from torch import nn


class MLP(nn.Module):
    """ReLU MLP for state-based regression.

    `arch` is "<depth>-<width>-R", e.g. "3-256-R" for three hidden layers of 256 units.
    `get_feature` returns the last-layer features h(x); the prediction is W h(x) + b.
    """

    def __init__(self, in_dim: int, out_dim: int, arch: str = "3-256-R"):
        super().__init__()
        depth, width, activation = arch.split("-")
        if activation != "R":
            raise ValueError(f"only ReLU ('R') is supported, got {arch!r}")
        layers = []
        for _ in range(int(depth)):
            layers += [nn.Linear(in_dim, int(width)), nn.ReLU()]
            in_dim = int(width)
        self.feature_map = nn.Sequential(*layers)
        self.W = nn.Linear(in_dim, out_dim)

    def get_feature(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_map(x)

    def project(self, feature: torch.Tensor) -> torch.Tensor:
        return self.W(feature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.get_feature(x))


class ConvEncoder(nn.Module):
    """Four-layer CNN for stacked 84x84 frames (the DrQ-v2 encoder). Outputs a flat 39,200-d vector."""

    repr_dim = 32 * 35 * 35

    def __init__(self, in_channels: int = 9):
        super().__init__()
        self.convnet = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (B, C, 84, 84) pixel values in [0, 255]."""
        return self.convnet(obs / 255.0 - 0.5).flatten(start_dim=1)


class VisualPolicy(nn.Module):
    """Policy head on top of ConvEncoder: a 50-d trunk, a 3-layer ReLU MLP and one linear layer W.

    `get_feature` returns the output of the MLP, i.e. the last-layer features h; the prediction
    is W h + b, an action before tanh squashing.
    """

    def __init__(self, repr_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(repr_dim, 50), nn.LayerNorm(50), nn.Tanh())
        self.policy = nn.Sequential(
            nn.Linear(50, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        self.W = nn.Linear(hidden_dim, action_dim)

    def get_feature(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.policy(self.trunk(encoded))

    def project(self, feature: torch.Tensor) -> torch.Tensor:
        return self.W(feature)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.project(self.get_feature(encoded))
