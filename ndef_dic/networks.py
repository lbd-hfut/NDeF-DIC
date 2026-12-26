import itertools
import math

import torch
from torch import nn


class Mapping(nn.Module):
    def __init__(self, points):
        super().__init__()

        self.register_buffer("origin", points.mean(0))
        self.register_buffer("scale", points.std(0).clamp_min(1.0))
        layers = []
        for i in range(4):
            linear = nn.Linear(points.shape[1] if i == 0 else 48, 48)
            bound = 1 / math.sqrt(3 * points.shape[1]) if i == 0 else math.sqrt(6 / 48)
            nn.init.uniform_(linear.weight, -bound, bound)
            layers.append(linear)
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(48, 1)
        nn.init.normal_(self.head.weight, std=1e-4)
        nn.init.zeros_(self.head.bias)

    def offset(self, x, n):
        h = (x - self.origin) / self.scale
        for i, layer in enumerate(self.layers):
            h = torch.sin(layer(h) * (10.0 if i == 0 else 1.0))
        a = self.head(h)
        return a * n

    def forward(self, x, n):
        return x + self.offset(x, n)


class NormalResidual(nn.Module):
    """Two single-scale normal branches with progressive residual activation."""

    def __init__(self, points):
        super().__init__()

        self.coarse = Mapping(points)
        self.detail = Mapping(points)
        self.register_buffer("gate", torch.tensor(0.0))

    def progress(self, fraction):
        a = max(0.0, min(1.0, (fraction - 0.20) / 0.35))
        self.gate.fill_(a * a * (3 - 2 * a))

    def offset(self, x, n):
        return self.coarse.offset(x, n) + self.gate * 0.35 * self.detail.offset(x, n)

    def forward(self, x, n):
        return x + self.offset(x, n)


class Displacement(nn.Module):
    """Shared single-scale SIREN. All three input axes use the same length in mm."""

    def __init__(self, center, extent, amplitude):
        super().__init__()
        self.register_buffer("coord_center", center.detach().reshape(1, 3))
        self.register_buffer("coord_scale", extent.amax().expand(1, 3).clone().clamp_min(1e-8))
        self.register_buffer("amplitude", torch.as_tensor(amplitude, dtype=torch.float32))
        dims = [3, 32, 32, 32, 32, 32, 3]
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in itertools.pairwise(dims)])
        for i, layer in enumerate(self.layers):
            n = layer.in_features
            bound = 1 / n if i == 0 else math.sqrt(6 / n)
            nn.init.uniform_(layer.weight, -bound, bound)
            nn.init.uniform_(layer.bias, -1 / math.sqrt(n), 1 / math.sqrt(n))
        nn.init.normal_(self.layers[-1].weight, std=1e-5)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        h = (x - self.coord_center) / self.coord_scale
        for i, layer in enumerate(self.layers[:-1]):
            h = torch.sin(layer(h) * (5.0 if i == 0 else 1.0))
        return self.layers[-1](h) * self.amplitude
