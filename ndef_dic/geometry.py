"""Smooth Cartesian base and progressive normal residual. No evaluation data or global chart."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


def smooth_jets(points, observers, affinity=None):
    """Local polynomial low-pass fit with a fixed physical support inferred from point density.

    A quartic fit reproduces curved trends over a wider window than a quadratic.
    All fits share the same physical bandwidth, with compact, continuously tapered kernels.
    """
    tree = cKDTree(points)
    near = tree.query(points, 13, workers=6)[0][:, -1]
    spacing = np.median(near) / math.sqrt(12 / math.pi)
    fit_radius = 11.5 * spacing
    support = 9.0 * spacing
    cell = 3.1 * spacing
    # Thin only chart centres. Choose a representative near the centre of each voxel.
    bins = (points - points.min(0)) / cell
    vox = np.floor(bins)
    order = np.argsort(np.sum((bins - vox - 0.5) ** 2, 1))
    ids = order[np.unique(vox[order], axis=0, return_index=True)[1]]
    area = np.clip((near / np.median(near)) ** 2, 0.4, 2.5)
    centers = points[ids]
    counts = tree.query_ball_point(centers, fit_radius, return_length=True, workers=6)
    if affinity is not None:
        good = counts >= 32
        centers, ids, counts = centers[good], ids[good], counts[good]
    if counts.min() < 32:
        raise ValueError("A local fit has fewer than 32 samples")
    k = int(counts.max())
    dist, idx = tree.query(centers, k, workers=6)
    w = np.maximum(1 - (dist / fit_radius) ** 2, 0) ** 3 * area[idx]
    if affinity is not None:
        w *= affinity(ids, idx)
    q = (points[idx] - centers[:, None]) / fit_radius
    mean = (w[:, :, None] * q).sum(1) / w.sum(1)[:, None]
    delta = q - mean[:, None]
    cov = delta.transpose(0, 2, 1) @ (w[:, :, None] * delta)
    _val, vec = np.linalg.eigh(cov)
    n = vec[:, :, 0]
    n *= np.where((n * observers[ids]).sum(1) < 0, -1.0, 1.0)[:, None]
    u = vec[:, :, 2]
    v = np.cross(n, u)
    basis = np.stack([u, v, n], 1)
    results = []
    for start in range(0, len(ids), 192):
        sel = slice(start, start + 192)
        x, y, z = (q[sel] @ basis[sel].transpose(0, 2, 1)).transpose(2, 0, 1)
        # ascending total degree; within each degree from x^d to y^d
        X = np.stack([x ** (d - i) * y**i for d in range(5) for i in range(d + 1)], -1)
        weights = w[sel]
        robust = weights
        ridge = np.diag([1e-9] * 6 + [1e-6] * 4 + [1e-5] * 5)
        for _ in range(4):
            W = X.transpose(0, 2, 1) * robust[:, None]
            coef = np.linalg.solve(W @ X + ridge, W @ z[..., None])[..., 0]
            diff = (X @ coef[..., None])[..., 0] - z
            robust = weights / np.sqrt(1 + (diff * fit_radius / 0.06) ** 2)
        results.append(coef)
    return {
        "center": centers,
        "frame": basis,
        "coeff": np.concatenate(results),
        "support": support,
        "fit_radius": fit_radius,
        "spacing": spacing,
        "neighbors": counts,
        "cell": cell,
    }


class SmoothBase:
    def __init__(self, jets, device="cuda"):
        self.device = device
        self.tree = cKDTree(jets["center"])
        self.spacing = float(jets["spacing"])
        self.support = float(jets["support"])
        self.radius = float(jets["fit_radius"])
        self.thickness = jets.get("thickness")
        self.jets = torch.as_tensor(
            np.c_[jets["center"], jets["frame"].reshape(-1, 9), jets["coeff"]],
            device=device,
            dtype=torch.float32,
        )

    def value(self, x, j):
        d = x[..., None, :] - j[..., :3]
        u, v, n = j[..., 3:6], j[..., 6:9], j[..., 9:12]
        a = (d * u).sum(-1) / self.radius
        b = (d * v).sum(-1) / self.radius
        c = j[..., 12:].unbind(-1)
        # Horner evaluation of graph height and its two local partial derivatives.
        p0 = c[0] + a * (c[1] + a * (c[3] + a * (c[6] + a * c[10])))
        p1 = c[2] + a * (c[4] + a * (c[7] + a * c[11]))
        p2 = c[5] + a * (c[8] + a * c[12])
        p3 = c[9] + a * c[13]
        h = p0 + b * (p1 + b * (p2 + b * (p3 + b * c[14])))
        ha = (
            c[1]
            + a * (2 * c[3] + a * (3 * c[6] + a * 4 * c[10]))
            + b * (c[4] + a * (2 * c[7] + a * 3 * c[11]) + b * (c[8] + a * 2 * c[12] + b * c[13]))
        )
        hb = p1 + b * (2 * p2 + b * (3 * p3 + b * 4 * c[14]))
        f = (d * n).sum(-1) - h * self.radius
        grad = n - u * ha[..., None] - v * hb[..., None]
        metric_d = d
        if self.thickness is not None:
            # Ellipsoidal support compresses the blending radius across sheets.
            metric_d = (
                d + ((self.support / self.thickness) ** 2 - 1) * (d * n).sum(-1, keepdim=True) * n
            )
        t = (1 - (d * metric_d).sum(-1) / self.support**2).clamp_min(0.0)
        w = t**4
        denom = w.sum(-1, keepdim=True)
        level = (w * f).sum(-1, keepdim=True) / denom
        dw = -8 / self.support**2 * t**3 * (f - level)
        g = (w[..., None] * grad + dw[..., None] * metric_d).sum(-2) / denom
        scale = g.norm(dim=-1, keepdim=True)
        return level / scale, g / scale

    def links(self, seed, margin):
        # Cache the complete support within a trust region. Outside support weight and derivatives vanish.
        x = seed.detach().cpu().numpy()
        count = self.tree.query_ball_point(x, self.support + margin, return_length=True, workers=6)
        k = int(count.max())
        _, idx = self.tree.query(x, k=k, workers=6)
        return self.jets[torch.as_tensor(idx, device=self.device)]

    def project(self, x, j, iters=3):
        for _ in range(iters):
            f, n = self.value(x, j)
            x = x - f * n
        f, n = self.value(x, j)
        return x, n, f


def tangents(n):
    axis = F.one_hot(n.abs().argmin(-1), 3).to(n)
    u = F.normalize(torch.linalg.cross(n, axis), dim=-1)
    return u, torch.linalg.cross(n, u)


def track_quality(ids, residual):
    """Robust track-level precision proxy. Two-view tracks have little redundancy."""
    count = np.bincount(ids)
    rms = np.sqrt(np.bincount(ids, weights=residual**2) / count)
    scale = max(float(np.median(rms)), 1e-8)
    return np.minimum(1, count / 3) / (1 + (rms / (1.5 * scale)) ** 2)


def _support(xy, weight):
    # A one-sided distribution has a large first moment relative to its RMS
    # projection. Translation, in-plane basis choice and units cancel.
    w = weight / weight.sum(1, keepdims=True)
    mu = (xy * w[..., None]).sum(1)
    length = np.linalg.norm(mu, axis=1)
    inward = mu / np.maximum(length[:, None], 1e-12)
    projection = (xy * inward[:, None]).sum(-1)
    score = length / np.maximum(np.sqrt((w * projection**2).sum(1)), 1e-12)
    t = np.clip((score - 0.25) / 0.45, 0, 1)
    return t * t * (3 - 2 * t), inward


def _refit(x, y, z, weights, inward, initial, noise):
    X = np.stack([x ** (d - i) * y**i for d in range(5) for i in range(d + 1)], -1)
    # Penalize the fourth directional derivative across the missing side.
    # For a homogeneous quartic, evaluating it at the unit vector gives D^4 / 24.
    a, b = inward.T
    v = np.zeros_like(initial)
    v[:, 10:] = np.stack([a ** (4 - i) * b**i for i in range(5)], 1)
    penalty = np.diag([1e-9] * 6 + [1e-6] * 4 + [1e-5] * 5) + 0.015 * v[:, :, None] * v[:, None]
    c = initial
    for k in range(5):
        residual = (X @ c[..., None])[..., 0] - z
        scale = noise * (5 if k == 0 else 2.5)
        robust = weights / (1 + (residual / scale) ** 2)
        W = X.transpose(0, 2, 1) * robust[:, None]
        c = np.linalg.solve(W @ X + penalty, W @ z[..., None])[..., 0]
    # Fade back to the original fit if too few independent samples support 15 terms.
    effective = robust.sum(1) ** 2 / np.maximum((robust**2).sum(1), 1e-20)
    return c, effective


def boundary_jets(points, observers, quality, affinity=None):
    jets = smooth_jets(points, observers, affinity)
    tree = cKDTree(points)
    near = tree.query(points, 13, workers=6)[0][:, -1]
    area = np.clip((near / np.median(near)) ** 2, 0.4, 2.5)
    radius = jets["fit_radius"]
    centers, frames = jets["center"], jets["frame"]
    if affinity is not None:
        center_ids = tree.query(centers)[1]
    # Estimate a common noise scale on local graphs, in units of the fit radius.
    _, idx = tree.query(centers, k=32, workers=6)
    u, v, h = ((points[idx] - centers[:, None]) @ frames.transpose(0, 2, 1) / radius).transpose(
        2, 0, 1
    )
    predicted = sum(
        jets["coeff"][:, (d * (d + 1)) // 2 + i, None] * u ** (d - i) * v**i
        for d in range(5)
        for i in range(d + 1)
    )
    noise = max(1.4826 * np.median(abs(h - predicted)), 1e-7)
    reach = 1.35
    k = int(tree.query_ball_point(centers, reach * radius, return_length=True, workers=6).max())
    gate = np.zeros(len(centers))
    sizes = np.zeros(len(centers))
    for start in range(0, len(centers), 128):
        s = slice(start, start + 128)
        d, ids = tree.query(centers[s], k=k, workers=6)
        xyz = (points[ids] - centers[s, None]) @ frames[s].transpose(0, 2, 1) / radius
        r2 = (d / radius) ** 2
        mass = np.maximum(1 - r2, 0) ** 3 * area[ids]
        if affinity is not None:
            compat = affinity(center_ids[s], ids)
            mass *= compat
        blend, inward = _support(xyz[..., :2], mass)
        active = np.flatnonzero(blend > 0)
        if not len(active):
            continue
        x, y, z = xyz[active].transpose(2, 0, 1)
        # Extend along the estimated edge, leaving the transverse bandwidth fixed.
        across = x * inward[active, 0, None] + y * inward[active, 1, None]
        along = y * inward[active, 0, None] - x * inward[active, 1, None]
        kernel = np.maximum(1 - across**2 - (along / reach) ** 2 - z**2, 0) ** 3
        neighbors = ids[active]
        weights = kernel * area[neighbors] * quality[neighbors]
        if affinity is not None:
            weights *= compat[active]
        j = start + active
        c = jets["coeff"][j]
        fit, effective = _refit(x, y, z, weights, inward[active], c, noise)
        sizes[j] = effective
        gate[j] = blend[active] * np.clip((effective - 20) / 20, 0, 1)
        jets["coeff"][j] = c + gate[j, None] * (fit - c)
    jets.update(
        boundary_gate=gate,
        effective_samples=sizes,
        noise_mm=noise * radius,
        tangent_ratio=reach,
        track_quality=quality,
    )
    return jets
