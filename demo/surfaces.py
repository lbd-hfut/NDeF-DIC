"""Orthographic rendering of sampled reference surfaces without a simulator mesh."""

import numpy as np
from scipy.spatial import cKDTree


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def frames():
    """Rows are right, up and toward the viewer. World Y points up in front view."""
    yaw, elev = np.deg2rad([43, 28])
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
    eye = np.array([np.sin(yaw) * np.cos(elev), np.sin(elev), np.cos(yaw) * np.cos(elev)])
    return np.eye(3), np.stack([right, np.cross(eye, right), eye])


def geometry(x):
    # Estimate tangent planes independently, including on the reconstructed side.
    dist, j = cKDTree(x).query(x, k=16, workers=4)
    local = x[j]
    local -= local.mean(1, keepdims=True)
    normals = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 0]
    radius = dist[:, -1] * 0.86
    return normals, np.clip(radius, *np.percentile(radius, [10, 90]))


def discs(q, n, r, size):
    """Depth-test finite tangent discs, blending normals only within the visible layer."""
    n = np.where(n[:, 2:] < 0, -n, n)
    # At grazing incidence give each disc at least a subpixel footprint.
    normal_z = np.maximum(n[:, 2], 0.5 / r)
    radius = int(np.ceil(r.max()))
    delta = np.arange(-radius, radius + 1)
    dx, dy = np.meshgrid(delta, delta)
    delta = np.stack([dx.ravel(), dy.ravel()], 1)
    delta = delta[(delta**2).sum(1) <= (radius + 1) ** 2]
    depth = np.full(size**2, -np.inf, dtype=np.float32)
    pixels = []
    for start in range(0, len(q), 1024):
        s = slice(start, start + 1024)
        xy = q[s, :2]
        uv = np.rint(xy).astype(int)[:, None] + delta[None]
        offset = uv - xy[:, None]
        dz = -np.einsum("bij,bj->bi", offset, n[s, :2]) / normal_z[s, None]
        d2 = (np.einsum("bij,bij->bi", offset, offset) + dz**2) / r[s, None] ** 2
        i, j = np.nonzero(d2 < 1)
        x, y = uv[i, j].T
        idx = y * size + x
        z = q[start + i, 2] + dz[i, j]
        np.maximum.at(depth, idx, z)
        pixels.append(
            (
                idx.astype("i4"),
                (start + i).astype("i4"),
                z.astype("f4"),
                (1 - d2[i, j]).astype("f4"),
            )
        )
    return depth, pixels, n


def render(q, n, r, size):
    depth, pixels, n = discs(q, n, r, size)
    acc = np.zeros((3, size**2))
    for idx, src, z, w in pixels:
        w = w**2 * np.exp(-np.maximum(0, depth[idx] - z) / 0.55)
        for k in range(3):
            acc[k] += np.bincount(idx, weights=w * n[src, k], minlength=size**2)
    hit = np.isfinite(depth)
    view = unit(acc[:, hit].T)
    rgb = np.full((size**2, 3), 255, np.uint8)
    rgb[hit] = shade(view)
    return rgb.reshape(size, size, 3)


def shade(view):
    """Shared satin teal finish for measured samples and specimen previews."""
    light = unit(np.array([-0.54, 0.69, 0.54]))
    half = unit(light + np.array([0, 0, 1]))
    diffuse = np.maximum(0, view @ light)
    fill = np.maximum(0, view @ unit(np.array([0.6, 0.35, 0.28])))
    gloss = np.maximum(0, view @ half) ** 24
    rim = (1 - view[:, 2].clip(0, 1)) ** 3
    color = (
        np.array([16, 52, 74]) + np.outer(diffuse, [75, 138, 129]) + np.outer(fill, [25, 44, 52])
    )
    color += np.outer(gloss, [96, 65, 46]) + np.outer(rim, [36, 47, 41])
    return np.clip(color, 0, 255).astype(np.uint8)


def comparison(truth, recovered, size=600):
    """Return two rows of two equally scaled views plus the pixels per mm."""
    if truth.shape != recovered.shape or truth.ndim != 2 or truth.shape[1] != 3:
        raise ValueError("Expected corresponding N x 3 reference positions")
    clouds = [x[np.isfinite(x).all(1)].astype(float) for x in (truth, recovered)]
    if min(map(len, clouds)) < 16:
        raise ValueError("Too few reference samples for rendering")
    geom = [geometry(x) for x in clouds]
    rotations = frames()
    bounds = []
    for rotation in rotations:
        both = np.vstack(clouds) @ rotation.T
        bounds.append((both.min(0), both.max(0)))
    scale = (size - 1) * 0.91 / max((hi - lo)[:2].max() for lo, hi in bounds)
    images = []
    for rotation, (lo, hi) in zip(rotations, bounds):
        row = []
        for x, (n, r) in zip(clouds, geom):
            q = (x @ rotation.T - (lo + hi) / 2) * scale + (size - 1) / 2
            radius = np.minimum(r * scale, 0.04 * (size - 1))
            row.append(render(q, n @ rotation.T, radius, size))
        images.append(row)
    return images, scale
