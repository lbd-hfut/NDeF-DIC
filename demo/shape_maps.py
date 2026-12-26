"""World Z and signed reference-normal residuals in matched orthographic views."""

import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize

if __package__:
    from .surfaces import discs, frames, geometry
else:
    from surfaces import discs, frames, geometry

POSITIVE = np.array([2, 5, 10, 15, 20, 30, 50, 75, 100])
LEVELS = np.r_[-POSITIVE[::-1], POSITIVE]


def signed_error(truth, recovered, normals):
    """Return micrometres. Keep the original normal orientation in every view."""
    if truth.shape != recovered.shape or truth.shape != normals.shape:
        raise ValueError("Reference coordinates and normals must correspond point for point")
    if not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5):
        raise ValueError("Expected unit reference normals")
    return np.einsum("ij,ij->i", recovered - truth, normals) * 1000


def error_palette():
    cm = ListedColormap(colormaps["RdBu_r"](np.linspace(0.01, 0.99, len(LEVELS) - 1)))
    cm.set_bad("#ee72c0")
    return ScalarMappable(BoundaryNorm(LEVELS, cm.N, clip=True), cm)


def visible_samples(cloud, rot, keep, center, scale, size):
    # Resolve overlaps by depth before choosing the closest sample on the visible
    # sheet. Never average errors across pixels or transfer colours from the back.
    xyz, normals, radii = cloud
    ids = np.flatnonzero(keep & np.isfinite(xyz).all(1))
    q = xyz[ids] @ rot.T * scale
    q[:, :2] += (size - 1) * 0.5 - center * scale
    depth, fragments, _ = discs(
        q, normals[ids] @ rot.T, np.minimum(radii[ids] * scale, 0.035 * (size - 1)), size
    )
    score = np.full(size**2, -np.inf, dtype=np.float32)
    index = np.full(size**2, -1, dtype=int)
    for idx, src, z, w in fragments:
        rank = w - 2 * np.maximum(depth[idx] - z, 0)
        np.maximum.at(score, idx, rank)
        front = rank == score[idx]
        index[idx[front]] = ids[src[front]]
    index = index.reshape(size, size)
    return index, index >= 0


def samples(points):
    valid = np.isfinite(points).all(1)
    normals = np.zeros_like(points)
    radius = np.zeros(len(points))
    normals[valid], radius[valid] = geometry(points[valid].astype(float))
    return points, normals, radius


def paint(samples, values, palette):
    idx, visible = samples
    rgb = np.full((*idx.shape, 3), 255, np.uint8)
    rgb[visible] = palette.to_rgba(values[idx[visible]], bytes=True)[:, :3]
    return rgb


def views(truth, recovered, normals, surround, size=500):
    error = signed_error(truth, recovered, normals)
    colors = error_palette()
    height = ScalarMappable(Normalize(*np.percentile(truth[:, 2], [0, 100]), clip=True), "viridis")
    valid = np.isfinite(error)
    if not valid.any():
        raise ValueError("No finite reference intersections")
    union = np.vstack((truth, recovered[valid]))
    rotations = frames()
    planes = [union @ rot[:2].T for rot in rotations]
    scale = (size - 1) * 0.925 / max(np.ptp(xy, axis=0).max() for xy in planes)
    source, solution = samples(truth), samples(recovered)
    rows = []
    for rot, xy in zip(rotations, planes):
        center = (xy.min(0) + xy.max(0)) * 0.5
        keep = (normals @ rot[2] > 0) if surround else np.ones(len(truth), bool)
        left = visible_samples(source, rot, keep, center, scale, size)
        right = visible_samples(solution, rot, keep, center, scale, size)
        rows.append(
            [
                paint(left, truth[:, 2], height),
                paint(right, recovered[:, 2], height),
                paint(left, error, colors),
            ]
        )
    return rows, scale, height, error
