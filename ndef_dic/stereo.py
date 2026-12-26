"""Extra stereo support for sparse regions, from calibrated reference images alone."""

import hashlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


def unit(x):
    return x / np.linalg.norm(x)


def project(cam, c, p):
    x = p @ cam["R"][c].T + cam["t"][c]
    h = x @ cam["K"][c].T
    return h[:, :2] / h[:, 2:], x[:, 2]


def rectify(cam, images, p, a, b):
    # Align a virtual stereo pair with the baseline. Recenter each crop
    # separately while keeping identical epipolar row coordinates.
    center = cam["camera_centers_world"]
    delta = center[b] - center[a]
    x = unit(delta)
    y = unit(np.cross(cam["R"][a, 2] + cam["R"][b, 2], x))
    R = np.array([x, y, np.cross(x, y)])
    f = cam["K"][[a, b], 0, 0].mean()
    h, w = images[a].shape
    wh = (w, h)
    warped = []
    cx = []
    depth = (p - center[a]) @ R[2]
    mid = np.median(depth)
    cy = h / 2
    bounds = []
    for c in [a, b]:
        z = cam["R"][c, 2] @ R.T
        u = w / 2 - f * z[0] / z[2]
        cx.append(u)
        k = np.array([[f, 0, u], [0, f, cy], [0, 0, 1]])
        M = k @ R @ cam["R"][c].T @ np.linalg.inv(cam["K"][c])
        warped.append(cv2.warpPerspective(images[c], M, wh, flags=cv2.INTER_CUBIC))
    coef = f * np.linalg.norm(delta)
    shift = cx[0] - cx[1]
    lo, hi = np.percentile(depth, [0.05, 99.95])
    pad = max(0.2 * (hi - lo), 0.045 * mid)
    bounds = [int(coef / (hi + pad) + shift) - 2, int(coef / max(mid * 0.45, lo - pad) + shift) + 2]
    return np.stack(warped), bounds, (R, f, cx[0], cy, coef, shift)


@torch.no_grad()
def stereo(images, bounds, scale=1.0, shear=0.0):
    # A row-wise correlation volume. Bidirectional matching and a uniqueness
    # margin reject aliases before sub-pixel interpolation.
    im = torch.as_tensor(images, device="cuda", dtype=torch.float32)
    _, h, w = im.shape
    r = 4
    size = 2 * r + 1
    x = torch.arange(w - 2 * r, device=im.device)
    map_x = (x + r - w / 2) * scale + w / 2
    disp = x[:, None] + r - map_x[None, :]
    if shear or scale != 1:
        yy, xx = torch.meshgrid(
            torch.arange(h, device=im.device), torch.arange(w, device=im.device), indexing="ij"
        )
        xx = (xx - w / 2) * scale + w / 2 + shear * (yy - h / 2)
        grid = torch.stack([2 * xx / (w - 1) - 1, 2 * yy / (h - 1) - 1], -1)
        im[1] = F.grid_sample(im[None, 1:], grid[None], align_corners=True)[0, 0]
    result = []
    for row in range(0, h - 2 * r, 72):
        block = im[:, row : row + 72 + 2 * r - 1].unfold(1, size, 3).unfold(2, size, 1).flatten(-2)
        if not block.numel():
            continue
        v = block - block.mean(-1, keepdim=True)
        norm = v.norm(dim=-1, keepdim=True)
        mask = (block.amin(-1) > 12) & (norm[..., 0] > 160)
        a, b = (v / norm.clamp_min(1) * mask[..., None]).half().unbind()
        corr = torch.bmm(a, b.transpose(1, 2))
        delta = shear * (row + 36 - h / 2)
        invalid = (disp < bounds[0] + delta - abs(shear) * 37) | (
            disp > bounds[1] + delta + abs(shear) * 37
        )
        corr.masked_fill_(invalid[None], -2)
        score, match = corr.max(-1)
        mutual = corr.argmax(1).gather(1, match) == x
        i, j = torch.where(mutual & (score > 0.70) & (match > 0) & (match < len(x) - 1))
        if not len(i):
            continue
        k = match[i, j]
        line = corr[i, j].float()
        peak = score[i, j].float()
        other = line.masked_fill((x[None] - k[:, None]).abs() <= 4, -2).amax(1)
        l = corr[i, j, k - 1].float()
        u = corr[i, j, k + 1].float()
        good = (peak - other > 0.045) & (l > -1) & (u > -1)
        off = 0.5 * (u - l) / (2 * peak - u - l).clamp_min(0.001)
        y = row + 3 * i + r
        d = j + r - map_x[k] - shear * (y - h / 2) - off * scale
        good &= (d >= bounds[0]) & (d <= bounds[1])
        result.append(torch.stack([j + r, y, d, peak], 1)[good])
    if not result:
        return np.empty((0, 4))
    return torch.cat(result).cpu().numpy().astype(float)


def matches(cam, tr, images, a, b, tree, spacing):
    warps, bounds, (R, f, cx, cy, coef, shift) = rectify(cam, images, tr["points3D"], a, b)
    # Vary horizontal foreshortening and shear along the epipolar line.
    trials = [(1.0, 0.0), (1.0, 0.54), (1.0, -0.54), (0.64, 0.0), (1.54, 0.0)]
    x, y, d, corr = np.vstack([stereo(warps, bounds, *args) for args in trials]).T
    depth = coef / (d - shift)
    p = (
        cam["camera_centers_world"][a]
        + (np.c_[(x - cx) / f, (y - cy) / f, np.ones(len(x))] * depth[:, None]) @ R
    )
    # Early thinning per pair to avoid dense runs of nearly identical samples.
    order = np.argsort(-corr)
    take = order[np.unique(np.floor(p[order] / (0.55 * spacing)), axis=0, return_index=True)[1]]
    q = p[take]
    keep = tree.query(q, workers=5)[0] > 1.2 * spacing
    for c in (a, b):
        uv, z = project(cam, c, q)
        i, j = np.rint(uv).astype(int).T
        h, w = tr["roi"][c].shape
        keep &= (
            (z > 0)
            & (i >= 0)
            & (i < w)
            & (j >= 0)
            & (j < h)
            & (tr["roi"][c, j.clip(0, h - 1), i.clip(0, w - 1)] > 0)
        )
    return np.c_[q[keep], corr[take][keep], np.full(keep.sum(), a), np.full(keep.sum(), b)]


def consistent(candidates, p, spacing):
    # Check local sheet support entirely in measurement space. Candidate
    # density alone is insufficient at the edge of a depth jump.
    order = np.argsort(-candidates[:, 3])
    q = candidates[order]
    q = q[np.unique(np.floor(q[:, :3] / (0.72 * spacing)), axis=0, return_index=True)[1]]
    for k in range(3):
        if len(q) < 10:
            return q[:0]
        points = np.vstack([p, q[:, :3]])
        dist, idx = cKDTree(points).query(q[:, :3], k=13, workers=5)
        delta = points[idx[:, 1:]] - q[:, None, :3]
        mu = delta.mean(1)
        d = delta - mu[:, None]
        s, V = np.linalg.eigh(d.transpose(0, 2, 1) @ d / 12)
        height = abs((mu * V[:, :, 0]).sum(1))
        q = q[
            (dist[:, -1] < spacing * 3.6)
            & (s[:, 1] > 0.055 * spacing**2)
            & (s[:, 0] < 0.08 * spacing**2)
            & (height < (0.38 if not k else 0.23) * spacing)
        ]
    return q


def signature(cam, tr):
    h = hashlib.sha256()
    for arr in [cam["K"], cam["R"], cam["t"], tr["points3D"], tr["roi"]]:
        h.update(np.ascontiguousarray(arr).tobytes())
    for path in cam["image_paths"]:
        with open(path, "rb") as file:
            h.update(file.read())
    return h.hexdigest()


def augment(cam, tr, cache):
    cv2.setNumThreads(4)
    p = tr["points3D"]
    tree = cKDTree(p)
    spacing = np.median(tree.query(p, 13, workers=5)[0][:, -1]) / np.sqrt(12 / np.pi)
    images = [cv2.imread(str(path), 0) for path in cam["image_paths"]]
    look = cam["R"][:, 2]
    angle = np.arccos(np.clip(look @ look.T, -1, 1))
    pairs = sorted(
        {
            tuple(sorted((i, int(j))))
            for i, a in enumerate(angle)
            for j in np.argsort(a)[1:5]
            if 0.12 < a[j] < 1.15 and a[j] < 1.55 * np.sort(a)[1]
        }
    )
    if not pairs:
        raise ValueError("Inadequate camera angles for epipolar matching")
    candidates = np.vstack([matches(cam, tr, images, a, b, tree, spacing) for a, b in pairs])
    q = consistent(candidates, p, spacing)
    np.savez_compressed(
        cache,
        extra=q,
        pairs=pairs,
        spacing=spacing,
        proposals=len(candidates),
        original=len(p),
        signature=signature(cam, tr),
    )
    print(
        "Stereo support",
        len(p),
        "+",
        len(q),
        "of",
        len(candidates),
        "candidates from",
        len(pairs),
        "pairs",
        flush=True,
    )
    return q


def combine(cam, tr, extra):
    p = tr["points3D"]
    q = extra[:, :3]
    idx = extra[:, 4:6].astype(int).ravel()
    z = np.zeros(len(idx))
    uv = np.zeros((len(idx), 2))
    for c in np.unique(idx):
        mask = idx == c
        uv[mask], z[mask] = project(cam, c, q[np.flatnonzero(mask) // 2])
    # Rectification constrains the epipolar residual to zero. Use a conservative
    # uncertainty proxy from NCC instead of treating it as a perfect observation.
    return {
        "points3D": np.vstack([p, q]),
        "point_indices": np.r_[tr["point_indices"], np.repeat(np.arange(len(q)) + len(p), 2)],
        "cam_indices": np.r_[tr["cam_indices"], idx],
        "uv": np.vstack([tr["uv"], uv]),
        "depth": np.r_[tr["depth"], z],
        "reproj_error": np.r_[tr["reproj_error"], np.repeat(0.12 + 0.8 * (1 - extra[:, 3]), 2)],
        "roi": tr["roi"],
    }
