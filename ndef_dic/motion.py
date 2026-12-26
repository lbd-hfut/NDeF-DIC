"""Motion from temporal ZNSSD on matched 5x5 translating windows."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .common import bspline
from .common.tensor import sample, t
from .networks import Displacement


def project(x, proj):
    # x: (N,K,3), proj: (N,3,4) or (3,4)
    p = x @ proj[..., :3].transpose(-1, -2) + proj[..., None, :, 3]
    return p[..., :2] / p[..., 2:]


def lookup(mask, ids, uv):
    h, w = mask.shape[-2:]
    u, v = uv.round().long().unbind(-1)
    return (u >= 0) & (u < w) & (v >= 0) & (v < h) & mask[ids, v.clamp(0, h - 1), u.clamp(0, w - 1)]


def motion_scale(x, uv, cam_idx, point_idx, proj, frames, mask):
    """Sparse two-way Lucas-Kanade subpixel correspondences set only one scalar."""
    src = uv.cpu().numpy().astype(np.float32)
    ids = cam_idx.cpu().numpy()
    paired = np.zeros_like(src)
    good = np.zeros(len(src), bool)
    for c, (ref, cur) in enumerate(frames):
        j = np.flatnonzero(ids == c)
        if not len(j):
            continue
        a = src[j]
        b, ok, _ = cv2.calcOpticalFlowPyrLK(ref, cur, a, None, winSize=(15, 15), maxLevel=2)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(cur, ref, b, None, winSize=(15, 15), maxLevel=2)
        good[j] = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back - a, axis=1) < 0.4)
        paired[j] = b
    dst = t(paired)
    valid = t(good, torch.bool) & lookup(mask, cam_idx, dst)
    j = valid.nonzero().flatten()
    pid = point_idx[j]
    p = proj[cam_idx[j]]
    z = (p[:, 2, :3] * x[pid]).sum(-1) + p[:, 2, 3]
    J = (p[:, :2, :3] - uv[j, :, None] * p[:, 2:3, :3]) / z[:, None, None]
    H = x.new_zeros((len(x), 3, 3)).index_add_(0, pid, J.transpose(1, 2) @ J)
    g = x.new_zeros((len(x), 3, 1)).index_add_(
        0, pid, J.transpose(1, 2) @ (dst[j] - uv[j])[..., None]
    )
    eig = torch.linalg.eigvalsh(H)
    ok = (eig[:, 0] > 0.005 * eig[:, 2]) & (eig[:, 0] > 1e-5)
    v = torch.linalg.solve(H[ok], g[ok]).squeeze(-1).norm(dim=-1)
    if len(v) < 20:
        raise RuntimeError("Insufficient triangulated temporal tracks")
    # Robust magnitude, in mm. One tenth pixel floor from the camera Jacobians.
    floor = 0.1 / torch.sqrt(eig[ok, 2].median())
    return max(float(v.median()), float(floor)), len(v)


@torch.no_grad()
def material(base, net, q, n, x, uv, ids, cam, offset):
    """Trace neighboring rays to the corrected surface on the center's local sheet."""
    target = uv[:, None] + offset
    eye = cam["eye"][ids, None]
    ray = F.normalize(
        torch.cat((target, torch.ones_like(target[:, :, :1])), dim=2) @ cam["inv"][ids], dim=-1
    )
    cos = (ray * n[:, None]).sum(-1, keepdim=True)
    initial = eye + ray * ((x[:, None] - eye) * n[:, None]).sum(-1, keepdim=True) / cos.clamp_max(
        -0.18
    )
    query = q[:, None] + initial - x[:, None]
    links = base.links(q, 2.1)[:, None]
    ok = cos[..., 0] < -0.25
    # Unknowns are the coarse zero-set point and the distance along the calibrated ray.
    for _ in range(6):
        f, m = base.value(query, links)
        corrected = net(query, m)
        delta = corrected - initial
        den = (ray * m).sum(-1, keepdim=True)
        along = ((delta * m).sum(-1, keepdim=True) - f) / den.clamp_max(-0.15)
        step = ray * along - delta
        trial = query + step
        ok &= (
            (den[..., 0] < -0.2)
            & ((trial - q[:, None]).norm(dim=-1) < 2.0)
            & ((m * n[:, None]).sum(-1) > 0.80)
        )
        query = torch.where(ok[..., None], trial, q[:, None])
    # Enforce exact agreement at the shared point. Only accept complete, contiguous windows.
    corrected[:, 12] = x
    err = (project(corrected, cam["P"][ids]) - target).norm(dim=-1)
    ok &= (step.norm(dim=-1) < 0.0002) & (err < 0.003)
    grid = corrected.view(-1, 5, 5, 3)
    local = (grid.diff(dim=1).norm(dim=-1).amax((1, 2)) < 0.85) & (
        grid.diff(dim=2).norm(dim=-1).amax((1, 2)) < 0.85
    )
    return corrected, ok.all(1) & local, err.amax(1)


def frames_and_camera(c, current):
    frames = []
    for name, path in zip(c["cam_names"], c["image_paths"]):
        pair = [cv2.imread(str(f), 0) for f in [path, current / name / "002.bmp"]]
        if any(v is None for v in pair):
            raise FileNotFoundError(f"Missing image pair for {name}")
        frames.append(pair)
    k = t(c["K"])
    rot = t(c["R"])
    cam = {
        "P": k @ torch.cat((rot, t(c["t"])[..., None]), 2),
        "eye": t(c["camera_centers_world"]),
        "inv": torch.linalg.inv(k).transpose(1, 2) @ rot,
    }
    # Foreground comes from the two images only, no simulation masks.
    masks = [
        t(
            np.stack(
                [
                    cv2.erode((images[i] > 12).astype("uint8"), np.ones((5, 5), np.uint8))
                    for images in frames
                ]
            ),
            torch.bool,
        )
        for i in [0, 1]
    ]
    return c, cam, frames, masks


@torch.no_grad()
def prepare(c, tr, surface, net, current):
    c, cam, frames, masks = frames_and_camera(c, current)
    base = surface.base
    q, n = surface.x, surface.n
    with np.load(surface.out / "base.npz") as b:
        use = b["valid_anchors"]
    assert use.sum() == len(q) and len(tr["points3D"]) == len(use)
    x = net(q, n)
    # Start from observed tracks (including epipolar supplements), not evaluation rays.
    index = np.full(len(use), -1, dtype=int)
    index[use] = np.arange(len(x))
    pairs = np.unique(np.stack((index[tr["point_indices"]], tr["cam_indices"]), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] >= 0]
    pid, ids = t(pairs, torch.long).T
    uv = project(x[pid, None], cam["P"][ids])[:, 0]
    cos = (F.normalize(cam["eye"][ids] - x[pid], dim=-1) * n[pid]).sum(-1)
    keep = (cos > 0.45) & lookup(masks[0], ids, uv)
    pid, ids, uv = pid[keep], ids[keep], uv[keep]
    scale, _tracked = motion_scale(x, uv, ids, pid, cam["P"], frames, masks[1])

    def coeff(i):
        images = t(np.stack([v[i] for v in frames]))[:, None] / 255.0
        return bspline.precompute_bspline_coefficients(images, 5)[:, 0]

    ref, cur = coeff(0), coeff(1)
    off = torch.cartesian_prod(*[torch.arange(-2, 3, device="cuda")] * 2).float()
    gray = sample(ref, uv[:, None] + off, ids)
    del ref
    good = gray.std(1) > 0.025
    pid, ids, uv, gray = [v[good] for v in (pid, ids, uv, gray)]
    if not len(ids):
        raise ValueError("No textured patches for motion fitting")
    patches, valid, err = [], [], []
    for i in range(0, len(ids), 384):
        sl = slice(i, i + 384)
        j = pid[sl]
        p, ok, e = material(base, net, q[j], n[j], x[j], uv[sl], ids[sl], cam, off)
        patches.append(p)
        valid.append(ok)
        err.append(e)
    good = torch.cat(valid)
    mats = torch.cat(patches)
    err = torch.cat(err)
    # At least two cameras with >= 10 degrees of parallax per center.
    view = x.new_zeros((len(x), len(c["K"]), 3))
    view[pid[good], ids[good]] = F.normalize(cam["eye"][ids[good]] - x[pid[good]], dim=-1)
    dots = view @ view.transpose(1, 2)
    supported = (
        (dots.abs() < np.cos(np.deg2rad(10)))
        & (view.norm(dim=2)[:, None] > 0.5)
        & (view.norm(dim=2)[:, :, None] > 0.5)
    ).any((1, 2))
    good &= supported[pid]
    pid, ids, uv, gray, mats, err = [v[good] for v in (pid, ids, uv, gray, mats, err)]
    if len(pid) <= 100:
        raise ValueError("Insufficient multi-view support for motion fitting")
    assert torch.all(pid[1:] >= pid[:-1])
    centers, counts = torch.unique_consecutive(pid, return_counts=True)
    starts = counts.cumsum(0) - counts
    norm = x[centers]
    lo, hi = norm.amin(0), norm.amax(0)

    print("Training support", len(centers), "points,", len(ids), "observations", flush=True)
    return {
        "center": (lo + hi) * 0.5,
        "extent": (hi - lo) * 0.5,
        "amplitude": scale,
        "counts": counts,
        "starts": starts,
        "camera": ids,
        "positions": mats[:, 12:13].contiguous(),
        "gray": gray,
        "off": off,
        "uv": uv,
        "coeff": cur,
        "cam": cam,
        "masks": masks,
    }


def loss(batch, net, idx):
    ids = batch["camera"][idx]
    positions = batch["positions"][idx]
    # Exact perspective increment; remove even the sub-millipixel root tolerance.
    du = net(positions.reshape(-1, 3)).view_as(positions)
    P = batch["cam"]["P"][ids]
    z = (positions * P[:, None, 2, :3]).sum(-1, keepdim=True) + P[:, None, 2, 3:4]
    delta = du @ P[:, :, :3].transpose(-1, -2)
    ref = batch["uv"][idx, None] + batch["off"]
    p0 = ref[:, 12:13]
    pixels = ref + (delta[..., :2] - p0 * delta[..., 2:]) / (z + delta[..., 2:])
    b = sample(batch["coeff"], pixels, ids)

    def zn(a):
        a = a - a.mean(-1, keepdim=True)
        return a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1e-6)

    per = (zn(batch["gray"][idx]) - zn(b)).square().mean(-1)
    # Use a fixed support and charge out-of-frame predictions rather than losing them.
    h, w = batch["masks"][1].shape[1:]
    valid = ((pixels >= 0) & (pixels < pixels.new_tensor([w - 1, h - 1]))).all((1, 2))
    return torch.where(valid, per, 4.0).mean()


def indices(batch, steps, size):
    rng = torch.Generator(device="cuda").manual_seed(11)
    count = batch["counts"]
    center = torch.randint(len(count), (steps, size), generator=rng, device="cuda")
    return (
        batch["starts"][center]
        + (torch.rand(center.shape, device="cuda", generator=rng) * count[center]).long()
    )


def fit(batch, steps):
    samples = indices(batch, steps, 12288)
    torch.manual_seed(23)
    model = Displacement(batch["center"], batch["extent"], batch["amplitude"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-5)
    for i, idx in enumerate(samples, 1):
        opt.zero_grad(set_to_none=True)
        obj = loss(batch, model, idx)
        obj.backward()
        opt.step()
        schedule.step()
        if i == 1 or i % 50 == 0 or i == steps:
            if not torch.isfinite(obj):
                raise RuntimeError("Nonfinite temporal objective")
            print("Displacement", i, float(obj.detach()), flush=True)
    return model.eval().requires_grad_(False)
