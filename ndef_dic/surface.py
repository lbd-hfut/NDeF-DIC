"""Fit the continuous EVNR surface from reference views."""

import time

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from .common import bspline
from .common.tensor import sample, t
from .geometry import SmoothBase, boundary_jets, tangents, track_quality
from .networks import NormalResidual
from .rays import Affinity

clock = time.perf_counter


def pool(base, x, n, count):
    # Reject individual failed projections instead
    # of aborting a complete case because of a singular local fit or fold.
    rng = np.random.default_rng(19)
    tree = cKDTree(x.cpu().numpy())
    r = tree.query(tree.data, 16, workers=6)[0][:, -1]
    w = np.clip(r * r, 1, np.percentile(r * r, 95))
    shift = torch.cartesian_prod(*[torch.arange(-2, 3, device=x.device)] * 2) * 0.18
    done = 0
    blocks = []
    attempts = 0
    while done < count:
        if attempts > 4 * count:
            raise RuntimeError("Insufficient valid material patches")
        num = min(1024, count - done)
        i = rng.choice(len(x), num, p=w / w.sum())
        u, v = tangents(n[i])
        jitter = t(rng.uniform(-0.8, 0.8, (num, 2))) * base.spacing
        trial = x[i] + u * jitter[:, :1] + v * jitter[:, 1:]
        c, m, f = base.project(trial, base.links(trial, 1.01), iters=5)
        good = (f[:, 0].abs() < 0.0002) & ((trial - c).norm(dim=1) < 1)
        c, m = c[good], m[good]
        attempts += num
        if not len(c):
            continue
        u, v = tangents(m)
        seed = c[:, None] + u[:, None] * shift[:, 0, None] + v[:, None] * shift[:, 1, None]
        q, normal, level = base.project(seed, base.links(c, 1.51)[:, None], iters=3)
        cross = torch.linalg.cross(q[:, 17] - q[:, 7], q[:, 13] - q[:, 11])
        ok = (level.abs().amax((1, 2)) < 0.0002) & ((q - c[:, None]).norm(dim=-1).amax(1) < 1.5)
        ok &= (cross * m).sum(-1) > 0.5 * 0.36**2
        blocks.append(torch.cat([q[ok], normal[ok]], -1))
        done += len(blocks[-1])
    return torch.cat(blocks), attempts - count


class Surface:
    def __init__(self, out, cam, tr, quick):
        self.out, self.quick = out, quick
        self.cams = {k: t(cam[k]) for k in ("K", "dist", "R", "t")}
        self.c = t(cam["camera_centers_world"])
        self.roi = t(tr["roi"]).bool()
        images = t(np.stack([cv2.imread(str(f), 0) for f in cam["image_paths"]]))[:, None] / 255.0
        self.images = images
        self.coeff = bspline.precompute_bspline_coefficients(images, 5)[:, 0]
        start = clock()
        p = tr["points3D"]
        ids = tr["point_indices"]
        obs = np.zeros_like(p)
        np.add.at(obs, ids, cam["camera_centers_world"][tr["cam_indices"]] - p[ids])
        jets = self.make_jets(p, obs, ids, tr)
        base = SmoothBase(jets)
        anchors = t(p)
        q, n, f = base.project(anchors, base.links(anchors, 2.01), iters=5)
        ok = ((q - anchors).norm(dim=1) < 2) & (f[:, 0].abs() < 0.001)
        self.x, self.n, self.p = q[ok], n[ok], anchors[ok]
        self.weights = t(np.bincount(ids))[ok]
        self.weights /= self.weights.mean()
        elapsed = clock() - start
        np.savez_compressed(
            out / "base.npz",
            **jets,
            valid_anchors=ok.cpu().numpy(),
            anchors=self.x.cpu().numpy(),
            normals=self.n.cpu().numpy(),
        )
        start = clock()
        self.patches, rejected = pool(base, self.x, self.n, 4096 if quick else 131072)
        self.settings = {
            "base_s": elapsed,
            "patch_s": clock() - start,
            "pool": len(self.patches),
            "rejected_patches": rejected,
            "support": base.support,
            "invalid_anchors": len(p) - len(self.p),
            "batch": 512 if quick else 16384,
            "pitch": 0.18,
            "lr": 0.0001,
            "lr_min": 0.000002,
            "seed": 7,
            "patch_seed": 19,
            "photo_seed": 11,
        }

        self.spacing = base.spacing
        self.build_depth()
        self.base = base

    def make_jets(self, p, obs, ids, tr):
        quality = track_quality(ids, tr["reproj_error"])
        affinity = Affinity(p, obs, tr, quality)
        jets = boundary_jets(p, affinity.n, quality, affinity)
        jets["thickness"] = float(3.8 * jets["spacing"])
        return jets

    def build_depth(self):
        # Front depth from splatted reconstructed anchors and projected patch centers.
        # No simulator depth maps. Treat holes in the buffer as unknown.
        h, w = self.roi.shape[1:]
        points = torch.cat([self.x, self.patches[:, 12, :3]])
        buf = points.new_full((len(self.c), h * w), torch.inf)
        for c in range(len(self.c)):
            x = points @ self.cams["R"][c].T + self.cams["t"][c]
            p = x @ self.cams["K"][c].T
            u, v = (p[:, :2] / p[:, 2:]).round().long().T
            ok = (x[:, 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            buf[c].scatter_reduce_(0, v[ok] * w + u[ok], x[ok, 2], "amin")
        self.zbuf = -F.max_pool2d(-buf.reshape(len(self.c), 1, h, w), 5, 1, 2)[:, 0]
        self.slack = max(1.45, 1.7 * self.spacing)

    def front(self, uv, z, cams):
        h, w = self.roi.shape[1:]
        u, v = uv.detach().round().long().unbind(-1)
        depth = self.zbuf[cams[..., None], v.clamp(0, h - 1), u.clamp(0, w - 1)]
        return z.detach() <= depth + self.slack

    def candidate_cost(self, q, n, source):
        u, v = tangents(n)
        ij = torch.cartesian_prod(*[torch.arange(-3, 4, device=q.device)] * 2) * 0.19
        xyz = q[:, None] + u[:, None] * ij[:, 0, None] + v[:, None] * ij[:, 1, None]
        cams = torch.arange(len(self.c), device=q.device).expand(len(q), -1)
        uv, z, ok = self.views(xyz, cams)
        front = self.front(uv, z, cams)
        h, w = self.roi.shape[1:]
        grid = 2 * uv / q.new_tensor([w - 1, h - 1]) - 1
        # Sample the unfiltered image here; the training objective still uses quintic splines.
        gray = F.grid_sample(self.images, grid.transpose(0, 1), align_corners=True)[:, 0].transpose(
            0, 1
        )
        idx = torch.arange(len(q), device=q.device)
        look = F.normalize(self.c[None] - q[:, None], dim=2)
        align = (look * n[:, None]).sum(2)
        good = ok & front & ok[idx, source, None, :]
        weight = good.float()
        size = weight.sum(2, keepdim=True).clamp_min(1)

        def center(x):
            return (x - (x * weight).sum(2, keepdim=True) / size) * weight

        a = center(gray)
        b = center(gray[idx, source, None, :])
        corr = F.cosine_similarity(a, b, dim=-1)
        valid = (
            (size[:, :, 0] >= 20)
            & (align > 0.28)
            & (cams != source[:, None])
            & (a.norm(dim=2) > 0.02)
            & (b.norm(dim=2) > 0.02)
        )
        best = torch.where(valid, corr, -2).topk(2).values
        num = valid.sum(1)
        quality = torch.where(num > 1, 0.7 * best[:, 0] + 0.3 * best[:, 1], best[:, 0])
        photo = torch.where(num > 0, 1 - quality, 0.78)
        return photo, ~front[idx, source, 24], num

    def views(self, x, cams):
        # x: [centers, material patch points, xyz], cams: [centers, views].
        b, v = cams.shape
        ids = cams.reshape(-1)
        P = x
        xyz = (
            P[:, None] @ self.cams["R"][ids].reshape(b, v, 3, 3).transpose(-1, -2)
            + self.cams["t"][cams][:, :, None, :]
        )
        z = xyz[..., 2]
        xy = xyz[..., :2] / z[..., None].clamp_min(1e-6)
        K = self.cams["K"][cams]
        uv = (
            xy * K.diagonal(dim1=-2, dim2=-1)[:, :, :2][:, :, None, :]
            + K[:, :, :2, 2][:, :, None, :]
        )
        u, w = uv.detach().round().long().unbind(-1)
        h, width = self.roi.shape[1:]
        valid = (
            (z > 0)
            & (u >= 0)
            & (u < width)
            & (w >= 0)
            & (w < h)
            & self.roi[cams[..., None], w.clamp(0, h - 1), u.clamp(0, width - 1)]
        )
        return uv, z, valid

    def patch_loss(self, xyz):
        # Three frontal views per patch. Reject grazing patches.
        with torch.no_grad():
            d = xyz[:, 12]
            normal = torch.nn.functional.normalize(
                torch.linalg.cross(xyz[:, 17] - xyz[:, 7], xyz[:, 13] - xyz[:, 11]), dim=1
            )
            view = torch.nn.functional.normalize(self.c[None] - d[:, None], dim=2)
            score, cams = (view * normal[:, None]).sum(-1).topk(3)
        uv, _z, ok = self.views(xyz, cams)
        vals = sample(self.coeff, uv, cams)
        vals = vals - vals.mean(-1, keepdim=True)
        valid = ok.all(-1) & (score > 0.45) & (vals.detach().square().mean(-1) > 1e-5)
        vals = torch.nn.functional.normalize(vals, dim=-1, eps=1e-5)
        pair = [(0, 1), (0, 2), (1, 2)]
        weights = torch.stack([valid[:, i] & valid[:, j] for i, j in pair], 1).float()
        err = torch.stack([(vals[:, i] - vals[:, j]).square().sum(-1) for i, j in pair], 1)
        keep = weights.sum(1) > 0
        loss = ((err * weights).sum(1) / weights.sum(1).clamp_min(1)).sum() / keep.sum().clamp_min(
            1
        )
        return loss, keep.sum()

    def fit(self, steps):
        rng = torch.Generator(device="cuda").manual_seed(11)
        torch.manual_seed(7)
        model = NormalResidual(self.p).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-6)
        for i in range(1, steps + 1):
            model.progress(i / steps)
            opt.zero_grad(set_to_none=True)
            idx = torch.randint(
                len(self.patches), (self.settings["batch"],), device="cuda", generator=rng
            )
            q, n = self.patches[idx].chunk(2, dim=2)
            photo, count = self.patch_loss(model(q, n))
            r = model.offset(self.x, self.n) - (self.p - self.x)
            sparse = (((r.square().sum(-1) + 0.01).sqrt() - 0.1) * self.weights).mean()
            loss = photo + 0.1 * sparse
            loss.backward()
            opt.step()
            schedule.step()
            if i == 1 or i % 50 == 0 or i == steps:
                if not torch.isfinite(loss) or not count:
                    raise RuntimeError("Insufficient photometric support")
                print("Reference", i, float(loss.detach()), flush=True)
        return model.eval().requires_grad_(False)
