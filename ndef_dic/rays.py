"""Visibility-aware neighbourhoods and multi-candidate calibrated ray intersection."""

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

from .common.tensor import t
from .stereo import project


def orient(p, n, obs, spacing):
    """Transport orientation across compatible tangent planes, then vote by camera directions."""
    a, b = cKDTree(p).query_pairs(3.8 * spacing, output_type="ndarray").T
    v = p[b] - p[a]
    length = np.linalg.norm(v, axis=1)
    cos = (n[a] * n[b]).sum(1)
    tilt = np.maximum(abs((v * n[a]).sum(1)), abs((v * n[b]).sum(1))) / np.maximum(length, 1e-9)
    good = (abs(cos) > 0.77) & (tilt < 0.43)
    cost = (1.001 - abs(cos) + 0.05 * length / spacing + 0.6 * tilt)[good]
    graph = coo_matrix((cost, (a[good], b[good])), shape=(len(p), len(p))).tocsr()
    tree = minimum_spanning_tree(graph)
    count, labels = connected_components(tree, directed=False)
    signs = np.ones(len(n))
    for root in np.unique(labels, return_index=True)[1]:
        order, parent = breadth_first_order(tree, root, directed=False)
        ix = order[1:]
        sign = np.sign((n[ix] * n[parent[ix]]).sum(1))
        for j, k in zip(ix, sign):
            signs[j] = signs[parent[j]] * k
    aligned = signs[:, None] * n
    votes = np.bincount(labels, weights=(aligned * obs).sum(1), minlength=count)
    aligned[votes[labels] < 0] *= -1
    return aligned


class Affinity:
    """Visibility overlap is soft: neighboring tracks need not be detected by the same camera."""

    def __init__(self, p, obs, tr, quality):
        self.p = p
        self.quality = quality
        self.bits = np.zeros(len(p), np.int64)
        np.bitwise_or.at(self.bits, tr["point_indices"], 1 << tr["cam_indices"].astype(np.int64))
        distance, ix = cKDTree(p).query(p, k=15, workers=6)
        self.spacing = np.median(distance[:, -1]) / np.sqrt(14 / np.pi)
        delta = p[ix] - p[:, None]
        delta -= delta.mean(1, keepdims=True)
        _, basis = np.linalg.eigh(delta.transpose(0, 2, 1) @ delta)
        local = basis[:, :, 0]
        self.n = orient(p, local, obs, self.spacing)

    def __call__(self, center, neighbors):
        out = np.empty(neighbors.shape)
        for i in range(0, len(center), 96):
            sl = slice(i, i + 96)
            a = center[sl, None]
            b = neighbors[sl]
            v = self.p[b] - self.p[a]
            na = self.n[a]
            nb = self.n[b]
            dist2 = (v * v).sum(-1)
            cos = (na * nb).sum(-1)
            # First-order normal departure cancels on a smooth curved sheet
            # (trapezoidal approximation using the two tangent planes).
            departure = abs((v * (na + nb)).sum(-1)) * 0.5
            tilt = np.maximum(abs((v * na).sum(-1)), abs((v * nb).sum(-1)))
            bend = np.clip((cos - 0.12) / 0.62, 0, 1) ** 2
            tangent = 1 / (1 + (tilt / (0.5 * self.spacing + 0.39 * np.sqrt(dist2))) ** 6)
            depth = 1 / (1 + (departure / (0.42 * self.spacing + 0.075 * np.sqrt(dist2))) ** 4)
            shared = (self.bits[a] & self.bits[b]) != 0
            reliability = 0.78 + 0.22 * self.quality[b]
            w = tangent * bend * depth * (0.7 + 0.3 * shared) * reliability
            out[sl] = np.where(a == b, 1.0, w)
        return out


def ray_seeds(cam, tr, which, uv, spacing):
    """Cluster local projected tracks in depth, including tracks seen only by other cameras."""
    p = tr["points3D"]
    seeds = []
    for c in np.unique(which):
        rows = np.flatnonzero(which == c)
        xy, z = project(cam, c, p)
        d, idx = cKDTree(xy).query(uv[rows], k=48, workers=5)
        m = tr["cam_indices"] == c
        du, s = cKDTree(tr["uv"][m]).query(uv[rows], k=12, workers=5)
        zz = np.column_stack([z[idx], tr["depth"][m][s]])
        # Use the metric distance to the source ray. Nearby depth layers can be
        # disjoint even if they have very similar projections.
        radial = np.column_stack([d, du * 0.82]) * zz / cam["K"][c, 0, 0]
        valid = (radial < 4.5 * spacing) & (zz > 0)
        for _ in range(4):
            i = np.flatnonzero(valid.any(1))
            if not len(i):
                break
            j = np.where(valid[i], radial[i], np.inf).argmin(1)
            guess = zz[i, j]
            close = (abs(zz[i] - guess[:, None]) < 1.75 * spacing) & valid[i]
            weights = close / (radial[i] ** 2 + (0.32 * spacing) ** 2)
            mean = (weights * zz[i]).sum(1) / weights.sum(1)
            seeds.append(np.c_[rows[i], mean])
            valid[i] &= abs(zz[i] - mean[:, None]) > 2.6 * spacing
    return np.vstack(seeds)


class RayIntersections:
    """Calibrated query rays are the sole input to the intersection routine."""

    @torch.no_grad()
    def __init__(self, ref, base, cam, tr, bench):

        self.base = base
        self.blocks = []
        self.template = bench.c.new_full((len(ref["uv"]), 3), float("nan"))
        # No 3-D evaluation points, true normals, topology or visibility used in selection.
        hits = self.intersect(bench, cam, tr, ref["cameras"], ref["uv"])
        valid = np.flatnonzero(hits["selected"] >= 0)
        coords = hits["candidates"][hits["selected"][valid]]
        rays = hits["rays"][valid]
        for start in range(0, len(valid), 4096):
            sl = slice(start, start + 4096)
            q = t(coords[sl])
            self.blocks.append((t(valid[sl], torch.long), q, t(rays[sl]), base.links(q, 1.01)))

    def intersect(self, bench, cam, tr, which, uv):
        b = self.base
        ray = np.einsum(
            "ni,nij->nj",
            np.c_[uv, np.ones(len(uv))],
            np.linalg.inv(cam["K"][which]).transpose(0, 2, 1) @ cam["R"][which],
        )
        unit = ray / np.linalg.norm(ray, axis=1, keepdims=True)
        origins = cam["camera_centers_world"][which]
        seeds = ray_seeds(cam, tr, which, uv, b.spacing)
        ids = seeds[:, 0].astype(int)
        seed = origins[ids] + seeds[:, 1:] * ray[ids]
        support = cKDTree(tr["points3D"])
        candidates = []
        trust = max(3.0, 3.5 * b.spacing)
        for start in range(0, len(ids), 3072):
            sl = slice(start, start + 3072)
            index = ids[sl]
            x = t(seed[sl])
            r = t(unit[index])
            q = x
            j = b.links(x, trust + 0.01)
            active = torch.ones(len(x), device=x.device, dtype=torch.bool)
            for _ in range(10):
                f, n = b.value(q, j)
                cos = (n * r).sum(-1, keepdim=True)
                trial = q - r * (f / cos.clamp_max(-0.08)).clamp(-2, 2)
                active &= (cos[:, 0] < -0.08) & ((trial - x).norm(dim=1) < trust)
                q = torch.where(active[:, None], trial, x)
            f, n = b.value(q, j)
            active &= (f[:, 0].abs() < 0.0002) & ((n * r).sum(1) < -0.15)
            if not active.any():
                continue
            rows = index[active.cpu().numpy()]
            pts = q[active]
            distance = support.query(pts.cpu().numpy(), workers=5)[0]
            photo, block, count = bench.candidate_cost(pts, n[active], t(which[rows], torch.long))
            candidates.append(
                np.c_[
                    rows,
                    pts.cpu().numpy(),
                    distance,
                    photo.cpu().numpy(),
                    block.cpu().numpy(),
                    count.cpu().numpy(),
                ]
            )
        if not candidates:
            raise ValueError("No supported ray intersections")
        values = np.vstack(candidates)
        i = values[:, 0].astype(int)
        ranges = np.linalg.norm(values[:, 1:4] - origins[i], axis=1)
        # Deduplicate roots reached from different local seeds.
        order = np.lexsort((ranges, i))
        unique = order[np.r_[True, (np.diff(i[order]) != 0) | (np.diff(ranges[order]) > 0.01)]]
        values, i, ranges = values[unique], i[unique], ranges[unique]
        dist, photo, blocked, count = values[:, 4:].T
        valid = (dist < 3.5 * b.spacing) & np.isfinite(photo)
        front = np.full(len(uv), np.inf)
        np.minimum.at(front, i[valid], ranges[valid])
        cost = (
            photo
            + 0.13 * np.minimum(dist / b.spacing, 4)
            + 0.48 * blocked
            + 0.2 * (count == 0)
            + 0.18 * (ranges > front[i] + 1.5 * b.spacing)
        )
        # Require stronger evidence when extrapolating into a gap. Do not reject
        # an otherwise well-supported boundary solely due to a partial patch.
        valid &= ~((dist > 3 * b.spacing) & (photo > 0.55))
        order = np.flatnonzero(valid)
        order = order[np.argsort(cost[order])]
        chosen = order[np.unique(i[order], return_index=True)[1]]
        selected = np.full(len(uv), -1)
        selected[i[chosen]] = chosen
        return {
            "candidates": values[:, 1:4],
            "ray_index": i,
            "ranges": ranges,
            "support_mm": dist,
            "photo": photo,
            "blocked": blocked,
            "views": count,
            "cost": cost,
            "accepted": valid,
            "selected": selected,
            "rays": unit,
        }

    @torch.no_grad()
    def points(self, model):
        points = self.template.clone()
        for ids, q, ray, j in self.blocks:
            if model is None:
                points[ids] = q
                continue
            predict = model
            x = q
            ok = torch.ones(len(x), device=x.device, dtype=torch.bool)
            for k in range(9):
                f, n = self.base.value(x, j)
                p = predict(x, n)
                delta = p - q
                dt = ((delta * n).sum(1, keepdim=True) - f) / (ray * n).sum(1, keepdim=True)
                step = dt * ray - delta
                trial = x + step
                ok &= (trial - q).norm(dim=1) < 1.0
                if k >= 2 and not (ok & (step.norm(dim=1) > 0.00005)).any():
                    break
                x = torch.where(ok[:, None], trial, q)
            ok &= step.norm(dim=1) < 0.0002
            points[ids[ok]] = p[ok]
        return points
