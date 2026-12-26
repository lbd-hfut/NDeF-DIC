"""Mutual feature tracks, multiview triangulation and geometric filtering."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def triangulate(uv, ids, cam, cal):
    k, r, c = cal["K"][cam], cal["R"][cam], cal["camera_centers"][cam]
    rays = np.einsum(
        "ni,nij->nj",
        np.column_stack((uv, np.ones(len(uv)))),
        np.linalg.inv(k).transpose(0, 2, 1) @ r,
    )
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    H = np.eye(3) - rays[:, :, None] * rays[:, None, :]

    def group(arr):
        result = np.zeros((ids.max() + 1,) + arr.shape[1:])
        np.add.at(result, ids, arr)
        return result

    A = group(H)
    b = group(H @ c[:, :, None])
    pts = np.linalg.solve(A, b)[:, :, 0]

    def project():
        local = np.einsum("nij,nj->ni", r, pts[ids] - c)
        pixels = np.einsum("nij,nj->ni", k, local)
        depth = local[:, 2]
        return pixels[:, :2] / depth[:, None], depth

    for _ in range(4):
        pred, z = project()
        jac = ((k[:, :2] - pred[:, :, None] * k[:, 2:]) @ r) / z[:, None, None]
        jt = jac.transpose(0, 2, 1)
        pts += np.linalg.solve(group(jt @ jac), group(jt @ (uv - pred)[:, :, None]))[:, :, 0]
    pred, z = project()
    assert (z > 0).all() and np.isfinite(pts).all()
    return pts, z, np.linalg.norm(pred - uv, axis=1)


def detect(images):
    sift = cv2.SIFT_create(nfeatures=16000)
    masks = []
    uv = []
    desc = []
    for path in images:
        img = cv2.imread(str(path), 0)
        roi = cv2.erode((img > 12).astype(np.uint8), np.ones((5, 5), np.uint8))
        masks.append(roi)
        key, des = sift.detectAndCompute(img, roi * 255)
        if des is None or len(key) < 2:
            raise ValueError(f"Not enough foreground texture in {path}")
        uv.append(np.array([k.pt for k in key]))
        desc.append(des)
    return np.stack(masks), uv, desc


def correspondences(cal, uv, desc):
    axes = cal["R"][:, 2]
    angle = np.degrees(np.arccos(np.clip(axes @ axes.T, -1, 1)))
    pairs = set()
    for i, angles in enumerate(angle):
        for j in np.argsort(angles)[1:5]:
            if 8 < angles[j] < 65:
                pairs.add(tuple(sorted((i, int(j)))))
    offset = np.cumsum([0] + list(map(len, uv)))
    matches = {}
    for i, d in enumerate(desc):
        tree = cv2.flann_Index(d, {"algorithm": 1, "trees": 4})
        for a, b in sorted(pairs):
            if i not in (a, b):
                continue
            j = b if a == i else a
            idx, ds = tree.knnSearch(desc[j], 2, params={"checks": 48})
            matches[j, i] = np.where(ds[:, 0] < 0.74**2 * ds[:, 1], idx[:, 0], -1)
    links = []
    for a, b in sorted(pairs):
        ab = matches[a, b]
        ba = matches[b, a]
        left = np.flatnonzero((ab >= 0) & (ba[ab] == np.arange(len(ab))))
        if not len(left):
            continue
        right = ab[left]
        P = [cal["K"][i] @ np.c_[cal["R"][i], cal["t"][i]] for i in (a, b)]
        x = cv2.triangulatePoints(*P, uv[a][left].T, uv[b][right].T)
        x /= x[3]
        keep = np.ones(len(left), bool)
        for M, obs in zip(P, [uv[a][left], uv[b][right]]):
            y = M @ x
            keep &= (y[2] > 0) & (np.linalg.norm(y[:2] / y[2] - obs.T, axis=0) < 0.6)
        links.append(np.c_[left[keep] + offset[a], right[keep] + offset[b]])
    if not any(map(len, links)):
        raise ValueError("No consistent stereo pairs. Check view overlap, calibration and texture.")
    i, j = np.vstack(links).T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(offset[-1],) * 2)
    _, labels = connected_components(graph, directed=False)
    cams = np.repeat(np.arange(len(uv)), np.diff(offset))
    codes, num = np.unique(labels * len(uv) + cams, return_counts=True)
    ok = np.bincount(labels) >= 2
    ok[codes[num > 1] // len(uv)] = False
    sel = ok[labels]
    ids = np.unique(labels[sel], return_inverse=True)[1]
    if len(ids) == 0:
        raise ValueError("No unambiguous multiview observations")
    return np.vstack(uv)[sel], cams[sel], ids


def filter_tracks(cal, uv, index, ids):
    p, z, errors = triangulate(uv, ids, index, cal)
    peak = np.zeros(len(p))
    np.maximum.at(peak, ids, errors)
    count = np.bincount(ids)
    valid = (peak < 0.5) & (np.bincount(ids, weights=z <= 0) == 0)
    # Select one strong track per sub-mm cell and reject isolated mismatches.
    order = np.argsort(peak - 0.06 * np.minimum(count, 6))
    order = order[valid[order]]
    selected = order[np.unique(np.floor(p[order] / 0.74), axis=0, return_index=True)[1]]
    for _ in range(3):
        points = p[selected]
        tree = cKDTree(points)
        dist, idx = tree.query(points, k=15, workers=5)
        r = dist[:, -1]
        d = points[idx[:, 1:]] - points[:, None]
        mean = d.mean(1)
        centered = d - mean[:, None]
        _, V = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
        departure = np.abs((mean * V[:, :, 0]).sum(1))
        good = (r < 2.4 * np.median(r)) & (departure < 0.25 * r)
        selected = selected[good]
    lookup = np.full(len(p), -1)
    lookup[selected] = np.arange(len(selected))
    active = lookup[ids] >= 0
    return {
        "points3D": p[selected],
        "point_indices": lookup[ids[active]],
        "cam_indices": index[active],
        "uv": uv[active],
        "depth": z[active],
        "reproj_error": errors[active],
    }


def shared_tracks(tr):
    # The quartic fit needs local support.
    p = tr["points3D"]
    keep = np.arange(len(p))
    for _ in range(50):
        if len(keep) < 36:
            raise ValueError("Not enough shared tracks for a local surface fit")
        tree = cKDTree(p[keep])
        spacing = np.median(tree.query(tree.data, 13, workers=5)[0][:, -1]) / np.sqrt(12 / np.pi)
        valid = (
            tree.query_ball_point(tree.data, 11.5 * spacing, workers=5, return_length=True) >= 36
        )
        if valid.all():
            break
        keep = keep[valid]
    lookup = np.full(len(p), -1)
    lookup[keep] = np.arange(len(keep))
    ids = lookup[tr["point_indices"]]
    result = {k: tr[k][ids >= 0] for k in ["uv", "reproj_error", "cam_indices", "depth"]}
    return dict(result, point_indices=ids[ids >= 0], points3D=p[keep], roi=tr["roi"])


def match(cam):
    cv2.setRNGSeed(11)
    roi, coords, desc = detect(cam["image_paths"])
    cal = dict(cam, camera_centers=cam["camera_centers_world"])
    uv, index, ids = correspondences(cal, coords, desc)
    return shared_tracks(dict(filter_tracks(cal, uv, index, ids), roi=roi))
