"""Optional benchmark sampling and scoring, kept separate from fitting."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def region(gt, mask_name="reference"):
    xyz = np.load(gt / "theoretical_surface_points.npy")
    mask = np.load(gt / "measurement_mask.npz")[mask_name]
    mesh = np.load(gt / "material.npz")
    v, f = mesh["vertices"], mesh["triangles"]
    # Approximate the measured boundary on the truth mesh from the given area samples.
    # Include true free edges and changes in observability, but not camera switches.
    valid = mask[cKDTree(xyz).query(v, workers=6)[1]]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    a, b = np.sort(e.astype(np.int64), 1).T
    keys, count = np.unique(a * len(v) + b, return_counts=True)
    a, b = divmod(keys, len(v))
    cut = (count == 1) | (valid[a] != valid[b])
    start = np.unique(np.r_[a[cut], b[cut]])
    graph = coo_matrix(
        (np.linalg.norm(v[a] - v[b], axis=1), (a, b)), shape=(len(v), len(v))
    ).tocsr()
    dist = dijkstra(graph, directed=False, indices=start, min_only=True)
    tri = f[mesh["sample_triangles"][mask]]
    distance = (dist[tri] * mesh["barycentric"][mask]).sum(1)
    return xyz[mask], mesh["normals"][mask], mask, distance


def reference(case, out, cam):
    gt = case / "ground_truth"
    p, n, mask, d = region(gt)
    usable = np.load(gt / "visibility.npz")["ref_usable"][:, mask]
    assert np.all(usable.sum(0) >= 2)
    score = []
    for c, ok in zip(cam["camera_centers_world"], usable):
        direction = c - p
        score.append(
            np.where(ok, (direction * n).sum(1) / np.linalg.norm(direction, axis=1), -np.inf)
        )
    index = np.argmax(score, axis=0)
    xyz = np.einsum("nij,nj->ni", cam["R"][index], p) + cam["t"][index]
    h = np.einsum("nij,nj->ni", cam["K"][index], xyz)
    uv = h[:, :2] / h[:, 2:]
    values = {
        "points": p,
        "normals": n,
        "uv": uv,
        "cameras": index,
        "edge": d <= 5.0,
        "distance_mm": d,
        "sample_id": np.flatnonzero(mask),
    }
    np.savez_compressed(out / "reference.npz", **values)
    return values


def scores(field):
    valid = field["valid"]
    result = {"count": len(valid), "finite": int(valid.sum())}
    if "truth" in field:
        error = 1000.0 * (field["displacement"] - field["truth"])
        for key, mask in [
            ("all", valid),
            ("inside", valid & ~field["edge"]),
            ("edge", valid & field["edge"]),
        ]:
            result[key + "_rmse_um"] = (
                float(np.sqrt(np.mean(np.sum(error[mask] ** 2, axis=1)))) if mask.any() else None
            )
    return result
