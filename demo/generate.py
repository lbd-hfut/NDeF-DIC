"""Generate a paired reference/deformed multi-camera benchmark. Python + native CPU rasterizer."""

import argparse
import ctypes as ct
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import cv2
import numpy as np
from specimens import (
    FOCAL,
    HEIGHT,
    LAYOUTS,
    NAMES,
    WIDTH,
    cameras,
    deform,
    measurement,
    specimen,
    unit,
)

STAGES = ["ref", "def"]
COUNT = 60000


def write(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def renderer(build):
    build.mkdir(exist_ok=True, parents=True)
    dll = build / ("raster.dll" if os.name == "nt" else "raster.so")
    if (
        not dll.exists()
        or dll.stat().st_mtime < Path(__file__).with_name("raster.cpp").stat().st_mtime
    ):
        subprocess.run(
            [str(Path(__file__).with_name("build.cmd").resolve())]
            if os.name == "nt"
            else [
                "c++",
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("raster.cpp").resolve()),
                "-o",
                dll.name,
            ],
            cwd=build,
            check=True,
        )
    func = ct.CDLL(str(dll.resolve())).render
    func.restype = None
    func.argtypes = [ct.c_int] * 6 + [ct.c_uint] + [ct.c_void_p] * 9
    return func


def mesh_data(name):
    v, f = specimen(name)
    v = np.ascontiguousarray(v, np.float64)
    f = np.ascontiguousarray(f, np.int32)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    lo, hi = np.sort(edges.astype(np.int64), axis=1).T
    _, inv, cnt = np.unique(lo * len(v) + hi, return_inverse=True, return_counts=True)
    assert cnt.max() == 2
    assert np.all(np.bincount(inv, weights=np.where(edges[:, 0] == lo, 1, -1))[cnt == 2] == 0)
    boundary = int((cnt == 1).sum())
    chi = len(v) - len(cnt) + len(f)
    assert (boundary == 0) == (name in ("torus", "perforated_mount"))
    rng = np.random.default_rng(791)
    state = []
    for vtx in (v, np.ascontiguousarray(deform(v))):
        a, b, c = vtx[f].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1) / 2
        assert area.min() > 0
        if not state:
            ids = rng.choice(len(f), COUNT, p=area / area.sum())
            bary = rng.dirichlet(np.ones(3), COUNT)
        q = np.ascontiguousarray(np.einsum("ni,nij->nj", bary, vtx[f[ids]]))
        state.append((vtx, q, unit(n[ids])))
    return (
        f,
        state,
        ids,
        bary,
        {
            "name": name,
            "faces": len(f),
            "vertices": len(v),
            "boundary_edges": boundary,
            "euler_characteristic": chi,
            "mesh_topology": "open" if boundary else "closed",
            "area_samples": COUNT,
        },
    )


def project(p, c):
    R, t = c[:9].reshape(3, 3), c[9:12]
    local = np.einsum("ni,ji->nj", p, R) + t
    return local[:, :2] * c[12] / local[:, 2:] + c[13:], local[:, 2]


def capture(render_fn, camera, verts, material, f, q, seed, ss):
    img = np.zeros((HEIGHT, WIDTH), np.float32)
    depth = np.zeros_like(img)
    face_id = np.full(depth.shape, -1, np.int32)
    vis = np.zeros(len(q), np.uint8)
    assert (
        verts.dtype == material.dtype == q.dtype == camera.dtype == np.float64
        and f.dtype == np.int32
    )
    args = [verts, material, f, q, camera, img, depth, vis, face_id]
    assert all(a.flags.c_contiguous for a in args)
    render_fn(WIDTH, HEIGHT, ss, len(verts), len(f), len(q), seed, *[a.ctypes.data for a in args])
    img = np.rint(cv2.GaussianBlur(img, (5, 5), 0.48)).clip(0, 255).astype(np.uint8)
    return img, depth, face_id, vis.astype(bool)


def save_view(args):
    fn, case, cam, i, f, state, seed, ss = args
    camera = np.r_[cam["R"][i].ravel(), cam["t"][i], FOCAL, WIDTH / 2, HEIGHT / 2]
    folder = case / "images" / f"cam_{i}"
    folder.mkdir(parents=True)
    result = []
    for step, (verts, q, normals) in enumerate(state):
        uv, z = project(q, camera)
        assert z.min() > 0
        image, depth, face_id, visible = capture(fn, camera, verts, state[0][0], f, q, seed, ss)
        mask = depth > 0
        assert mask.any() and not mask[[0, -1]].any() and not mask[:, [0, -1]].any()
        if not cv2.imwrite(str(folder / f"{step + 1:03}.bmp"), image):
            raise OSError(f"Could not write frame to {folder}")
        cosine = np.sum(normals * unit(cam["camera_centers"][i] - q), axis=1)
        # Geometrically visible is distinct from the frontal-view DIC criterion.
        use = visible & (cosine > 0.45)
        gray = cv2.remap(
            image, uv.astype(np.float32)[:, None, :].reshape(300, 200, 2), None, cv2.INTER_LINEAR
        ).ravel()
        # Independently check depth by intersecting centre rays with the recorded face.
        yy, xx = np.where(mask)
        sel = np.arange(0, len(yy), max(1, len(yy) // 3000))
        Y, X = yy[sel], xx[sel]
        rays = (
            np.einsum(
                "ni,ij->nj",
                np.c_[X - WIDTH / 2, Y - HEIGHT / 2, np.full(len(Y), FOCAL)],
                cam["R"][i],
            )
            / FOCAL
        )
        a, b, c = verts[f[face_id[Y, X]]].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        zz = ((a - cam["camera_centers"][i]) * n).sum(1) / (rays * n).sum(1)
        err = np.max(abs(zz - depth[Y, X]))
        if err > 0.0001:
            raise ValueError(f"Incorrect depth in {folder}: {err}")
        result.append((visible, use, gray, float(err), int(mask.sum())))
    return result


def save_region(gt, meta, obs):
    """Evaluation indices into the complete material arrays, never used for fitting."""
    ref, deformed = obs["ref_usable"], obs["def_usable"]
    regions = {
        "reference": ref.sum(0) >= 2,
        "deformed": deformed.sum(0) >= 2,
        "paired": (ref & deformed).sum(0) >= 2,
    }
    np.savez_compressed(gt / "measurement_mask.npz", **regions)
    meta["mesh_topology"] = "open" if meta["boundary_edges"] else "closed"
    meta.update(measurement(meta["name"], meta["layout"]))
    meta["measurement_points"] = {key: int(mask.sum()) for key, mask in regions.items()}
    write(gt / "meta.json", meta)


def run_case(root, name, layout, fn, threads, ss, seed, geometry):
    f, state, ids, bary, meta = geometry
    case = root / name / layout
    gt = case / "ground_truth"
    gt.mkdir(parents=True)
    cam = cameras(name, layout)
    np.savez(gt / "theoretical_camera_parameters.npz", **cam)
    p = state[0][1]
    q = state[1][1]
    np.save(gt / "theoretical_surface_points.npy", p)
    np.save(gt / "theoretical_deformed_surface_points_step001.npy", q)
    np.save(gt / "theoretical_deformation_field_step001.npy", q - p)
    np.savez_compressed(
        gt / "material.npz",
        vertices=state[0][0],
        deformed=state[1][0],
        triangles=f,
        sample_triangles=ids,
        barycentric=bary,
        normals=state[0][2],
        normals_def=state[1][2],
    )
    with ThreadPoolExecutor(max_workers=threads) as pool:
        views = list(
            pool.map(save_view, [(fn, case, cam, i, f, state, seed, ss) for i in range(12)])
        )
    obs = {}
    stats = dict(
        **meta,
        layout=layout,
        seed=seed,
        ss=ss,
        units="mm",
        reference="001.bmp",
        deformed="002.bmp",
        camera_radius_mm=480,
        incidence_cos_min=0.45,
    )
    for j, kind in enumerate(STAGES):
        vis, use, gray, err, pixels = map(np.array, zip(*(row[j] for row in views)))
        obs[kind + "_visible"] = vis
        obs[kind + "_usable"] = use
        obs[kind + "_gray"] = gray
        count = use.sum(0)
        stats[kind + "_visibility_pct"] = [float(100 * np.mean(count >= k)) for k in (1, 2, 3)]
        stats[kind + "_min_pixels"] = int(min(pixels))
        stats[kind + "_max_depth_check_mm"] = float(max(err))
        best = 0
        corr = []
        for a in range(12):
            for b in range(a + 1, 12):
                m = use[a] & use[b]
                if m.sum() >= 500:
                    corr.append(np.corrcoef(gray[a, m], gray[b, m])[0, 1])
                    best = max(best, int(m.sum()))
        if not best:
            raise ValueError("No stereo overlap")
        stats[kind + "_pair_corr_median"] = float(np.median(corr))
    common = obs["ref_usable"] & obs["def_usable"]
    stats["same_two_views_pct"] = float(100 * np.mean(common.sum(0) >= 2))
    stats["same_three_views_pct"] = float(100 * np.mean(common.sum(0) >= 3))
    stats["temporal_corr"] = float(
        np.corrcoef(obs["ref_gray"][common], obs["def_gray"][common])[0, 1]
    )
    np.savez_compressed(gt / "visibility.npz", **obs)
    save_region(gt, stats, obs)
    print(
        name,
        layout,
        stats["ref_visibility_pct"],
        stats["ref_pair_corr_median"],
        stats["temporal_corr"],
        flush=True,
    )
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path("runs/scene_build"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ss", type=int, default=2)
    parser.add_argument("--names", nargs="+", choices=NAMES, default=NAMES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    fn = renderer(args.build)
    results = []
    for name in args.names:
        geometry = mesh_data(name)
        for layout in LAYOUTS[name]:
            write(
                root / "status.json",
                {"pid": os.getpid(), "name": name, "layout": layout, "completed": len(results)},
            )
            results.append(
                run_case(
                    root,
                    name,
                    layout,
                    fn,
                    args.threads,
                    args.ss,
                    1301 + NAMES.index(name),
                    geometry,
                )
            )
            write(root / "cases.json", results)
    write(
        root / "status.json",
        {
            "pid": os.getpid(),
            "state": "complete",
            "completed": len(results),
            "seconds": time.perf_counter() - start,
        },
    )


if __name__ == "__main__":
    main()
