"""Render the complete simulation meshes for the gallery, independent of DIC results."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from generate import capture, renderer
from specimens import HEIGHT, NAMES, WIDTH, specimen, unit
from surfaces import frames, shade


def preview(render_fn, vertices, faces):
    p = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    a, b, c = p[f].transpose(1, 0, 2)
    normals = np.zeros_like(p)
    np.add.at(normals, f.ravel(), np.repeat(np.cross(b - a, c - a), 3, axis=0))
    normals = unit(normals)
    size = HEIGHT
    span = max(np.ptp(p @ rot.T, axis=0)[:2].max() for rot in frames())
    # A distant pinhole approximates orthographic projection. Use the generator's
    # depth buffer only to identify the visible triangle for each pixel.
    dist = 100000.0
    focal = dist * 0.93 * size / span
    for rot in frames():
        basis = rot * np.array([[1], [-1], [-1]])
        xyz = p @ basis.T
        t = -(xyz.max(0) + xyz.min(0)) / 2
        t[2] += dist
        camera = np.r_[basis.ravel(), t, focal, WIDTH / 2, HEIGHT / 2]
        _, _, face, _ = capture(render_fn, camera, p, p, f, p[:1], 1, 1)
        face = face[:, (WIDTH - size) // 2 : (WIDTH + size) // 2]
        rgb = np.full((size, size, 3), 255, np.uint8)
        y, x = np.where(face >= 0)
        xyz += t
        uv = xyz[:, :2] * focal / xyz[:, 2:] + size / 2
        for start in range(0, len(x), 65536):
            sl = slice(start, start + 65536)
            tri = f[face[y[sl], x[sl]]]
            a, b, c = uv[tri].transpose(1, 0, 2)
            target = np.column_stack((x[sl], y[sl]))
            weights = np.linalg.solve(np.stack([b - a, c - a], 2), (target - a)[..., None])[..., 0]
            weights = np.column_stack([1 - weights.sum(1), weights]) / xyz[tri, 2]
            n = unit(np.einsum("ij,ijk->ik", weights, normals[tri])) @ rot.T
            rgb[y[sl], x[sl]] = shade(np.where(n[:, 2:] < 0, -n, n))
        yield cv2.resize(rgb[:, :, ::-1], (720, 720), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/assets/specimens"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    fn = renderer(Path("runs/scene_build"))
    for name in NAMES:
        print(name, flush=True)
        for view, im in zip(("front", "oblique"), preview(fn, *specimen(name))):
            path = args.out / f"{name}-{view}.webp"
            if not cv2.imwrite(str(path), im, [cv2.IMWRITE_WEBP_QUALITY, 101]):
                raise OSError(path)


if __name__ == "__main__":
    main()
