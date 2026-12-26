"""Run NDeF-DIC on a calibrated view set."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import evaluation, motion, stereo, tracks
from .surface import Surface


def cameras(case):
    path = case / "cameras.npz"
    if not path.exists():
        path = case / "ground_truth/theoretical_camera_parameters.npz"
    with np.load(path) as data:
        cam = dict(data)
    if not 3 <= len(cam["K"]) <= 63 or np.any(cam["distortion"]) or np.any(cam["K"][:, 0, 1]):
        raise ValueError("Need 3 to 63 undistorted zero-skew cameras")
    cam["camera_centers_world"] = cam["camera_centers"]
    cam["dist"] = cam["distortion"]
    cam["image_paths"] = [str(case / "images" / name / "001.bmp") for name in cam["cam_names"]]
    for image in cam["image_paths"]:
        for name in ("001.bmp", "002.bmp"):
            if not Path(image).with_name(name).is_file():
                raise FileNotFoundError(Path(image).with_name(name))
    return cam


def run(case, out, quick=False):
    if not torch.cuda.is_available():
        raise RuntimeError("The solver requires a CUDA-enabled PyTorch installation")
    torch.set_num_threads(4)
    cv2.setNumThreads(4)
    start = time.perf_counter()
    cam = cameras(case)
    out.mkdir(exist_ok=True, parents=True)
    print("Matching calibrated views", flush=True)
    tr = tracks.match(cam)
    tr = stereo.combine(cam, tr, stereo.augment(cam, tr, out / "stereo.npz"))
    print("Building surface", flush=True)
    surface = Surface(out, cam, tr, quick)
    reference = surface.fit(4 if quick else 300)
    batch = motion.prepare(cam, tr, surface, reference, case / "images")
    model = motion.fit(batch, 4 if quick else 300)
    torch.save({"surface": reference.state_dict(), "motion": model.state_dict()}, out / "models.pt")
    # Only after both fits, evaluate at the benchmark rays or reconstructed anchors.
    field = {}
    gt = case / "ground_truth"
    if (gt / "measurement_mask.npz").exists():
        from .rays import RayIntersections

        ref = evaluation.reference(case, cam)
        xyz, normals, mask, d = evaluation.region(gt, "paired")
        ids = np.flatnonzero(mask)
        loc = np.searchsorted(ref["sample_id"], ids)
        np.testing.assert_array_equal(ref["sample_id"][loc], ids)
        rays = {k: ref[k] for k in ("cameras", "uv")}
        full = RayIntersections(rays, surface.base, cam, tr, surface).points(reference)
        np.savez_compressed(out / "reference.npz", **ref, reconstructed=full.cpu().numpy())
        points = full[loc]
        field.update(
            points=xyz,
            normals=normals,
            edge=d <= 5,
            sample_id=ids,
            truth=np.load(gt / "theoretical_deformation_field_step001.npy")[ids],
        )
    else:
        points = reference(surface.x, surface.n)
    u = model(points).cpu().numpy()
    field.update(reconstructed=points.cpu().numpy(), displacement=u, valid=np.isfinite(u).all(1))
    np.savez_compressed(out / "field.npz", **field)
    metrics = evaluation.scores(field)
    metrics.update(quick=quick, elapsed_s=time.perf_counter() - start)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report, encoding="utf8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--quick", action="store_true", help="Four steps per fit for smoke testing only"
    )
    args = parser.parse_args()
    run(args.case, args.output, args.quick)
