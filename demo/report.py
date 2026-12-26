"""Render the reference surfaces and displacement fields produced by python -m ndef_dic."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm
from scipy.ndimage import distance_transform_edt

CASES = {
    "rough_sleeve/around": "Rough sleeve   /   Surround",
    "rough_sleeve/side": "Rough sleeve   /   One side",
    "gaussian_sheet/side": "Gaussian sheet",
    "torus/side": "Torus",
    "perforated_mount/side": "Seven-hole mount",
    "twisted_blade/side": "Twisted blade",
}
NAVY, TEAL, TEXT = "#123451", "#007872", "#405c70"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "text.color": NAVY,
        "axes.edgecolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
    }
)


def project(p, back=False, surround=False):
    # Orthographic splats. Keep the nearest sample and leave wide gaps blank.
    p = p * np.array([-1, 1, -1]) if back else p
    xy = p[:, :2]
    uv = np.rint(
        178 + (xy - (xy.max(0) + xy.min(0)) / 2) * (336 / np.ptp(xy, axis=0).max())
    ).astype(int)
    idx = np.full((357, 357), -1)
    order = np.argsort(-p[:, 2])
    if surround:
        # Keep the two hemispheres separate to avoid rear points showing through gaps.
        order = order[p[order, 2] >= 0]
    flat, front = np.unique(357 * uv[order, 1] + uv[order, 0], return_index=True)
    idx.flat[flat] = order[front]
    distance, near = distance_transform_edt(idx < 0, return_indices=True)
    return np.ma.masked_where(distance > 4.0, idx[tuple(near)])


def palette(limit):
    levels = np.linspace(-limit, limit, 33)
    return ScalarMappable(norm=BoundaryNorm(levels, 256), cmap="RdBu_r")


def bar(fig, scale, box):
    m = scale.norm.vmax
    axis = fig.add_axes(box)
    fig.colorbar(scale, cax=axis, extend="both", ticks=np.linspace(-m, m, 5), format="%g")
    axis.tick_params(labelsize=9, length=3)


def text(fig, x, y, s, size=11, color=NAVY, weight="normal", ha="left"):
    fig.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="center")


def panel(fig, rect, idx, values, scale):
    ax = fig.add_axes(rect)
    image = np.ma.array(values[idx.data], mask=idx.mask)
    ax.imshow(image, origin="lower", interpolation="nearest", cmap=scale.cmap, norm=scale.norm)
    ax.axis("off")


def header(fig, title, sub):
    text(fig, 0.052, 0.963, "NDeF-DIC     /     3D DISPLACEMENT", 10, TEAL, "bold")
    text(fig, 0.052, 0.92, title, 23, NAVY, "bold")
    text(fig, 0.052, 0.883, sub, 10, TEXT)


def metrics(d):
    valid = d["valid"]
    err = (d["displacement"] - d["truth"]) * 1000
    return [
        np.sqrt(np.mean(np.sum(err[m] ** 2, 1)))
        for m in (valid, valid & ~d["edge"], valid & d["edge"])
    ]


def overview(pdf, fields, out):
    fig = plt.figure(figsize=(11, 11))
    header(
        fig,
        "Six calibrated measurements",
        "Synthetic speckle pairs   /   12 pinhole cameras   /   Smooth deformation   /   World coordinates",
    )
    scale = palette(400)
    for i, (key, d) in enumerate(fields.items()):
        col, row = i % 3, i // 3
        x, y = 0.055 + 0.29 * col, 0.61 - 0.263 * row
        text(fig, x + 0.126, y + 0.224, CASES[key], 11, NAVY, "bold", "center")
        panel(
            fig,
            [x, y, 0.252, 0.207],
            project(d["points"], surround=key.endswith("around")),
            1000 * d["displacement"][:, 2],
            scale,
        )
    bar(fig, scale, [0.924, 0.422, 0.012, 0.335])
    text(fig, 0.93, 0.789, "W (µm)", 10, TEXT, "bold", "center")
    text(fig, 0.052, 0.312, "Vector RMSE   /   µm", 15, NAVY, "bold")
    text(fig, 0.94, 0.312, "Interior > 5 mm from boundary   ·   Edge ≤ 5 mm", 10, TEXT, ha="right")
    xs = [0.052, 0.47, 0.60, 0.76, 0.92]

    def table_row(y, values, heading=False):
        for j, (x, s) in enumerate(zip(xs, values)):
            text(
                fig,
                x,
                y,
                s,
                11,
                TEAL if heading else NAVY,
                "bold" if heading else "normal",
                "right" if j else "left",
            )

    table_row(0.273, ["Specimen and layout", "Finite / paired", "Full", "Interior", "Edge"], True)
    for i, (key, d) in enumerate(fields.items()):
        table_row(
            0.243 - 0.029 * i,
            [
                CASES[key],
                f"{d['valid'].sum():,} / {len(d['points']):,}",
                *[f"{x:.2f}" for x in metrics(d)],
            ],
        )
    text(
        fig,
        0.052,
        0.048,
        "Maps show estimated W. Each score uses the Euclidean displacement error over finite paired samples.",
        10,
        TEXT,
    )
    text(
        fig,
        0.052,
        0.025,
        "Front views show the visible projection. Scores include the entire paired region, including the back of the surround case.",
        10,
        TEXT,
    )
    fig.savefig(out / "figures/overview.png", dpi=160)
    pdf.savefig(fig, dpi=165)
    plt.close(fig)


def sheet(pdf, key, d, out, back=False):
    fig = plt.figure(figsize=(11, 11.7))
    view = "Back" if back else "Front"
    header(
        fig,
        CASES[key] + "    ·    " + view,
        f"Vector RMSE   {metrics(d)[0]:.2f} µm     /     {len(d['points']):,} paired samples     /     Orthographic view of the reference surface",
    )
    idx = project(d["points"], back, key.endswith("around"))
    for x, name in zip([0.17, 0.43, 0.786], ["Ground truth", "NDeF-DIC", "Signed error"]):
        text(fig, x, 0.837, name, 14, NAVY, "bold", "center")
    for i, label in enumerate("UVW"):
        y = 0.553 - 0.244 * i
        a = d["truth"][:, i] * 1000
        b = d["displacement"][:, i] * 1000
        scale = palette([600, 400, 400][i])
        error = palette(24)
        text(fig, 0.028, y + 0.121, label, 15, TEAL, "bold", "center")
        for x, v, c in zip([0.043, 0.303, 0.659], [a, b, b - a], [scale, scale, error]):
            panel(fig, [x, y, 0.254, 0.242], idx, v, c)
        bar(fig, scale, [0.562, y + 0.025, 0.012, 0.193])
        bar(fig, error, [0.92, y + 0.025, 0.012, 0.193])
    text(
        fig,
        0.052,
        0.044,
        "All scales in µm. Truth and estimate share a scale per component. Error = estimate − truth, saturated at ±24 µm.",
        10,
        TEXT,
    )
    text(
        fig,
        0.052,
        0.021,
        "Blank areas are unmeasured or outside the projection. Colour limits do not affect the reported errors.",
        10,
        TEXT,
    )
    if key == "torus/side":
        fig.savefig(out / "figures/torus.png", dpi=160)
    pdf.savefig(fig, dpi=165)
    plt.close(fig)


def reference_pages(pdf, root, fields, out):
    from surfaces import comparison

    gallery = plt.figure(figsize=(12, 15))
    text(gallery, 0.035, 0.973, "NDeF-DIC     /     REFERENCE SURFACES", 14, TEAL, "bold")
    for x, label in [(0.356, "Front"), (0.774, "Oblique")]:
        text(gallery, x, 0.943, label, 16, NAVY, "bold", "center")
    for j in range(4):
        text(
            gallery,
            0.255 + j * 0.206,
            0.92,
            ["Ground truth", "NDeF-DIC"][j % 2],
            12,
            TEXT,
            "bold",
            "center",
        )
    for i, (key, d) in enumerate(fields.items()):
        print("Rendering", key, flush=True)
        path = root / key / "reference.npz"
        paired = True
        if path.exists():
            with np.load(path) as ref:
                if "reconstructed" in ref:
                    paired = False
                    p, r = ref["points"], ref["reconstructed"]
                    loc = np.searchsorted(ref["sample_id"], d["sample_id"])
                    np.testing.assert_array_equal(ref["sample_id"][loc], d["sample_id"])
                    np.testing.assert_allclose(r[loc], d["reconstructed"], equal_nan=True)
        if paired:
            p, r = d["points"], d["reconstructed"]
        valid = np.isfinite(r).all(1)
        rmse = 1000 * np.sqrt(np.mean(np.sum((p[valid] - r[valid]) ** 2, axis=1)))
        images, scale = comparison(p, r)
        fig = plt.figure(figsize=(11, 11.7))
        text(fig, 0.052, 0.961, "NDeF-DIC     /     REFERENCE SURFACE", 10, TEAL, "bold")
        text(fig, 0.052, 0.92, CASES[key], 23, NAVY, "bold")
        region = "paired" if paired else "reference"
        text(
            fig,
            0.052,
            0.883,
            f"3D position RMSE   {rmse:.2f} µm     /     {valid.sum():,} of {len(p):,} {region} samples     /     Matched orthographic views",
            11,
            TEXT,
        )
        for x, label in [(0.317, "Ground truth"), (0.742, "NDeF-DIC")]:
            text(fig, x, 0.835, label, 15, NAVY, "bold", "center")
        y = 0.776 - i * 0.144
        name = CASES[key].split("   /")[0]
        text(gallery, 0.027, y + 0.083, name, 10, NAVY, "bold")
        text(
            gallery,
            0.027,
            y + 0.065,
            "Surround" if key.endswith("around") else "One side",
            10,
            TEXT,
        )
        text(gallery, 0.027, y + 0.038, f"{rmse:.2f} µm", 12, TEAL, "bold")
        for row, view in enumerate(["Front", "Oblique"]):
            bottom = 0.467 - 0.367 * row
            fig.text(
                0.058,
                bottom + 0.17,
                view,
                ha="center",
                va="center",
                rotation=90,
                fontsize=14,
                color=TEAL,
                fontweight="bold",
            )
            for col, img in enumerate(images[row]):
                for plot, box in [
                    (fig, [0.133 + 0.425 * col, bottom, 0.368, 0.346]),
                    (gallery, [0.17 + 0.206 * (2 * row + col), y, 0.17, 0.136]),
                ]:
                    ax = plot.add_axes(box)
                    ax.imshow(img, origin="lower", interpolation="lanczos")
                    ax.axis("off")
        length = 20 * scale / images[0][0].shape[0] * 0.368
        fig.add_artist(
            plt.Line2D(
                [0.055, 0.055 + length],
                [0.074, 0.074],
                transform=fig.transFigure,
                lw=2.4,
                color=NAVY,
            )
        )
        text(fig, 0.066 + length, 0.074, "20 mm", 10, NAVY, "bold")
        text(
            fig,
            0.052,
            0.047,
            "Front view along −Z. Oblique view from 43° azimuth and 28° elevation. All four panels use the same physical scale.",
            10,
            TEXT,
        )
        text(
            fig,
            0.052,
            0.023,
            "Shading is computed independently from each point set. Gaps indicate missing support. RMSE uses the original 3D coordinates.",
            10,
            TEXT,
        )
        fig.savefig(out / "figures" / ("surface-" + key.replace("/", "-") + ".png"), dpi=150)
        pdf.savefig(fig, dpi=155)
        plt.close(fig)
    text(
        gallery,
        0.027,
        0.028,
        "Values are 3D position RMSEs. Each row uses a common scale and lighting. The single-sided views show only measured regions.",
        11,
        TEXT,
    )
    gallery.savefig(out / "figures/surfaces.png", dpi=150)
    plt.close(gallery)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fields = {}
    for key in CASES:
        with np.load(args.results / key / "field.npz") as src:
            fields[key] = dict(src)
    (args.output / "figures").mkdir(exist_ok=True, parents=True)
    with PdfPages(
        args.output / "NDeF-DIC.pdf",
        metadata={
            "Title": "NDeF-DIC | Reference surfaces and 3D displacement",
            "Author": "NDeF-DIC",
        },
    ) as pdf:
        overview(pdf, fields, args.output)
        for key, d in fields.items():
            sheet(pdf, key, d, args.output)
            if key.endswith("around"):
                sheet(pdf, key, d, args.output, True)
        reference_pages(pdf, args.results, fields, args.output)


if __name__ == "__main__":
    main()
