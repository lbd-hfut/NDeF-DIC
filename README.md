# NDeF-DIC

**Multi-view digital image correlation for continuous 3D displacement measurement**

[Interactive demo · 交互算例](https://lbd-hfut.github.io/NDeF-DIC/) · [Surface and displacement atlas · 形貌与位移图集 PDF](docs/NDeF-DIC.pdf) · [Run the six cases](#run-the-six-cases) · [MIT license](LICENSE)

NDeF-DIC reconstructs a continuous reference surface from calibrated speckle images and fits a single displacement field in world coordinates. The six synthetic measurements below use the same smooth, low-spatial-frequency deformation on five specimens. The rough sleeve is measured both around its circumference and from one side.

本项目从标定后的多视角散斑图像重建连续参考曲面，求解三维位移场。网页顶部可查看完整试件的青蓝色正视图和斜视图。选择试件和相机布置后，点击「形貌与误差」查看可测区的真值、重建和法向误差云图。PDF 同时收录了三个位移分量及其有符号误差。

[![Estimated W displacement for six measurements with full, interior and boundary vector RMSE](docs/figures/overview.png)](docs/NDeF-DIC.pdf)

## Reference height and signed normal error

[![Front and oblique triplets of true world Z, reconstructed world Z and signed normal error for six cases](docs/figures/surface-maps.png)](https://lbd-hfut.github.io/NDeF-DIC/NDeF-DIC.pdf#page=21)

For each view, read **ground truth → NDeF-DIC → signed normal error**. Purple through yellow maps world Z in mm, using the same ground-truth range across both views of each case. Changing the viewpoint does not change the height axis.

The [error maps](demo/shape_maps.py) project the 3D position difference onto the unit ground-truth normal at each corresponding sample. Red indicates a positive offset, blue a negative offset. All cases share the same discrete scale in µm, with a central band from −2 to +2 and saturation beyond ±100. The normal RMSE beside each row includes all finite reference samples, including values beyond the colour limits. The full-size maps occupy PDF pages 15–20 and the six-case summary is on page 21.

## Shaded reference surfaces

[![Ground truth and reconstructed reference surfaces in front and oblique views for all six measurements](docs/figures/surfaces.png)](docs/NDeF-DIC.pdf)

Each row shows a front view and an oblique view (43° azimuth, 28° elevation). Within each pair, ground truth is on the left and the NDeF-DIC reconstruction on the right. [The renderer](demo/surfaces.py) estimates normals independently from the two sets of 3D coordinates. Lighting and physical scale are shared within each row. Shading shows orientation.

The 3D position RMSE in this shaded gallery includes both normal and tangential offsets. It uses the original 3D coordinate differences at corresponding reference samples. The surface panels cover points visible to at least two qualifying cameras in the reference frame. Displacement additionally requires two common views in both frames. Select a shaded page below for a full-size comparison with a 20 mm scale bar.

## Explore a measurement

The [viewer](https://lbd-hfut.github.io/NDeF-DIC/) opens with the complete simulated specimens in teal. Select a specimen, then use 查看双视图 to inspect both angles. The maps below the cameras show the measurable region only. Drag to rotate, scroll to zoom, then select a camera and switch frames. The [PDF](docs/NDeF-DIC.pdf) shows the **solved** fields. The viewer also works offline by opening [docs/index.html](docs/index.html) after cloning the repository.

| Specimen | Camera layout | Displacement pages | Shaded page | Height and error page |
| --- | --- | ---: | ---: | ---: |
| 随机凹凸筒 · Rough sleeve | [Surround](https://lbd-hfut.github.io/NDeF-DIC/#rough_sleeve/around) | 2–3 | [9](docs/figures/surface-rough_sleeve-around.png) | [15](docs/figures/maps-rough_sleeve-around.png) |
| 随机凹凸筒 · Rough sleeve | [One side](https://lbd-hfut.github.io/NDeF-DIC/#rough_sleeve/side) | 4 | [10](docs/figures/surface-rough_sleeve-side.png) | [16](docs/figures/maps-rough_sleeve-side.png) |
| 高斯峰谷面 · Gaussian sheet | [One side](https://lbd-hfut.github.io/NDeF-DIC/#gaussian_sheet/side) | 5 | [11](docs/figures/surface-gaussian_sheet-side.png) | [17](docs/figures/maps-gaussian_sheet-side.png) |
| 环面 · Torus | [One side](https://lbd-hfut.github.io/NDeF-DIC/#torus/side) | 6 | [12](docs/figures/surface-torus-side.png) | [18](docs/figures/maps-torus-side.png) |
| 七孔加强座 · Seven-hole mount | [One side](https://lbd-hfut.github.io/NDeF-DIC/#perforated_mount/side) | 7 | [13](docs/figures/surface-perforated_mount-side.png) | [19](docs/figures/maps-perforated_mount-side.png) |
| 扭转叶片 · Twisted blade | [One side](https://lbd-hfut.github.io/NDeF-DIC/#twisted_blade/side) | 8 | [14](docs/figures/surface-twisted_blade-side.png) | [20](docs/figures/maps-twisted_blade-side.png) |

### Reading the maps

The torus example shows **U, V and W** along the world X, Y and Z axes. Ground truth and prediction share the same levels within each row. Signed error is prediction minus truth. The ±24 µm display limit applies only to the error colours.

[![Torus displacement components, ground truth, NDeF-DIC and signed errors in micrometres](docs/figures/torus.png)](docs/NDeF-DIC.pdf)

The **9.00 µm** mean is the arithmetic mean of six full-field vector RMSEs. Each case uses the square root of the mean squared Euclidean error over finite paired predictions. The simulator samples 60,000 material points per case by area. A paired point has at least two common unobstructed cameras with incidence cosine above 0.45 in both frames. The six cases contain 256,650 paired points in total. The edge band extends 5 mm from a free or visibility boundary, measured approximately along the reference mesh. A finite prediction can include extrapolation near that boundary.

These measurements use theoretical calibration, 12 pinhole cameras and 1440 × 1080 synthetic images. They quantify smooth displacements under these conditions. Fine spatial features, large rotations and calibration uncertainty require separate validation.

## Method

1. **Calibrated matching.** [Feature tracks](ndef_dic/tracks.py) and [rectified stereo](ndef_dic/stereo.py) supply reference samples. Visibility and local tangent agreement help separate nearby surface layers.
2. **Continuous reference surface.** [Boundary-adaptive local polynomials](ndef_dic/geometry.py) are blended in 3D with anisotropic support. Two single-scale neural branches correct the surface along its normals using [multi-view intensity correlation](ndef_dic/surface.py). The fit uses no specimen-specific geometry.
3. **3D displacement.** A [sinusoidal network](ndef_dic/networks.py) with five 32-unit hidden layers and first-layer frequency 5 uses one physical scale for all three axes. [Temporal correlation](ndef_dic/motion.py) projects the centre displacement into each camera and translates a 5 × 5 pixel window. The objective is zero-normalized sum of squared differences with quintic B-spline sampling.
4. **Evaluation.** After both fits, the simulator supplies query pixels and camera indices for the paired samples. [Ray intersection](ndef_dic/rays.py) selects the reconstructed layer. [Scoring](ndef_dic/evaluation.py) uses the ground truth only for evaluation, including region selection and boundary distance.

## Run the six cases

Use Python 3.10 or newer, a CUDA-capable NVIDIA GPU and a C++17 compiler for the CPU image generator. On Windows install the Visual Studio C++ build tools. On Linux the generator calls `c++`. The tested system used Windows, Python 3.10, PyTorch 2.6 with CUDA 12.4 and an RTX 4070 with 12 GB.

Clone the project, activate a fresh virtual environment and install [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) for your GPU. From the repository root run

```bash
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available()"
python demo/run_all.py
```

The [batch runner](demo/run_all.py) generates the six image sets in `data/six/` on first use, solves each case in a separate process, then writes `results/six/report/NDeF-DIC.pdf`. A complete existing input directory is reused. Choose a new `--data` or `--output` directory to keep runs separate.

For a single torus case use a fresh input directory. The [generator](demo/generate.py) renders procedural speckles attached to reference material coordinates in both frames.

```bash
python demo/generate.py --out data/example --names torus
python -m ndef_dic --case data/example/torus/side --output results/example
```

Append `--quick` to the solver command for a four-step smoke test. The published runs use 300 reference and 300 displacement steps. Numerical results may vary slightly across hardware and library versions.

### Inputs and local outputs

For your own measurements, supply `cameras.npz` and matching grayscale pairs `images/<cam_name>/001.bmp` and `002.bmp` under the case directory. The current pipeline expects undistorted zero-skew views, a dark background (foreground intensity above 12), overlapping views with angular separation, and lengths in millimetres. The spatial defaults are calibrated for the scale of these demos.

Use the [camera generator](demo/specimens.py) as the schema. For N cameras store `K` and `R` as N × 3 × 3, `t` and `camera_centers` as N × 3, `distortion` as N × 5 zeros and `cam_names` as N Unicode strings. The convention is `X_camera = R @ X_world + t`. Without simulator data, output positions are the reconstructed anchors.

- `reference.npz` stores the full reference region, unit ground-truth normals and reconstructed coordinates in mm for benchmark cases.
- `field.npz` contains `reconstructed` and `displacement` in mm and the finite prediction mask `valid`. Benchmark fields also include `truth`, `points`, `sample_id`, `normals` and `edge`.
- `metrics.json` records sample counts, elapsed time and, for the demos, vector RMSE in µm.
- `base.npz`, `stereo.npz` and `models.pt` keep fitted geometry, stereo support and network weights locally.

The repository includes the [scene generator](demo/), lossless WebP input frames and compact scene data for the viewer, plus the report and its preview figures. Generated numerical fields, weights and run directories are excluded from version control.

Run `python demo/preview.py` to regenerate the complete specimen previews from the simulator meshes. They are independent of the measurement masks and are never used for fitting.

Run `python -m pytest -q` for the numerical tests. To regenerate the atlas from six completed cases, run `python demo/report.py results/six results/six/report`.
