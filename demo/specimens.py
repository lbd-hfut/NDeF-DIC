"""Reference surfaces and two camera protocols. All lengths in mm."""

import numpy as np

NAMES = ["rough_sleeve", "gaussian_sheet", "torus", "perforated_mount", "twisted_blade"]
LAYOUTS = {name: ("around", "side") if name == "rough_sleeve" else ("side",) for name in NAMES}
WIDTH, HEIGHT = 1440, 1080
FOCAL = 8 / 0.00345


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def grid(x, y, z, wrap_u=False, wrap_v=False):
    p = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    k = np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
    if wrap_u:
        k = np.column_stack((k, k[:, 0]))
    if wrap_v:
        k = np.vstack((k, k[0]))
    a, b, c, d = [s.ravel() for s in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1])]
    return p.reshape(-1, 3), np.vstack((np.c_[a, b, c], np.c_[a, c, d]))


def mount():
    # Smooth unions of a filleted rectangular flange, three bosses and a stiffening rib.
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    def union(a, b, r=2.2):
        h = np.maximum(r - np.abs(a - b), 0)
        return np.minimum(a, b) - h * h / (4 * r)

    def block(u, v, w, r):
        return (
            np.sqrt(
                np.maximum(u + r, 0) ** 2 + np.maximum(v + r, 0) ** 2 + np.maximum(w + r, 0) ** 2
            )
            + np.minimum(np.maximum(np.maximum(u, v), w) + r, 0)
            - r
        )

    step = 0.48
    x, y, z = [np.arange(-s, s, step, dtype=np.float32) + 0.031 for s in (78, 60, 35)]
    X = x[None, :]
    Y = y[:, None]
    holes = [
        (-37, -9, 15, 23),
        (28, 17, 10, 18),
        (35, -26, 6, 12),
        (-57, 38, 5, 0),
        (58, 38, 5, 0),
        (-57, -38, 5, 0),
        (58, -38, 5, 0),
    ]
    solid = np.empty((len(z), len(y), len(x)), np.float32)
    for j, w in enumerate(z):
        a = block(abs(X) - 72, abs(Y) - 51, abs(w) - 8, 6)
        a = union(a, block(abs(X + 4) - 36, abs(Y - 0.4 * X - 5) - 6, abs(w - 9) - 7, 3), 4)
        for h, k, r, R in holes:
            if R:
                rho = np.hypot(X - h, Y - k)
                a = union(a, block(rho - R, -20, abs(w - 12) - 10, 2), 3)
        for h, k, r, R in holes:
            a = -union(-a, np.hypot(X - h, Y - k) - r, 2)
        solid[j] = a
    img = vtk.vtkImageData()
    img.SetDimensions(len(x), len(y), len(z))
    img.SetOrigin(float(x[0]), float(y[0]), float(z[0]))
    img.SetSpacing(step, step, step)
    img.GetPointData().SetScalars(numpy_to_vtk(solid.ravel(), deep=True))
    mc = vtk.vtkFlyingEdges3D()
    mc.SetInputData(img)
    mc.SetValue(0, 0.0)
    mc.Update()
    mesh = mc.GetOutput()
    p = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    f = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
    a, b, c = p[f].transpose(1, 0, 2)
    if (a * np.cross(b, c)).sum() < 0:
        f = f[:, ::-1]
    return p, f


def specimen(name):
    rng = np.random.default_rng(413)
    if name == "rough_sleeve":
        # Random compact bumps in the physical material coordinates. The two ends are open.
        a, y = np.meshgrid(np.arange(800) * 2 * np.pi / 800, np.linspace(-59, 59, 257))
        r = np.full_like(a, 61.0)
        for _ in range(64):
            cx, cy = rng.uniform([0, -65], [2 * np.pi, 65])
            sx, sy = rng.uniform(7, 19, 2)
            d2 = (122 * np.sin((a - cx) / 2) / sx) ** 2 + ((y - cy) / sy) ** 2
            r += rng.uniform(-6, 6) * np.exp(-0.5 * d2)
        return grid(r * np.sin(a), y, r * np.cos(a), True)
    if name == "gaussian_sheet":
        x, y = np.meshgrid(np.linspace(-77, 77, 401), np.linspace(-54, 54, 281))
        z = np.zeros_like(x)
        for _ in range(24):
            u, v = rng.uniform([-77, -54], [77, 54])
            sx, sy = rng.uniform(9, 24, 2)
            z += rng.uniform(-14, 14) * np.exp(-0.5 * (((x - u) / sx) ** 2 + ((y - v) / sy) ** 2))
        z -= z.mean()
        return grid(x, y, 18 * z / abs(z).max())
    if name == "torus":
        a, v = np.meshgrid(2 * np.pi * np.arange(720) / 720, 2 * np.pi * np.arange(300) / 300)
        r = 51 + 21 * np.cos(v)
        return grid(r * np.cos(a), r * np.sin(a), 21 * np.sin(v), True, True)
    if name == "twisted_blade":
        u, y = np.meshgrid(np.linspace(-1, 1, 241), np.linspace(-74, 74, 401))
        t = y / 74
        theta = np.radians(54 * t + 8 * t * t)
        chord = (39 - 11 * t - 4 * t**2) * u
        camber = (8 + 4 * t) * (1 - u * u)
        return grid(
            chord * np.cos(theta) - camber * np.sin(theta) + 15 * t * t - 6,
            y,
            chord * np.sin(theta) + camber * np.cos(theta) + 6 * t,
        )
    if name == "perforated_mount":
        return mount()
    raise KeyError(name)


def deform(p):
    # Smooth nonrigid displacement in the same world frame for every specimen.
    x, y, z = p.T
    return p + np.stack(
        (
            0.24 + 0.002 * y + 0.12 * np.sin(z / 28),
            -0.16 + 0.002 * x + 0.09 * np.cos(y / 27),
            0.34 * np.cos(x / 37) * np.sin(y / 42) + 0.001 * z,
        ),
        axis=1,
    )


def measurement(name, layout):
    if layout not in LAYOUTS[name]:
        raise ValueError(f"Unsupported measurement: {name}/{layout}")
    if name == "rough_sleeve":
        return {
            "topology": "closed",
            "scope": "full_circumference" if layout == "around" else "partial",
        }
    return {"topology": "open", "scope": "visible_side"}


def cameras(name, layout):
    measurement(name, layout)
    theta = np.arange(12) * np.pi / 6
    if layout == "side":
        a, b = np.meshgrid(np.linspace(-0.52, 0.52, 4), [-0.38, 0, 0.38])
        look = unit(np.c_[a.ravel(), b.ravel(), np.ones(12)])
    else:
        el = np.radians(np.tile([16, -16], 6))
        look = np.c_[np.sin(theta) * np.cos(el), np.sin(el), np.cos(theta) * np.cos(el)]
    C = 480 * look
    right = unit(np.cross(-look, [0, 1, 0]))
    R = np.stack((right, np.cross(-look, right), -look), 1)
    t = -(R @ C[..., None])[..., 0]
    K = np.tile([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1.0]], (12, 1, 1))
    np.testing.assert_allclose(np.linalg.det(R), 1, atol=1e-10)
    return {
        "K": K,
        "R": R,
        "t": t,
        "camera_centers": C,
        "distortion": np.zeros((12, 5)),
        "cam_names": np.array([f"cam_{i}" for i in range(12)]),
        "image_width": WIDTH,
        "image_height": HEIGHT,
        "coordinate_convention": "world_to_camera: X_cam = R @ X_world + t",
    }
