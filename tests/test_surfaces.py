import numpy as np

from demo.surfaces import comparison, frames


def test_orthographic_frame_orientation():
    front, oblique = frames()
    np.testing.assert_allclose(front, np.eye(3))
    np.testing.assert_allclose(oblique @ oblique.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(oblique), 1.0)
    assert np.all(oblique[2] > 0)


def test_independent_geometry_shared_scale():
    x, y = np.meshgrid(np.linspace(-1, 1, 32), np.linspace(-1, 1, 32))
    truth = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    shifted = truth + np.array([0.4, 0.0, 0.0])
    views, scale = comparison(truth, shifted, size=128)
    for row, rotation in zip(views, frames()):
        left, right = [np.nonzero((img != 255).any(axis=2))[1].mean() for img in row]
        np.testing.assert_allclose(right - left, 0.4 * scale * rotation[0, 0], atol=1)
