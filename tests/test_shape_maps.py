import numpy as np

from demo.shape_maps import error_palette, signed_error, views, visible_samples


def test_signed_normal_distance_in_micrometres():
    x = np.zeros((4, 3))
    r = np.array([[1.0, 0.0, 0.012], [0.0, 0.0, 0.012], [0.0, 0.0, 0.4], [0.0, 0.0, np.nan]])
    n = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(signed_error(x, r, n), [12, -12, 0, np.nan], equal_nan=True)


def test_occlusion_selects_front_layer_even_off_center():
    xyz = np.array([[0, 0, -2], [0.1, 0, 2]], float)
    cloud = xyz, np.tile([0.0, 0.0, 1.0], (2, 1)), np.ones(2)
    idx, hit = visible_samples(cloud, np.eye(3), np.ones(2, bool), np.zeros(2), 10, 101)
    assert hit[50, 50] and idx[50, 50] == 1
    assert not hit[0, 0]


def test_colour_limits_do_not_change_scores():
    x, y = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(-1, 1, 20))
    xyz = np.column_stack([x.ravel(), y.ravel(), 0.1 * x.ravel()])
    n = np.tile(np.array([-0.1, 0, 1]) / np.sqrt(1.01), (len(xyz), 1))
    rows, _, height, e = views(xyz, xyz + 0.2 * n, n, False, 128)
    np.testing.assert_allclose(e, 200)
    np.testing.assert_allclose([height.norm.vmin, height.norm.vmax], [-0.1, 0.1])
    for row in rows:
        assert len(row) == 3
        np.testing.assert_array_equal(row[2][64, 64], error_palette().to_rgba(100, bytes=True)[:3])
