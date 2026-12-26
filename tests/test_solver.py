import numpy as np
import pytest
import torch

from ndef_dic.__main__ import cameras
from ndef_dic.evaluation import scores
from ndef_dic.networks import Displacement, NormalResidual
from ndef_dic.tracks import triangulate


def test_global_scale_and_gradient():
    net = Displacement(torch.zeros(3), torch.tensor([4.0, 1.0, 0.25]), 0.2)
    torch.testing.assert_close(net.coord_scale, torch.full((1, 3), 4.0))
    x = torch.rand(7, 3, requires_grad=True)
    net(x).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0


def test_residual_is_normal_and_progressive():
    x = torch.randn(12, 3)
    n = torch.zeros_like(x)
    n[:, 2] = 1
    model = NormalResidual(x)
    model.progress(0.2)
    torch.testing.assert_close(model(x, n), model.coarse(x, n))
    model.progress(1)
    assert model.gate.item() == 1
    torch.testing.assert_close(model(x, n)[:, :2], x[:, :2])


def test_vector_rmse_and_missing_values():
    pred = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, np.nan]]) / 1000
    result = scores(
        {
            "displacement": pred,
            "truth": np.zeros_like(pred),
            "valid": np.array([True, True, False]),
            "edge": np.array([True, False, False]),
        }
    )
    assert (result["finite"], result["count"]) == (2, 3)
    assert result["all_rmse_um"] == pytest.approx(5 / np.sqrt(2))
    assert result["inside_rmse_um"] == 0
    assert result["edge_rmse_um"] == pytest.approx(5)


def test_calibrated_triangulation():
    eye = np.array([[-2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    pos = np.array([[1.0, 1.0, 10.0], [-1.0, 2.0, 9.0]])
    cam = np.tile(np.arange(3), 2)
    ids = np.repeat([0, 1], 3)
    p = pos[ids] - eye[cam]
    uv = 500 * p[:, :2] / p[:, 2:]
    result, depth, error = triangulate(
        uv,
        ids,
        cam,
        {
            "camera_centers": eye,
            "R": np.tile(np.eye(3), (3, 1, 1)),
            "K": np.tile(np.diag([500.0, 500.0, 1.0]), (3, 1, 1)),
        },
    )
    np.testing.assert_allclose(result, pos)
    np.testing.assert_allclose(depth, p[:, 2])
    assert error.max() < 1e-9


def test_reject_distorted_input(tmp_path):
    np.savez(tmp_path / "cameras.npz", K=np.tile(np.eye(3), (3, 1, 1)), distortion=np.ones((3, 5)))
    with pytest.raises(ValueError, match="undistorted"):
        cameras(tmp_path)
