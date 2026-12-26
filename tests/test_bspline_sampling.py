"""Numerical checks for the image interpolation used by DIC losses."""

import numpy as np
import pytest
import torch
from scipy.ndimage import map_coordinates

from ndef_dic.common.bspline import (
    precompute_bspline_coefficients,
    sample_bspline_per_camera,
    sample_bspline_single,
)


@pytest.mark.parametrize("degree", [1, 3, 5])
def test_spline_matches_independent_coefficient_evaluation(degree):
    generator = torch.Generator().manual_seed(17)
    images = torch.rand((2, 1, 18, 21), generator=generator, dtype=torch.float64)
    coefficients = precompute_bspline_coefficients(images, degree)
    uv = torch.tensor(
        [
            [[0.0, 0.0], [1.25, 2.5], [19.6, 16.4], [20.0, 17.0]],
            [[5.1, 8.3], [11.7, 4.25], [0.0, 17.0], [20.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    actual = sample_bspline_per_camera(coefficients, uv, torch.tensor([0, 1]), degree)
    expected = np.stack(
        [
            map_coordinates(
                coefficients[cam, 0].numpy(),
                np.stack([uv[cam, :, 1].numpy() + 3, uv[cam, :, 0].numpy() + 3]),
                order=degree,
                prefilter=False,
                mode="nearest",
            )
            for cam in range(2)
        ]
    )
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0, atol=1e-12)

    rows, cols = torch.meshgrid(torch.arange(18), torch.arange(21), indexing="ij")
    grid = torch.stack([cols, rows], dim=-1).to(torch.float64)
    nodal = sample_bspline_single(coefficients[0], grid, degree)
    torch.testing.assert_close(nodal, images[0, 0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("degree", [1, 3, 5])
def test_spline_coordinate_gradient_matches_finite_difference(degree):
    generator = torch.Generator().manual_seed(7)
    image = torch.rand((1, 1, 15, 16), generator=generator, dtype=torch.float64)
    coefficients = precompute_bspline_coefficients(image, degree)
    uv = torch.tensor([[4.35, 6.2], [10.8, 8.65]], dtype=torch.float64, requires_grad=True)
    sample_bspline_single(coefficients[0], uv, degree).sum().backward()
    assert uv.grad is not None
    eps = 1e-5
    finite_difference = torch.empty_like(uv)
    for point in range(len(uv)):
        for axis in range(2):
            plus = uv.detach().clone()
            minus = uv.detach().clone()
            plus[point, axis] += eps
            minus[point, axis] -= eps
            finite_difference[point, axis] = (
                sample_bspline_single(coefficients[0], plus, degree).sum()
                - sample_bspline_single(coefficients[0], minus, degree).sum()
            ) / (2 * eps)
    torch.testing.assert_close(uv.grad, finite_difference, rtol=2e-6, atol=2e-7)


def test_rejects_unsupported_degree():
    with pytest.raises(ValueError, match="degree"):
        precompute_bspline_coefficients(torch.zeros(1, 1, 8, 8), degree=2)
