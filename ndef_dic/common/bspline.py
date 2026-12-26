"""Differentiable tensor-product B-spline sampling of grayscale images.

The image samples are converted to cardinal B-spline coefficients once.  The
coefficient image is kept as a tensor; only the local (degree + 1)^2 support is
gathered for each query, avoiding a full per-pixel polynomial tensor.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

SUPPORTED_DEGREES = (1, 3, 5)
PADDING = 3


def _basis_derivative_at_integer(x: int, derivative: int, degree: int) -> float:
    """Right-hand derivative of the centered cardinal B-spline at integer x."""
    power = degree - derivative
    total = 0.0
    for k in range(degree + 2):
        shifted = x + (degree + 1) / 2 - k
        if shifted > 0:
            total += (-1) ** k * math.comb(degree + 1, k) * shifted**power
    return total / math.factorial(power)


@lru_cache(maxsize=24)
def _polynomial_matrix(degree: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Q[n, j] is the coefficient of t**n for spline j in a unit cell."""
    offset = degree // 2
    rows = [
        [
            (-1) ** n * _basis_derivative_at_integer(j - offset, n, degree) / math.factorial(n)
            for j in range(degree + 1)
        ]
        for n in range(degree + 1)
    ]
    return torch.tensor(rows, device=device, dtype=dtype)


def precompute_bspline_coefficients(images: torch.Tensor, degree: int = 5) -> torch.Tensor:
    """Return edge-padded spline coefficients for ``(camera, 1, H, W)`` images.

    The padded image is deconvolved with the cardinal spline's integer-sample
    kernel along each axis.  This matches the padded FFT construction used by
    MSPINN-DIC while retaining only one coefficient per padded pixel.
    """
    if degree not in SUPPORTED_DEGREES:
        raise ValueError(f"B-spline degree must be one of {SUPPORTED_DEGREES}, got {degree}")
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError("images must have shape (cameras, 1, height, width)")
    if images.dtype not in (torch.float32, torch.float64):
        raise TypeError("images must be float32 or float64 tensors")

    padded = F.pad(images.detach(), (PADDING,) * 4, mode="replicate")
    if degree == 1:
        return padded

    radius = degree // 2
    weights = torch.tensor(
        [_basis_derivative_at_integer(i, 0, degree) for i in range(-radius, radius + 1)],
        device=images.device,
        dtype=images.dtype,
    )
    with torch.no_grad():
        for axis in (-1, -2):
            size = padded.shape[axis]
            kernel = torch.zeros(size, device=images.device, dtype=images.dtype)
            kernel[0] = weights[radius]
            kernel[1 : radius + 1] = weights[radius + 1 :]
            kernel[-radius:] = weights[:radius]
            spectrum = torch.fft.rfft(kernel)
            shape = [1] * padded.ndim
            shape[axis] = spectrum.numel()
            padded = torch.fft.irfft(
                torch.fft.rfft(padded, dim=axis) / spectrum.reshape(shape),
                n=size,
                dim=axis,
            )
    return padded.contiguous()


def sample_bspline_single(
    coefficients: torch.Tensor, uv: torch.Tensor, degree: int
) -> torch.Tensor:
    """Sample one coefficient image at ``uv[..., (x, y)]`` with coordinate gradients."""
    if degree not in SUPPORTED_DEGREES:
        raise ValueError(f"B-spline degree must be one of {SUPPORTED_DEGREES}, got {degree}")
    if coefficients.ndim != 3 or coefficients.shape[0] != 1:
        raise ValueError("coefficients must have shape (1, padded_height, padded_width)")
    if uv.shape[-1] != 2:
        raise ValueError("uv must end with (x, y)")
    height = coefficients.shape[-2] - 2 * PADDING
    width = coefficients.shape[-1] - 2 * PADDING
    # Caller masks invalid projections; clipping also makes their gather safe.
    x = torch.nan_to_num(uv[..., 0], nan=0.0, posinf=0.0, neginf=0.0).clamp(0, width - 1)
    y = torch.nan_to_num(uv[..., 1], nan=0.0, posinf=0.0, neginf=0.0).clamp(0, height - 1)
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    offset = degree // 2
    support = torch.arange(degree + 1, device=uv.device)
    xs = x0.long()[..., None] + PADDING - offset + support
    ys = y0.long()[..., None] + PADDING - offset + support

    q = _polynomial_matrix(degree, uv.device, uv.dtype)
    powers = torch.arange(degree + 1, device=uv.device)
    x_vec = (x - x0)[..., None] ** powers
    y_vec = (y - y0)[..., None] ** powers
    x_weights = x_vec @ q
    y_weights = y_vec @ q
    block = coefficients[0][ys[..., :, None], xs[..., None, :]]
    return torch.einsum("...i,...ij,...j->...", y_weights, block, x_weights)


def sample_bspline_per_camera(
    coefficients: torch.Tensor, uv: torch.Tensor, camera_ids: torch.Tensor, degree: int
) -> torch.Tensor:
    """Sample a camera stack; ``uv`` may contain any number of query axes."""
    out = uv.new_empty(uv.shape[:-1])
    for camera_id in torch.unique(camera_ids):
        mask = camera_ids == camera_id
        out[mask] = sample_bspline_single(coefficients[int(camera_id.item())], uv[mask], degree)
    return out
