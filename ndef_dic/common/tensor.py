import torch

from . import bspline


def t(x, dtype=torch.float32):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


def sample(coeff, uv, cam):
    """Vectorized equivalent of NDeF's quintic B-spline interpolator."""
    xy = torch.stack(
        [uv[..., 0].clamp(0, coeff.shape[2] - 7), uv[..., 1].clamp(0, coeff.shape[1] - 7)], -1
    )
    base = xy.floor()
    k = torch.arange(6, device=uv.device)
    w = (xy - base)[..., None] ** k @ bspline._polynomial_matrix(5, uv.device, uv.dtype)
    ix, iy = (base.long()[..., None] + 1 + k).unbind(-2)
    values = coeff[cam[..., None, None, None], iy[..., None], ix[..., None, :]]
    return torch.einsum("...i,...ij,...j->...", w[..., 1, :], values, w[..., 0, :])
