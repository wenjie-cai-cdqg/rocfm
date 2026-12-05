"""Squared geodesic distance matrices for the minibatch coupling.

Every function returns the full ``(B0, B1)`` matrix ``C[i, j] = d(x0[i], x1[j])**2``
in the manifold's own metric.  Point conventions:

* ``"sphere"``   -- unit vectors in R^{m+1} (S^m);
* ``"torus"``    -- angles in R^d, any representative (flat torus (R / 2 pi Z)^d);
* ``"poincare"`` -- points of the Poincare ball of curvature -1;
* ``"spd"``      -- symmetric positive-definite matrices ``(..., n, n)``,
                    affine-invariant metric;
* ``"euclidean"``-- R^D.

Meshes use :class:`rocfm.spectral.SpectralEmbedding` as the cost, whose
squared distance is the spectral premetric of Riemannian flow matching.
"""

from __future__ import annotations

from typing import Callable, Union

import torch

__all__ = [
    "sphere_sqdist",
    "torus_sqdist",
    "poincare_sqdist",
    "spd_sqdist",
    "euclidean_sqdist",
    "spd_devectorize",
    "cost_matrix",
    "COSTS",
]

_ROW_CHUNK = 128


def _rowwise(fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
             x0: torch.Tensor, x1: torch.Tensor, row_chunk: int = _ROW_CHUNK) -> torch.Tensor:
    """Evaluate an aligned-pairs function on all (i, j) pairs, row chunk by row chunk."""
    rows = [fn(xc[:, None, :], x1[None, :, :]) for xc in torch.split(x0, row_chunk)]
    return torch.cat(rows, dim=0)


def _check_points(x0: torch.Tensor, x1: torch.Tensor, ndim: int = 2) -> None:
    if x0.ndim != ndim or x1.ndim != ndim:
        raise ValueError(f"expected {ndim}-D inputs, got shapes {tuple(x0.shape)} and {tuple(x1.shape)}")
    if x0.shape[1:] != x1.shape[1:]:
        raise ValueError(f"point shapes differ: {tuple(x0.shape[1:])} vs {tuple(x1.shape[1:])}")


def sphere_sqdist(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Squared great-circle distance between unit vectors.

    The inner product is clamped to [-1, 1] against floating-point roundoff.
    Not meant to be differentiated (acos has a singular derivative at +-1).
    """
    _check_points(x0, x1)

    def pair(a, b):
        d = torch.acos((a * b).sum(-1).clamp(-1.0, 1.0))
        return d * d

    return _rowwise(pair, x0, x1)


def torus_sqdist(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Squared distance on the flat torus: sum of squared wrapped angle differences."""
    _check_points(x0, x1)

    def pair(a, b):
        z = torch.atan2(torch.sin(b - a), torch.cos(b - a))
        return (z * z).sum(-1)

    return _rowwise(pair, x0, x1)


def _mobius_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mobius addition on the curvature -1 Poincare ball."""
    xy = (x * y).sum(-1, keepdim=True)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    num = (1 + 2 * xy + y2) * x + (1 - x2) * y
    den = 1 + 2 * xy + x2 * y2
    return num / den


def poincare_sqdist(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Squared hyperbolic distance on the Poincare ball (curvature -1),
    d(x, y) = 2 artanh ||(-x) (+) y||.  The norm is clamped at 1 - 1e-7 to guard
    floating-point roundoff for points on the ball (norm < 1)."""
    _check_points(x0, x1)

    def pair(a, b):
        a, b = torch.broadcast_tensors(a, b)
        w = _mobius_add(-a, b)
        d = 2.0 * torch.atanh(w.norm(dim=-1).clamp(max=1.0 - 1e-7))
        return d * d

    return _rowwise(pair, x0, x1)


def spd_sqdist(A: torch.Tensor, B: torch.Tensor, max_pairs: int = 65536) -> torch.Tensor:
    """Squared affine-invariant distance between SPD matrices,
    d^2(A, B) = sum_i log^2 lambda_i(A^{-1/2} B A^{-1/2}).

    A: (B0, n, n), B: (B1, n, n).  Computed in float64 (in float32 the
    congruence loses the small eigenvalues of ill-conditioned pairs); returns
    the input dtype.  ``max_pairs`` bounds the matrix pairs per chunk.
    """
    if A.ndim != 3 or B.ndim != 3 or A.shape[-2:] != B.shape[-2:] or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"expected (B, n, n) SPD batches, got {tuple(A.shape)} and {tuple(B.shape)}")
    out_dtype = A.dtype
    A64, B64 = A.double(), B.double()
    n, b1 = A64.shape[-1], B64.shape[0]
    w, V = torch.linalg.eigh(A64)
    if bool((w <= 0).any()):
        raise ValueError("spd_sqdist: a base matrix is not positive definite")
    A_isqrt = (V * w.rsqrt()[..., None, :]) @ V.mT
    chunk = max(1, max_pairs // b1)
    rows = []
    for i0 in range(0, A64.shape[0], chunk):
        S = A_isqrt[i0:i0 + chunk, None] @ B64[None] @ A_isqrt[i0:i0 + chunk, None]
        S = 0.5 * (S + S.mT)  # symmetrize rounding noise before eigvalsh
        lam = torch.linalg.eigvalsh(S.reshape(-1, n, n))
        rows.append(lam.log().pow(2).sum(-1).reshape(-1, b1))
    return torch.cat(rows, dim=0).to(out_dtype)


def spd_devectorize(x: torch.Tensor) -> torch.Tensor:
    """(..., n(n+1)/2) upper-triangular row-major vectors -> (..., n, n) symmetric
    matrices (the vectorization used by the RFM codebase's SPD manifold)."""
    d = x.shape[-1]
    n = int(round(((8 * d + 1) ** 0.5 - 1) / 2))
    if n * (n + 1) // 2 != d:
        raise ValueError(f"{d} is not a triangular number n(n+1)/2")
    iu = torch.triu_indices(n, n, device=x.device)
    A = x.new_zeros(*x.shape[:-1], n, n)
    A[..., iu[0], iu[1]] = x
    A[..., iu[1], iu[0]] = x
    return A


def euclidean_sqdist(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance."""
    _check_points(x0, x1)

    def pair(a, b):
        diff = a - b
        return (diff * diff).sum(-1)

    return _rowwise(pair, x0, x1)


COSTS = {
    "sphere": sphere_sqdist,
    "torus": torus_sqdist,
    "poincare": poincare_sqdist,
    "spd": spd_sqdist,
    "euclidean": euclidean_sqdist,
}

CostLike = Union[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]


def cost_matrix(x0: torch.Tensor, x1: torch.Tensor, cost: CostLike) -> torch.Tensor:
    """(B0, B1) squared-distance matrix for a named cost, a callable
    ``cost(x0, x1) -> (B0, B1)``, or an object with ``sqdist_matrix(x0, x1)``
    (e.g. :class:`rocfm.spectral.SpectralEmbedding`).  Raises on unknown names
    and on non-finite entries."""
    with torch.no_grad():
        if isinstance(cost, str):
            if cost not in COSTS:
                raise ValueError(f"unknown cost {cost!r}; choose one of {sorted(COSTS)}")
            C = COSTS[cost](x0, x1)
        elif hasattr(cost, "sqdist_matrix"):
            C = cost.sqdist_matrix(x0, x1)
        elif callable(cost):
            C = cost(x0, x1)
        else:
            raise TypeError(f"cost must be a name, a callable or have sqdist_matrix(); got {type(cost)}")
    if C.shape != (x0.shape[0], x1.shape[0]):
        raise ValueError(f"cost returned shape {tuple(C.shape)}, expected {(x0.shape[0], x1.shape[0])}")
    if not bool(torch.isfinite(C).all()):
        raise ValueError("cost matrix has non-finite entries")
    return C
