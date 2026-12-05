"""Triangle geometry in any ambient dimension: barycentric coordinates,
closest points on triangles, point location on a triangle mesh, and uniform
sampling of barycentric coordinates.

Closest point on a triangle (``triangle_closest_bary``): the point is first
expressed in barycentric coordinates of its projection onto the triangle's
plane; if a coordinate is negative, the point is projected onto the opposite
edge (clamped to the segment).  The three edge corrections are applied in a
fixed order, later ones overriding earlier ones.  The result is exact for every
query whose projection lies inside the triangle or in an edge region; for some
queries outside the triangle near an obtuse vertex it is a boundary point that
is not the nearest one (about 8% of random 2-D queries outside a single
triangle).
"""

from __future__ import annotations

import torch

__all__ = ["barycentric", "triangle_closest_bary", "locate", "sample_simplex"]


def barycentric(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Barycentric coordinates (u, v, w) of the projection of p onto the plane of
    triangle (a, b, c), via the Gram system.  Inputs broadcast over (..., k)."""
    e0 = b - a
    e1 = c - a
    e2 = p - a
    d00 = (e0 * e0).sum(-1)
    d01 = (e0 * e1).sum(-1)
    d11 = (e1 * e1).sum(-1)
    d20 = (e2 * e0).sum(-1)
    d21 = (e2 * e1).sum(-1)
    denom = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    return torch.stack([u, v, w], dim=-1)


def triangle_closest_bary(c: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Barycentric coordinates of the boundary-corrected closest point of
    triangle ABC to c (rule in the module docstring).  Inputs broadcast over
    (..., k); differentiable almost everywhere."""
    bary = barycentric(c, A, B, C)
    u, v, w = bary.unbind(-1)

    def edge_s(P, Q):
        d = Q - P
        s = ((c - P) * d).sum(-1) / (d * d).sum(-1)
        return s.clamp(0.0, 1.0)

    s_bc = edge_s(B, C)  # (1 - s) B + s C -> (0, 1 - s, s)
    s_ca = edge_s(C, A)  # (1 - s) C + s A -> (s, 0, 1 - s)
    s_ab = edge_s(A, B)  # (1 - s) A + s B -> (1 - s, s, 0)
    zero = torch.zeros_like(u)
    bary = torch.where((u < 0)[..., None], torch.stack([zero, 1 - s_bc, s_bc], -1), bary)
    bary = torch.where((v < 0)[..., None], torch.stack([s_ca, zero, 1 - s_ca], -1), bary)
    bary = torch.where((w < 0)[..., None], torch.stack([1 - s_ab, s_ab, zero], -1), bary)
    return bary


@torch.no_grad()
def locate(x: torch.Tensor, v: torch.Tensor, f: torch.Tensor, chunk: int = 256):
    """Locate points on a triangle mesh.

    x: (N, 3) points (on or near the mesh); v: (V, 3); f: (F, 3).
    Returns (face index (N,), barycentric coordinates (N, 3)).  The face is the
    one whose boundary-corrected closest point is nearest to x; the
    coordinates are those of x's projection onto that face's plane (not
    clamped), so points on the mesh are reproduced exactly.
    """
    if x.ndim != 2 or x.shape[-1] != 3:
        raise ValueError(f"locate expects (N, 3) points, got {tuple(x.shape)}")
    A, B, C = (v[f[:, j]] for j in range(3))
    idx = []
    for xc in torch.split(x, chunk):
        q = xc[:, None, :]
        bc = triangle_closest_bary(q, A[None], B[None], C[None])  # (n, F, 3)
        p = bc[..., 0:1] * A[None] + bc[..., 1:2] * B[None] + bc[..., 2:3] * C[None]
        idx.append(torch.linalg.norm(q - p, dim=-1).argmin(dim=1))
    fidx = torch.cat(idx)
    tri = v[f[fidx]]
    bary = barycentric(x, tri[:, 0], tri[:, 1], tri[:, 2])
    return fidx, bary


def sample_simplex(n: int, dtype=torch.float32, device="cpu", generator=None) -> torch.Tensor:
    """n uniform samples of barycentric coordinates on the 2-simplex, (n, 3)
    (spacings of two sorted uniforms)."""
    u = torch.sort(torch.rand(n, 2, dtype=dtype, device=device, generator=generator), dim=-1)[0]
    zeros = torch.zeros(n, 1, dtype=dtype, device=device)
    ones = torch.ones(n, 1, dtype=dtype, device=device)
    s = torch.cat([zeros, u, ones], dim=-1)
    return s[:, 1:] - s[:, :-1]
