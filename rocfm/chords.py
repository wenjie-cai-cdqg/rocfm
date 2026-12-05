"""Spectral chords: closed-form (simulation-free) conditional paths on meshes.

The embedded mesh Psi = psi(M) is a piecewise-linear surface in R^k.  The
conditional path between mesh points x0 and x1 is the decoded chord

    x_t = dec((1 - t) psi(x0) + t psi(x1)),

where dec(c) finds the embedded face nearest to c, takes the closest point of
that face (``rocfm.geometry.triangle_closest_bary``) and maps its barycentric
coordinates back to the 3-D mesh.  The velocity u_t = d x_t / dt is obtained by
forward-mode differentiation with the face held fixed.  Each path point costs
one nearest-face query (no ODE solve).

The decoded path is continuous except where the chord crosses the medial axis
of Psi, where it jumps ("teleports"); the OT coupling in the same embedding
keeps chords short and these jumps rare.

On meshes with several connected components the nearest-face search is
restricted to the components of the two endpoints: faces of other components
carry unrelated coordinate blocks and must not capture the projection.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.func import jvp, vmap

from .geometry import triangle_closest_bary
from .spectral import SpectralEmbedding

__all__ = ["SpectralChord"]


class SpectralChord:
    """Simulation-free conditional paths for a :class:`SpectralEmbedding`.

    query_chunk: number of queries per nearest-face block (memory is
    query_chunk x F x k).
    """

    def __init__(self, embedding: SpectralEmbedding, query_chunk: int = 64):
        self.emb = embedding
        self.query_chunk = query_chunk

    @torch.no_grad()
    def nearest_face(self, c: torch.Tensor, face_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Index of the embedded face nearest to each query c (N, k) -> (N,).
        face_mask: optional (N, F) bool of admissible faces per query."""
        emb_v, f = self.emb.emb_v, self.emb.f
        A, B, C = emb_v[f[:, 0]], emb_v[f[:, 1]], emb_v[f[:, 2]]
        if face_mask is not None and face_mask.shape != (c.shape[0], f.shape[0]):
            raise ValueError(f"face_mask must be (N, F) = {(c.shape[0], f.shape[0])}")
        out = []
        for i, cc in enumerate(torch.split(c, self.query_chunk)):
            q = cc[:, None, :]
            bary = triangle_closest_bary(q, A[None], B[None], C[None])  # (n, F, 3)
            p = bary[..., 0:1] * A[None] + bary[..., 1:2] * B[None] + bary[..., 2:3] * C[None]
            d2 = ((q - p) ** 2).sum(-1)
            if face_mask is not None:
                m = face_mask[i * self.query_chunk: i * self.query_chunk + cc.shape[0]]
                if not bool(m.any(dim=1).all()):
                    raise ValueError("a query has no admissible face")
                d2 = torch.where(m, d2, torch.full_like(d2, float("inf")))
            out.append(d2.argmin(dim=1))
        return torch.cat(out)

    def _component_mask(self, x0: torch.Tensor, x1: torch.Tensor) -> Optional[torch.Tensor]:
        if self.emb.face_components is None:
            return None
        c0 = self.emb.component_of(x0)
        c1 = self.emb.component_of(x1)
        fc = self.emb.face_components[None, :]
        return (fc == c0[:, None]) | (fc == c1[:, None])

    def decode(self, c: torch.Tensor, face_mask: Optional[torch.Tensor] = None):
        """Decode embedded points c (N, k) to the mesh: (x (N, 3), bary (N, 3), face (N,))."""
        fidx = self.nearest_face(c, face_mask=face_mask)
        tri = self.emb.f[fidx]
        A, B, C = (self.emb.emb_v[tri[:, j]] for j in range(3))
        bary = triangle_closest_bary(c, A, B, C)
        x = (bary[..., None] * self.emb.v[tri]).sum(-2)
        return x, bary, fidx

    def cond_path(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        """Conditional path point and velocity at per-pair times.

        x0, x1: (N, 3) mesh points (coupled pairs); t: (N, 1) in [0, 1].
        Returns x_t (N, 3) on the mesh and u_t (N, 3) tangent to it.
        """
        if t.ndim != 2 or t.shape != (x0.shape[0], 1):
            raise ValueError(f"t must have shape (N, 1) = {(x0.shape[0], 1)}, got {tuple(t.shape)}")
        with torch.no_grad():
            e0 = self.emb.embed(x0)
            e1 = self.emb.embed(x1)
            c_t = (1.0 - t) * e0 + t * e1
            fidx = self.nearest_face(c_t, face_mask=self._component_mask(x0, x1))
        tri = self.emb.f[fidx]
        A, B, C = (self.emb.emb_v[tri[:, j]] for j in range(3))
        V3 = self.emb.v[tri]  # (N, 3, 3)

        def path(e0_i, e1_i, A_i, B_i, C_i, V3_i, t_i):
            def x_of_t(tt):
                c = (1.0 - tt) * e0_i + tt * e1_i
                bary = triangle_closest_bary(c, A_i, B_i, C_i)
                return (bary[..., None] * V3_i).sum(-2).squeeze(0)

            return jvp(x_of_t, (t_i,), (torch.ones_like(t_i),))

        x_t, u_t = vmap(path)(e0, e1, A, B, C, V3, t)
        return x_t.reshape(-1, 3), u_t.reshape(-1, 3)
