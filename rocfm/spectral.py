"""Spectral embedding of a triangle mesh.

The spectral premetrics of Riemannian flow matching on meshes (biharmonic,
commute-time, diffusion) are Euclidean distances of the weighted
eigenfunction embedding

    psi(x) = ( w(lambda_l) * phi_l(x) )_{l <= k},
    w = 1 / lambda (biharmonic), 1 / sqrt(lambda) (commute time), exp(-temp * lambda) (diffusion),

with Laplace-Beltrami eigenfunctions phi_l stored at vertices and interpolated
barycentrically.  :class:`SpectralEmbedding` provides psi, the premetric as an
OT cost (``sqdist_matrix``), and, for meshes with several connected
components, the per-component structure needed by the stratified coupling and
the component-restricted chord decode.  :func:`spectral_basis` computes the
eigenpairs (requires libigl).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .geometry import locate, sample_simplex

__all__ = ["SpectralEmbedding", "spectral_basis", "METRICS"]

METRICS = ("biharmonic", "commutetime", "diffusion")


def _weights(eigvals: torch.Tensor, metric: str, temp: float) -> torch.Tensor:
    if metric == "biharmonic":
        return 1.0 / eigvals
    if metric == "commutetime":
        return 1.0 / eigvals.sqrt()
    if metric == "diffusion":
        return torch.exp(-temp * eigvals)
    raise ValueError(f"unknown metric {metric!r}; choose one of {METRICS}")


class SpectralEmbedding:
    """Weighted Laplace-Beltrami embedding of a triangle mesh.

    v: (V, 3) vertices; f: (F, 3) faces; eigvals: (k,) positive eigenvalues;
    eigfns: (V, k) eigenfunctions at the vertices (zero modes removed);
    metric: "biharmonic" | "commutetime" | "diffusion"; temp: diffusion time;
    vertex_components: optional (V,) integer component label per vertex, for
    meshes with several connected components (each component carrying its own
    block of eigenfunctions, see :func:`spectral_basis`).

    Raises if an embedded face is degenerate (Gram determinant below
    ``degenerate_tol``): the chord decode divides by it.
    """

    def __init__(self, v: torch.Tensor, f: torch.Tensor, eigvals: torch.Tensor, eigfns: torch.Tensor,
                 metric: str = "commutetime", temp: float = 1.0,
                 vertex_components: Optional[torch.Tensor] = None,
                 degenerate_tol: float = 1e-10, locate_chunk: int = 256):
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
            raise ValueError("v must be (V, 3) and f (F, 3)")
        if eigfns.shape[0] != v.shape[0] or eigfns.shape[1] != eigvals.shape[0]:
            raise ValueError(f"eigfns {tuple(eigfns.shape)} does not match V={v.shape[0]}, k={eigvals.shape[0]}")
        if not bool((eigvals > 0).all()):
            raise ValueError("eigvals must be positive (remove the zero modes)")
        self.v = v
        self.f = f.long()
        self.eigvals = eigvals
        self.eigfns = eigfns
        self.metric = metric
        self.temp = temp
        self.locate_chunk = locate_chunk
        self.w = _weights(eigvals, metric, temp)
        self.emb_v = eigfns * self.w  # (V, k) embedded vertices
        A, B, C = (v[self.f[:, j]] for j in range(3))
        self.areas = 0.5 * torch.linalg.norm(torch.linalg.cross(B - A, C - A), dim=-1)
        if vertex_components is None:
            self.vertex_components = None
            self.face_components = None
        else:
            vc = torch.as_tensor(vertex_components, dtype=torch.long, device=v.device)
            fc = vc[self.f]
            if not bool((fc == fc[:, :1]).all()):
                raise ValueError("a face spans two components")
            self.vertex_components = vc
            self.face_components = fc[:, 0]
        n_bad = int(self.degenerate_faces(degenerate_tol).sum())
        if n_bad:
            raise ValueError(
                f"{n_bad} embedded faces are degenerate (Gram determinant < {degenerate_tol}); the "
                "truncated basis cannot resolve them (refine the basis or remove below-resolution "
                "features)")

    @property
    def k(self) -> int:
        return int(self.eigvals.shape[0])

    @property
    def n_components(self) -> int:
        return 1 if self.face_components is None else int(self.face_components.max()) + 1

    def to(self, device=None, dtype=None) -> "SpectralEmbedding":
        """Move all tensors (faces and labels keep their integer dtype)."""
        for name in ("v", "eigvals", "eigfns", "w", "emb_v", "areas"):
            setattr(self, name, getattr(self, name).to(device=device, dtype=dtype))
        for name in ("f", "vertex_components", "face_components"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.to(device=device))
        return self

    def degenerate_faces(self, tol: float = 1e-10) -> torch.Tensor:
        """(F,) bool: faces whose embedded triangle has Gram determinant < tol."""
        A, B, C = (self.emb_v[self.f[:, j]] for j in range(3))
        e0, e1 = B - A, C - A
        den = (e0 * e0).sum(-1) * (e1 * e1).sum(-1) - (e0 * e1).sum(-1) ** 2
        return den < tol

    def locate(self, x: torch.Tensor):
        """(face index, barycentric coordinates) of points on the mesh."""
        return locate(x, self.v, self.f, chunk=self.locate_chunk)

    def eigfns_at(self, x: torch.Tensor) -> torch.Tensor:
        """Barycentrically interpolated eigenfunctions at points x, (N, k)."""
        fidx, bary = self.locate(x)
        return torch.sum(bary[..., None] * self.eigfns[self.f[fidx]], dim=-2)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """psi(x) for points x (N, 3) on the mesh, (N, k)."""
        return self.eigfns_at(x) * self.w

    def cost_embed(self, x: torch.Tensor) -> torch.Tensor:
        """psi(x) as used by :meth:`sqdist_matrix` (biharmonic and commute time
        divide by the eigenvalue factor instead of multiplying by ``w``); equal
        to :meth:`embed` up to floating-point rounding."""
        e = self.eigfns_at(x)
        if self.metric == "biharmonic":
            return e / self.eigvals
        if self.metric == "commutetime":
            return e / self.eigvals.sqrt()
        return e * torch.exp(-self.temp * self.eigvals)

    def sqdist_matrix(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """(B0, B1) spectral premetric squared: ||psi(x0_i) - psi(x1_j)||^2
        (B0 + B1 point locations, then one cdist)."""
        return torch.cdist(self.cost_embed(x0), self.cost_embed(x1)).pow(2)

    def component_of(self, x: torch.Tensor) -> torch.Tensor:
        """(N,) component label of points on the mesh."""
        if self.face_components is None:
            raise ValueError("this embedding has no component labels")
        fidx, _ = self.locate(x)
        return self.face_components[fidx]

    def sample_uniform(self, n: int, generator=None) -> torch.Tensor:
        """n area-uniform points on the whole mesh."""
        return self._sample_faces(self.areas, n, generator)

    def sample_in_component(self, n: int, c: int, generator=None) -> torch.Tensor:
        """n area-uniform points in component c (the conditional law used by the
        stratified coupling)."""
        if self.face_components is None:
            raise ValueError("this embedding has no component labels")
        p = torch.where(self.face_components == c, self.areas, torch.zeros_like(self.areas))
        if not bool(p.sum() > 0):
            raise ValueError(f"component {c} has no area")
        return self._sample_faces(p, n, generator)

    def _sample_faces(self, face_p: torch.Tensor, n: int, generator) -> torch.Tensor:
        fidx = torch.multinomial(face_p, n, replacement=True, generator=generator)
        bary = sample_simplex(n, dtype=self.v.dtype, device=self.v.device, generator=generator)
        return torch.sum(self.v[self.f[fidx]] * bary[..., None], dim=1)


def spectral_basis(v: torch.Tensor, f: torch.Tensor, k: int,
                   vertex_components: Optional[np.ndarray] = None, min_modes: int = 4):
    """Laplace-Beltrami eigenpairs (cotangent Laplacian), zero modes removed.

    Single component (``vertex_components=None``): the k lowest nonzero modes of
    the generalized problem L phi = lambda M phi with the Voronoi mass matrix,
    shift-invert at sigma = 0.

    Several components: the basis is block-diagonal.  Component c gets
    k_c = min(max(min_modes, round(k * area share_c)), |V_c| - 2) modes; each
    block uses the barycentric mass (strictly positive diagonal) and a shift of
    sigma = -1e-8 (L + 1e-8 M is nonsingular on small components whose Voronoi
    system is singular), and drops its own zero mode.

    Returns (eigvals (K,), eigfns (V, K)) in v's dtype.  Requires libigl.
    """
    import igl  # optional dependency: pip install "rocfm[mesh]"
    import scipy.sparse.linalg as sla

    v_np = v.detach().cpu().numpy()
    f_np = f.detach().cpu().numpy()
    if vertex_components is None:
        if k >= v_np.shape[0]:
            raise ValueError("k must be smaller than the number of vertices")
        M = igl.massmatrix(v_np, f_np, igl.MASSMATRIX_TYPE_VORONOI)
        L = -igl.cotmatrix(v_np, f_np)
        vals, fns = sla.eigsh(L, k + 1, M, sigma=0, which="LM", maxiter=100000)
        vals, fns = vals[..., 1:], fns[..., 1:]
    else:
        vcomp = np.asarray(vertex_components)
        n_comp = int(vcomp.max()) + 1
        fcomp = vcomp[f_np[:, 0]]
        areas = igl.doublearea(v_np, f_np).reshape(-1) / 2
        share = np.bincount(fcomp, weights=areas, minlength=n_comp)
        share = share / share.sum()
        V = len(v_np)
        all_vals, blocks = [], []
        for c in range(n_comp):
            vs = np.flatnonzero(vcomp == c)
            remap = -np.ones(V, dtype=np.int64)
            remap[vs] = np.arange(len(vs))
            fc = remap[f_np[fcomp == c]]
            k_c = int(min(max(min_modes, round(k * share[c])), len(vs) - 2))
            Mc = igl.massmatrix(v_np[vs], fc, igl.MASSMATRIX_TYPE_BARYCENTRIC)
            Lc = -igl.cotmatrix(v_np[vs], fc)
            vals_c, fns_c = sla.eigsh(Lc, k_c + 1, Mc, sigma=-1e-8, which="LM", maxiter=100000)
            order = np.argsort(vals_c)[1:]  # drop this component's zero mode
            col = np.zeros((V, k_c))
            col[vs] = fns_c[:, order]
            all_vals.append(vals_c[order])
            blocks.append(col)
        vals = np.concatenate(all_vals)
        fns = np.concatenate(blocks, axis=1)
    return torch.tensor(vals).to(v), torch.tensor(fns).to(v)
