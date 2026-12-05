"""Adapters for the Riemannian flow matching codebase (``manifm``,
github.com/facebookresearch/riemannian-fm).  Imported lazily; rocfm itself
does not depend on manifm.

Use in an RFM training step (``ManifoldFMLitModule.rfm_loss_fn``), after the
base batch is drawn and before the conditional paths are computed::

    from rocfm.integrations.manifm import couple_manifm, chord_for

    x0 = manifold.random_base(x1.shape[0], dim).to(x1)
    x0, x1 = couple_manifm(manifold, x0, x1, method="ot")
    # meshes: replace the simulated premetric path by spectral chords
    #   x_t, u_t = chord_for(manifold).cond_path(x0, x1, t)   # t: (N, 1)
"""

from __future__ import annotations

import weakref

import torch

from ..chords import SpectralChord
from ..coupling import couple
from ..costs import spd_devectorize, spd_sqdist
from ..spectral import SpectralEmbedding

__all__ = ["cost_for", "embedding_from_manifm", "couple_manifm", "chord_for"]

_EMB_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_CHORD_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def embedding_from_manifm(mesh) -> SpectralEmbedding:
    """SpectralEmbedding of a ``manifm.manifolds.Mesh`` (uses its stored
    eigenpairs, metric and temperature; per-vertex component labels are taken
    from a ``vcomp`` buffer if the mesh has one)."""
    from manifm.manifolds.mesh import Metric

    names = {Metric.BIHARMONIC: "biharmonic", Metric.COMMUTETIME: "commutetime",
             Metric.DIFFUSION: "diffusion"}
    if mesh.metric not in names:
        raise ValueError(f"no embedding form for mesh metric {mesh.metric}")
    cached = _EMB_CACHE.get(mesh)
    if cached is not None and cached.v.device == mesh.v.device and cached.v.dtype == mesh.v.dtype:
        return cached
    emb = SpectralEmbedding(mesh.v, mesh.f, mesh.eigvals, mesh.eigfns, metric=names[mesh.metric],
                            temp=mesh.temp, vertex_components=getattr(mesh, "vcomp", None))
    _EMB_CACHE[mesh] = emb
    return emb


def cost_for(manifold):
    """The rocfm cost matching a manifm manifold (explicit mapping; raises for
    anything else)."""
    from manifm.manifolds import FlatTorus, Mesh, PoincareBall, SPD, Sphere

    if isinstance(manifold, Mesh):
        return embedding_from_manifm(manifold)
    if isinstance(manifold, Sphere):
        return "sphere"
    if isinstance(manifold, FlatTorus):
        return "torus"
    if isinstance(manifold, PoincareBall):
        if float(getattr(manifold, "c", 1.0)) != 1.0:
            raise ValueError("only curvature -1 (c = 1) is supported")
        return "poincare"
    if isinstance(manifold, SPD):
        # manifm stores SPD points as upper-triangular vectors.
        return lambda a, b: spd_sqdist(spd_devectorize(a), spd_devectorize(b))
    raise TypeError(f"no rocfm cost for {type(manifold).__name__}")


def couple_manifm(manifold, x0: torch.Tensor, x1: torch.Tensor, method: str = "ot", **kwargs):
    """``rocfm.couple`` with the cost of a manifm manifold. Returns (x0, x1)."""
    x0, x1, _ = couple(x0, x1, cost_for(manifold), method=method, **kwargs)
    return x0, x1


def chord_for(mesh, query_chunk: int = 64) -> SpectralChord:
    """Cached SpectralChord for a manifm Mesh."""
    emb = embedding_from_manifm(mesh)
    cached = _CHORD_CACHE.get(mesh)
    if cached is None or cached.emb is not emb or cached.query_chunk != query_chunk:
        cached = SpectralChord(emb, query_chunk=query_chunk)
        _CHORD_CACHE[mesh] = cached
    return cached
