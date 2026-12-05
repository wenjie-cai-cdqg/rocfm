"""Riemannian minibatch optimal-transport couplings for conditional flow matching.

Given a batch of base samples x0 and data samples x1 of equal size B, the
coupling reorders x1 so that the pairs (x0[i], x1[perm[i]]) (approximately)
minimize the batch transport cost sum_i d^2(x0[i], x1[perm[i]]) in the
manifold's own metric.  A permutation preserves both empirical batch
marginals exactly, so the averaged pair law keeps the marginals p0 and p1.

``couple`` handles connected manifolds; ``couple_stratified`` handles supports
with several connected components, where a valid coupling must not pair points
of different components.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
from scipy.optimize import linear_sum_assignment

from .costs import CostLike, cost_matrix

__all__ = ["couple", "couple_stratified", "sinkhorn_plan"]


def sinkhorn_plan(C: torch.Tensor, reg: float = 0.05, n_iters: int = 200) -> torch.Tensor:
    """Entropic OT plan between two uniform marginals, iterated in the log domain.
    ``reg`` is relative to the mean cost.  C: (B, B) -> plan (B, B), rows and
    columns summing to 1/B."""
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError(f"sinkhorn_plan expects a square cost matrix, got {tuple(C.shape)}")
    B = C.shape[0]
    eps = reg * C.mean()
    logK = -C / eps
    loga = torch.full((B,), -math.log(B), device=C.device, dtype=C.dtype)
    f = torch.zeros(B, device=C.device, dtype=C.dtype)
    g = torch.zeros(B, device=C.device, dtype=C.dtype)
    for _ in range(n_iters):
        f = loga - torch.logsumexp(logK + g[None, :], dim=1)
        g = loga - torch.logsumexp(logK + f[:, None], dim=0)
    return torch.exp(f[:, None] + logK + g[None, :])


def _assignment(C: torch.Tensor) -> torch.Tensor:
    """Exact assignment (Hungarian, scipy, on CPU): perm with sum_i C[i, perm[i]] minimal."""
    _, col = linear_sum_assignment(C.detach().cpu().numpy())
    return torch.as_tensor(col, device=C.device, dtype=torch.long)


def couple(x0: torch.Tensor, x1: torch.Tensor, cost: CostLike, method: str = "ot",
           reg: float = 0.05, n_iters: int = 200, generator: Optional[torch.Generator] = None):
    """Couple a base batch x0 with a data batch x1 of the same size.

    cost: a name from :data:`rocfm.costs.COSTS`, a callable returning the
      (B, B) squared-distance matrix, or a :class:`rocfm.SpectralEmbedding`.
    method:
      - "ot"          exact assignment (Hungarian, O(B^3)): a permutation;
      - "sinkhorn"    entropic plan (``reg`` relative to the mean cost,
                      ``n_iters`` log-domain iterations), then one partner
                      sampled per row: row marginal exact, column marginal
                      exact in expectation only;
      - "independent" no reordering (the RFM default).
    Returns (x0, x1[perm], perm).
    """
    if x0.shape[0] != x1.shape[0]:
        raise ValueError(f"batch sizes differ: {x0.shape[0]} vs {x1.shape[0]}")
    if method == "independent":
        return x0, x1, torch.arange(x1.shape[0], device=x1.device)
    if method not in ("ot", "sinkhorn"):
        raise ValueError(f"unknown method {method!r}; choose 'ot', 'sinkhorn' or 'independent'")
    with torch.no_grad():
        C = cost_matrix(x0, x1, cost)
        if method == "ot":
            perm = _assignment(C)
        else:
            P = sinkhorn_plan(C, reg=reg, n_iters=n_iters)
            P = P / P.sum(-1, keepdim=True)
            perm = torch.multinomial(P, 1, generator=generator).squeeze(-1)
    return x0, x1[perm], perm


def couple_stratified(x1: torch.Tensor, cost: CostLike,
                      sample_base: Callable[[int, int], torch.Tensor],
                      component_of: Callable[[torch.Tensor], torch.Tensor]):
    """Component-stratified OT coupling for supports with several connected
    components (a continuous flow cannot move mass between components).

    The base batch is drawn conditionally on the data batch's component counts
    -- ``sample_base(n_c, c)`` returns n_c base points in component c, drawn
    from the base law conditioned on c -- and the assignment is solved within
    each component, so no pair joins two components (checked; raises
    otherwise).  Both marginals are kept if the base law carries the data's
    component masses.

    Components are processed in increasing label order.  ``component_of`` maps
    points to labels; for a :class:`rocfm.SpectralEmbedding` with components
    pass ``emb.component_of`` and ``emb.sample_in_component``.
    Returns (x0, x1), x0 aligned to x1.
    """
    with torch.no_grad():
        c1 = component_of(x1)
        x0 = torch.empty_like(x1)
        for c in c1.unique():
            idx = (c1 == c).nonzero(as_tuple=True)[0]
            x0_c = sample_base(idx.numel(), int(c))
            if x0_c.shape != (idx.numel(),) + tuple(x1.shape[1:]):
                raise ValueError(f"sample_base returned {tuple(x0_c.shape)} for component {int(c)}")
            col = _assignment(cost_matrix(x0_c, x1[idx], cost))
            x0[idx[col]] = x0_c  # x0_c[i] goes to the row of its assigned data point
        mismatch = component_of(x0) != c1
        if bool(mismatch.any()):
            raise RuntimeError(f"stratified coupling produced {int(mismatch.sum())} cross-component pairs")
    return x0, x1

