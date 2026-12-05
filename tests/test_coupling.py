import itertools

import pytest
import torch

from rocfm import cost_matrix, couple, couple_stratified, sinkhorn_plan


def _sphere(n, seed):
    x = torch.randn(n, 3, generator=torch.Generator().manual_seed(seed))
    return x / x.norm(dim=-1, keepdim=True)


def test_ot_is_optimal_permutation():
    x0, x1 = _sphere(6, 0), _sphere(6, 1)
    C = cost_matrix(x0, x1, "sphere")
    best = min(sum(C[i, p[i]] for i in range(6)) for p in itertools.permutations(range(6)))
    _, x1p, perm = couple(x0, x1, "sphere", method="ot")
    assert sorted(perm.tolist()) == list(range(6))
    assert torch.equal(x1p, x1[perm])
    assert torch.isclose(C[torch.arange(6), perm].sum(), best)


def test_independent_and_errors():
    x0, x1 = _sphere(5, 0), _sphere(5, 1)
    _, x1i, perm = couple(x0, x1, "sphere", method="independent")
    assert torch.equal(perm, torch.arange(5)) and torch.equal(x1i, x1)
    with pytest.raises(ValueError):
        couple(x0, x1[:4], "sphere")
    with pytest.raises(ValueError):
        couple(x0, x1, "sphere", method="greedy")


def test_sinkhorn_marginals_and_reproducibility():
    x0, x1 = _sphere(32, 0), _sphere(32, 1)
    P = sinkhorn_plan(cost_matrix(x0, x1, "sphere"))
    assert torch.allclose(P.sum(0), torch.full((32,), 1 / 32), atol=1e-6)
    assert torch.allclose(P.sum(1), torch.full((32,), 1 / 32), atol=1e-6)
    a = couple(x0, x1, "sphere", method="sinkhorn", generator=torch.Generator().manual_seed(3))[2]
    b = couple(x0, x1, "sphere", method="sinkhorn", generator=torch.Generator().manual_seed(3))[2]
    assert torch.equal(a, b)


def _labels(x):
    return (x[:, 0] > 0).long()


def test_stratified_no_cross_pairs_and_within_optimal():
    g = torch.Generator().manual_seed(0)
    x1 = torch.randn(40, 2, generator=g)

    def sample_base(n, c):
        z = torch.randn(n, 2, generator=g)
        z[:, 0] = z[:, 0].abs() * (1 if c == 1 else -1)
        return z

    x0, x1o = couple_stratified(x1, "euclidean", sample_base, _labels)
    assert torch.equal(x1o, x1)
    assert torch.equal(_labels(x0), _labels(x1))
    for c in (0, 1):
        idx = (_labels(x1) == c).nonzero(as_tuple=True)[0]
        C = cost_matrix(x0[idx], x1[idx], "euclidean")
        _, _, perm = couple(x0[idx], x1[idx], "euclidean")
        assert torch.isclose(torch.diagonal(C).sum(), C[torch.arange(len(idx)), perm].sum())


def test_stratified_raises_on_wrong_component():
    x1 = torch.randn(10, 2, generator=torch.Generator().manual_seed(1))
    with pytest.raises(RuntimeError):
        couple_stratified(x1, "euclidean", lambda n, c: -torch.ones(n, 2) if c == 1 else torch.ones(n, 2),
                          _labels)
