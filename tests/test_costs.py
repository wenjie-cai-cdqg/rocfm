import math

import pytest
import torch

from rocfm import COSTS, cost_matrix, spd_devectorize
from rocfm.costs import spd_sqdist


def test_sphere_known_values():
    x = torch.tensor([[1.0, 0, 0], [0, 1.0, 0]])
    C = cost_matrix(x, torch.cat([x, -x[:1]]), "sphere")
    assert torch.allclose(C[0], torch.tensor([0.0, (math.pi / 2) ** 2, math.pi ** 2]), atol=1e-6)


def test_torus_wraps():
    a = torch.tensor([[0.1, 0.0]])
    b = torch.tensor([[2 * math.pi - 0.1, 4 * math.pi]])
    assert torch.allclose(cost_matrix(a, b, "torus"), torch.tensor([[0.04]]), atol=1e-6)


def test_poincare_distance_from_origin():
    x = torch.tensor([[0.3, 0.4]])
    C = cost_matrix(torch.zeros(1, 2), x, "poincare")
    assert torch.allclose(C, (2 * torch.atanh(torch.tensor(0.5))) ** 2 * torch.ones(1, 1), atol=1e-6)


def test_spd_scaling_and_affine_invariance():
    I = torch.eye(3, dtype=torch.float64)[None]
    a = 0.7
    assert torch.allclose(spd_sqdist(I, math.exp(a) * I), torch.tensor([[3 * a * a]], dtype=torch.float64))
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4, 3, 3, generator=g, dtype=torch.float64)
    A = X @ X.mT + 0.5 * torch.eye(3, dtype=torch.float64)
    P = torch.randn(3, 3, generator=g, dtype=torch.float64) + 3 * torch.eye(3, dtype=torch.float64)
    D = spd_sqdist(A, A)
    assert torch.allclose(torch.diagonal(D), torch.zeros(4, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(spd_sqdist(P @ A @ P.mT, P @ A @ P.mT), D, atol=1e-8)
    assert torch.allclose(D, D.mT, atol=1e-8)


def test_spd_devectorize_roundtrip():
    x = torch.arange(6.0)[None]
    A = spd_devectorize(x)[0]
    assert torch.equal(A, A.T)
    iu = torch.triu_indices(3, 3)
    assert torch.equal(A[iu[0], iu[1]], x[0])
    with pytest.raises(ValueError):
        spd_devectorize(torch.zeros(1, 5))


def test_euclidean_matches_cdist():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(7, 4, generator=g), torch.randn(5, 4, generator=g)
    assert torch.allclose(cost_matrix(a, b, "euclidean"), torch.cdist(a, b).pow(2), atol=1e-5)


def test_cost_matrix_fails_loudly():
    x = torch.randn(3, 3)
    with pytest.raises(ValueError):
        cost_matrix(x, x, "minkowski")
    with pytest.raises(ValueError):
        cost_matrix(x, x, lambda a, b: torch.full((3, 3), float("nan")))
    with pytest.raises(ValueError):
        cost_matrix(x, x, lambda a, b: torch.zeros(2, 3))
    with pytest.raises(TypeError):
        cost_matrix(x, x, 3.0)
    assert set(COSTS) == {"sphere", "torus", "poincare", "spd", "euclidean"}
