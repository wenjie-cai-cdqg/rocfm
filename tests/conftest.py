import math
from pathlib import Path

import pytest
import torch

FIXTURE = Path(__file__).parent / "fixtures" / "reference.pt"


@pytest.fixture(scope="session")
def ref():
    """Stored reference outputs for regression checks (see fixtures/README.md)."""
    if not FIXTURE.exists():
        raise FileNotFoundError(f"missing {FIXTURE}")
    return torch.load(FIXTURE, weights_only=False)


def torus_mesh(R=1.0, r=0.45, nu=16, nv=8):
    """Small triangulated torus of revolution (test geometry)."""
    us = torch.arange(nu) * (2 * math.pi / nu)
    vs = torch.arange(nv) * (2 * math.pi / nv)
    U, V = torch.meshgrid(us, vs, indexing="ij")
    verts = torch.stack([(R + r * torch.cos(V)) * torch.cos(U),
                         (R + r * torch.cos(V)) * torch.sin(U),
                         r * torch.sin(V)], dim=-1).reshape(-1, 3)
    faces = []
    for i in range(nu):
        for j in range(nv):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            faces += [[a, b, c], [a, c, d]]
    return verts.float(), torch.tensor(faces, dtype=torch.long)
