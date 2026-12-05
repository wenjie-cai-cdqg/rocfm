import torch

from rocfm.geometry import barycentric, locate, sample_simplex, triangle_closest_bary

from conftest import torus_mesh


def _tri():
    return torch.tensor([0.0, 0.0]), torch.tensor([2.0, 0.0]), torch.tensor([0.5, 1.5])


def test_barycentric_reproduces_points():
    A, B, C = _tri()
    w = sample_simplex(50, generator=torch.Generator().manual_seed(0))
    p = w[:, :1] * A + w[:, 1:2] * B + w[:, 2:] * C
    assert torch.allclose(barycentric(p, A, B, C), w, atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(50)) and bool((w >= 0).all())


def test_closest_point_exact_inside_and_in_edge_regions():
    A, B, C = _tri()
    q = torch.tensor([[1.0, 0.5],    # inside
                      [1.0, -1.0],   # below edge AB
                      [2.0, 1.5]])   # beyond edge BC
    bc = triangle_closest_bary(q, A, B, C)
    p = bc[:, :1] * A + bc[:, 1:2] * B + bc[:, 2:] * C
    s = torch.linspace(0, 1, 20001)[:, None]
    edges = torch.cat([(1 - s) * A + s * B, (1 - s) * B + s * C, (1 - s) * C + s * A])
    d_edges = torch.cdist(q, edges).min(dim=1).values
    d_true = torch.tensor([0.0, d_edges[1], d_edges[2]])
    assert torch.allclose((p - q).norm(dim=-1), d_true, atol=1e-4)


def test_locate_points_on_mesh():
    v, f = torus_mesh()
    g = torch.Generator().manual_seed(0)
    fidx = torch.randint(0, f.shape[0], (200,), generator=g)
    w = sample_simplex(200, generator=g)
    x = (v[f[fidx]] * w[..., None]).sum(1)
    fi, bary = locate(x, v, f)
    x_rec = (v[f[fi]] * bary[..., None]).sum(1)
    assert torch.allclose(x_rec, x, atol=1e-5)
