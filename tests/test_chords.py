import pytest
import torch

from rocfm import SpectralChord, SpectralEmbedding


def _donut(ref):
    d = ref["donut"]
    return d, SpectralEmbedding(d["v"], d["f"], d["eigvals"], d["eigfns"], metric="commutetime", temp=d["temp"])


def test_decode_round_trip(ref):
    d, emb = _donut(ref)
    x = d["x0"][:64]
    x_rec, _, _ = SpectralChord(emb).decode(emb.embed(x))
    assert torch.allclose(x_rec, x, atol=1e-5)


def test_endpoints_and_tangency(ref):
    d, emb = _donut(ref)
    sc = SpectralChord(emb)
    x0, x1 = d["x0"][:64], d["x1"][d["perm_ot"]][:64]
    for t0, target in ((0.0, x0), (1.0, x1)):
        xt, _ = sc.cond_path(x0, x1, torch.full((64, 1), t0))
        assert torch.allclose(xt, target, atol=1e-5)
    xt, ut = sc.cond_path(x0, x1, torch.full((64, 1), 0.5))
    fidx, _ = emb.locate(xt)
    tri = emb.v[emb.f[fidx]]
    n = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = n / n.norm(dim=-1, keepdim=True)
    assert float(((n * ut).sum(-1).abs() / ut.norm(dim=-1).clamp(min=1e-12)).max()) < 1e-3


def test_component_restricted_decode(ref):
    m = ref["two_tori"]
    emb = SpectralEmbedding(m["v"], m["f"], m["eigvals"], m["eigfns"], vertex_components=m["vcomp"])
    xt, _ = SpectralChord(emb).cond_path(m["x0"], m["x1"], m["t"])
    assert torch.equal(emb.component_of(xt), emb.component_of(m["x1"]))


def test_degenerate_embedding_raises(ref):
    d = ref["donut"]
    with pytest.raises(ValueError, match="degenerate"):
        SpectralEmbedding(d["v"], d["f"], d["eigvals"][:1], d["eigfns"][:, :1])


def test_bad_inputs_raise(ref):
    d, emb = _donut(ref)
    with pytest.raises(ValueError):
        SpectralChord(emb).cond_path(d["x0"][:4], d["x1"][:4], torch.rand(4))
    with pytest.raises(ValueError):
        emb.component_of(d["x0"][:4])
    with pytest.raises(ValueError):
        SpectralEmbedding(d["v"], d["f"], -d["eigvals"], d["eigfns"])
