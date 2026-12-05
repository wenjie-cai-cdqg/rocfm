"""Regression checks against stored reference outputs (fixtures/reference.pt).

Permutations must match exactly; floating outputs within tight tolerances that
leave room for other BLAS/CPU builds."""

import pytest
import torch

from rocfm import SpectralChord, SpectralEmbedding, cost_matrix, couple, couple_stratified, sinkhorn_plan
from rocfm.costs import spd_devectorize, spd_sqdist


def _cost(name):
    if name.startswith("sphere"):
        return "sphere"
    if name.startswith("torus"):
        return "torus"
    if name.startswith("poincare"):
        return "poincare"
    if name.startswith("spd"):
        return lambda a, b: spd_sqdist(spd_devectorize(a), spd_devectorize(b))
    raise KeyError(name)


def test_simple_manifolds(ref):
    names = [case["name"] for case in ref["simple"]]
    assert names == ["sphere_B64", "sphere_B256", "torus_d2", "torus_d8", "poincare", "spd_n2", "spd_n4"]
    for case in ref["simple"]:
        cost = _cost(case["name"])
        C = cost_matrix(case["x0"], case["x1"], cost)
        assert torch.allclose(C, case["C"], rtol=1e-6, atol=1e-7), case["name"]
        _, _, perm = couple(case["x0"], case["x1"], cost, method="ot")
        assert torch.equal(perm, case["perm_ot"]), case["name"]
        assert torch.allclose(sinkhorn_plan(C, reg=0.05), case["sinkhorn_plan"], rtol=1e-5, atol=1e-9), case["name"]


def _donut(ref):
    d = ref["donut"]
    return d, SpectralEmbedding(d["v"], d["f"], d["eigvals"], d["eigfns"], metric=d["metric"], temp=d["temp"])


def test_donut_cost_and_coupling(ref):
    d, emb = _donut(ref)
    C = cost_matrix(d["x0"], d["x1"], emb)
    assert torch.allclose(C, d["C"], rtol=1e-6, atol=1e-7)
    _, _, perm = couple(d["x0"], d["x1"], emb, method="ot")
    assert torch.equal(perm, d["perm_ot"])
    assert torch.allclose(emb.embed(d["x0"]), d["embed_x0"], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("pairs", ["ot", "ind"])
def test_donut_chords(ref, pairs):
    d, emb = _donut(ref)
    x1 = d["x1"][d["perm_ot"]] if pairs == "ot" else d["x1"]
    xt, ut = SpectralChord(emb).cond_path(d["x0"], x1, d["t"])
    assert torch.allclose(xt, d[f"xt_{pairs}"], atol=1e-6)
    assert torch.allclose(ut, d[f"ut_{pairs}"], atol=1e-5)


def test_two_component_mesh(ref):
    m = ref["two_tori"]
    emb = SpectralEmbedding(m["v"], m["f"], m["eigvals"], m["eigfns"], metric=m["metric"], temp=m["temp"],
                            vertex_components=m["vcomp"])
    draws = iter(m["draws"])

    def replay(n, c):
        rec = next(draws)
        assert (rec["n"], rec["c"]) == (n, c)
        return rec["x"]

    x0, x1 = couple_stratified(m["x1"], emb, replay, emb.component_of)
    assert next(draws, None) is None
    assert torch.equal(x1, m["x1"])
    assert torch.equal(x0, m["x0"])
    xt, ut = SpectralChord(emb).cond_path(x0, x1, m["t"])
    assert torch.allclose(xt, m["xt"], atol=1e-6)
    assert torch.allclose(ut, m["ut"], atol=1e-5)


def test_spectral_basis_matches(ref):
    pytest.importorskip("igl")
    from rocfm import spectral_basis

    d = ref["donut"]
    vals, fns = spectral_basis(d["v"], d["f"], k=40)
    assert torch.allclose(vals, d["eigvals"], rtol=1e-5)
    m = ref["two_tori"]
    vals2, fns2 = spectral_basis(m["v"], m["f"], k=m["numeigs"], vertex_components=m["vcomp"].numpy())
    assert torch.allclose(vals2, m["eigvals"], rtol=1e-5)
    assert fns2.shape == m["eigfns"].shape
