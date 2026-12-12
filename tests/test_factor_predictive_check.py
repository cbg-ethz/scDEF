"""The posterior predictive check of each layer-0 factor and the removal of factors.

A model with two layer-0 factors on disjoint blocks of genes is set by hand, and its counts are drawn from it: both
factors pass. When the cells of one factor each detect a single gene of its block instead (sporadic large counts),
that factor fails and the other still passes.
"""
import numpy as np
import pytest

anndata = pytest.importorskip("anndata")
scd = pytest.importorskip("scdef")

N, G, BLOCK = 80, 40, 10


def _model(scattered=False, seed=0, layer_sizes=(2, 1)):
    rng = np.random.default_rng(seed)
    cells = np.arange(N) < N // 2  # first half uses factor 0, second half factor 1
    z = np.where(np.c_[cells, ~cells], 1.0, 1e-3)
    w = np.full((2, G), 1e-3)
    w[0, :BLOCK] = 2.0
    w[1, BLOCK : 2 * BLOCK] = 2.0
    X = rng.poisson(z @ w).astype(float)
    if scattered:
        X[~cells, BLOCK : 2 * BLOCK] = 0.0
        pick = rng.integers(BLOCK, 2 * BLOCK, size=int((~cells).sum()))
        X[np.where(~cells)[0], pick] = 20.0
    adata = anndata.AnnData(X)
    adata.var_names = [f"g{i}" for i in range(G)]
    adata.obs_names = [f"c{i}" for i in range(N)]
    m = scd.scDEF(adata, layer_sizes=list(layer_sizes), seed=0, likelihood="poisson")
    m.init_var_params(init_budgets=True, init_alpha=True, nmf_init=False)
    small = np.log(1e-3)
    zp = [np.array(p, dtype=float) for p in m.local_params[1]]
    zp[0][:, :2] = np.log(z)
    zp[1][:, :2] = small
    cp = [np.zeros_like(np.asarray(p, dtype=float)) for p in m.local_params[0]]
    cp[1][:] = small
    gp = [np.array(p, dtype=float) for p in m.global_params[0]]
    gp[0][:] = 0.0
    gp[1][:] = small
    wp = [np.log(w), np.full_like(w, small)]
    m.local_params = [cp, zp] + list(m.local_params[2:])
    rest = list(m.global_params[3:])
    if len(layer_sizes) == 3:  # layer-1 factor k is the parent of layer-0 factor k
        w1 = np.where(np.eye(2) > 0, 1.0, 1e-3)
        rest[0] = [np.log(w1), np.full_like(w1, small)]
    m.global_params = [gp, m.global_params[1], wp] + rest
    m.set_posterior_means()
    m.factor_lists = [np.arange(s) for s in layer_sizes]
    m.set_factor_names()
    m.annotate_adata()
    return m


def test_counts_drawn_from_the_model_pass():
    m = _model()
    t = scd.tl.factor_predictive_check(m, n_replicates=5)
    assert list(t.index) == list(m.factor_names[0])
    assert t["assessed"].all() and t["passes"].all()
    assert np.allclose(t["ratio"], 1.0, atol=0.15)
    assert m.adata.uns["factor_predictive_check"] is t


def test_scattered_counts_fail_only_their_factor():
    m = _model(scattered=True)
    t = scd.tl.factor_predictive_check(m, n_replicates=5)
    bad = t.index[
        t["top_genes"]
        .str.split()
        .str[0]
        .isin([f"g{i}" for i in range(BLOCK, 2 * BLOCK)])
    ]
    assert len(bad) == 1
    assert not t.loc[bad[0], "passes"] and t.loc[bad[0], "ratio"] < 0.5
    assert t.drop(bad).loc[:, "passes"].all()


def test_drop_factors_removes_the_factor_and_renames():
    m = _model(scattered=True)
    t = scd.tl.factor_predictive_check(m, n_replicates=2)
    failing = list(t.index[~t["passes"]])
    scd.tl.drop_factors(m, failing)
    assert len(m.factor_names[0]) == 1 and m.factor_names[0][0] == "L0_0"
    assert set(m.adata.obs["L0"].astype(str)) == {"L0_0"}
    assert "factor_predictive_check" not in m.adata.uns  # keyed by the old names
    with pytest.raises(ValueError):
        scd.tl.drop_factors(m, ["L0_7"])
    with pytest.raises(ValueError):
        scd.tl.drop_factors(m, ["L0_0"])


def test_drop_factors_prunes_childless_upper_factors():
    m = _model(layer_sizes=(2, 2, 1))
    assert len(m.factor_names[1]) == 2
    scd.tl.drop_factors(m, ["L0_1"])
    assert list(m.factor_lists[1]) == [
        0
    ]  # the parent of the removed factor has no child left
    assert len(m.factor_names[2]) == 1


def test_drop_factors_keeps_upper_factors_without_pruning():
    m = _model(layer_sizes=(2, 2, 1))
    scd.tl.drop_factors(m, ["L0_1"], prune_upper=False)
    assert list(m.factor_lists[1]) == [0, 1]
