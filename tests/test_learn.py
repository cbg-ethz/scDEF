"""``scDEF.learn`` runs the workflow of the paper (fit, filter, fit, filter) with the paper's filter arguments, passes
the model's batch key to both filters, lets the caller replace filter arguments, and returns the model;
``final_loss`` is the mean loss over the last iterations of the latest fit; without a PCA, ``learn`` falls back to the
default initialization as ``fit`` does."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scdef as scd
import scdef.tools.factor as tf


def _model(batch_key=None):
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(60, 30)).astype(float)
    obs = pd.DataFrame(
        {"batch": np.repeat(["a", "b"], 30)}, index=[f"c{i}" for i in range(60)]
    )
    adata = AnnData(counts, obs=obs)
    adata.layers["counts"] = counts.copy()
    return scd.scDEF(
        adata, counts_layer="counts", batch_key=batch_key, n_factors=6, n_layers=3
    )


def _record(monkeypatch, model):
    calls = []
    monkeypatch.setattr(model, "fit", lambda **kw: calls.append(("fit", kw)))
    monkeypatch.setattr(
        tf,
        "filter_factors",
        lambda m, batch_key=None, **kw: calls.append(("filter", batch_key, kw)),
    )
    return calls


@pytest.mark.parametrize("batch_key", [None, "batch"])
def test_learn_runs_the_paper_steps(monkeypatch, batch_key):
    model = _model(batch_key)
    calls = _record(monkeypatch, model)
    assert model.learn() is model
    assert [c[0] for c in calls] == ["fit", "filter", "fit", "filter"]
    # fit()'s own default: the hierarchical initialization when there is a PCA, the default one otherwise
    assert calls[0][1] == {"hierarchical_init": None}
    # the refit warm-starts; None resolves to the same initial concentration without the warning
    assert calls[2][1] == {"hierarchical_init": None}
    assert calls[1][1] == batch_key and calls[3][1] == batch_key
    assert calls[1][2] == dict(
        brd_min=1.0, ard_min=0.0, n_eff_parents_max=10.1, filter_up=True
    )
    assert calls[3][2] == dict(
        brd_min=1.0,
        ard_min=0.0,
        n_eff_parents_max=1.5,
        filter_up=True,
        min_cells_upper=1,
        brd_exceptional="tree_median",
        programme_cells_max=0.001,
    )


def test_learn_overrides(monkeypatch):
    model = _model()
    calls = _record(monkeypatch, model)
    model.learn(second_filter=dict(n_eff_parents_max=2.0), n_epoch=10)
    assert calls[0][1] == {"n_epoch": 10, "hierarchical_init": None}
    assert (
        calls[3][2]["n_eff_parents_max"] == 2.0
        and calls[3][2]["brd_exceptional"] == "tree_median"
    )
    assert calls[1][2]["n_eff_parents_max"] == 10.1


def test_final_loss():
    model = _model()
    with pytest.raises(ValueError):
        model.final_loss()
    model.elbos = [np.arange(10.0), np.arange(200.0)]
    assert model.final_loss() == pytest.approx(np.arange(100.0, 200.0).mean())
    assert model.final_loss(n_iter=10) == pytest.approx(np.arange(190.0, 200.0).mean())


def test_refit_warns_only_when_hierarchical_init_is_requested(caplog):
    import logging

    model = _model()
    model.adata.obsm["X_pca"] = np.random.default_rng(1).normal(
        size=(model.adata.n_obs, 5)
    )
    model.fit(n_epoch=2, hierarchical_init=True)
    with caplog.at_level(logging.WARNING, logger=model.logger.name):
        model.fit(n_epoch=2)
    assert "ignored on refit" not in caplog.text
    with caplog.at_level(logging.WARNING, logger=model.logger.name):
        model.fit(n_epoch=2, hierarchical_init=True)
    assert "ignored on refit" in caplog.text


def test_learn_explicit_hierarchical_init_is_passed_and_dropped_on_refit(monkeypatch):
    model = _model()
    calls = _record(monkeypatch, model)
    model.learn(hierarchical_init=True)
    assert calls[0][1] == {"hierarchical_init": True}
    assert calls[2][1] == {"hierarchical_init": None}


def _no_filter(monkeypatch):
    monkeypatch.setattr(tf, "filter_factors", lambda m, batch_key=None, **kw: None)


def test_learn_without_pca_uses_the_default_initialisation(monkeypatch, caplog):
    import logging

    model = _model()
    assert "X_pca" not in model.adata.obsm
    _no_filter(monkeypatch)
    used = []
    monkeypatch.setattr(
        model, "get_hierarchical_init", lambda *a, **k: used.append(1) or None
    )
    with caplog.at_level(logging.INFO, logger=model.logger.name):
        assert model.learn(n_epoch=2) is model
    assert used == []
    # logged by the first fit only: the refit warm-starts from the first fit's posterior
    assert caplog.text.count("Using the default initialization") == 1


def test_learn_with_pca_uses_the_hierarchical_initialisation(monkeypatch):
    model = _model()
    model.adata.obsm["X_pca"] = np.random.default_rng(1).normal(
        size=(model.adata.n_obs, 5)
    )
    _no_filter(monkeypatch)
    used = []
    original = model.get_hierarchical_init

    def _spy(*args, **kwargs):
        used.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "get_hierarchical_init", _spy)
    model.learn(n_epoch=2)
    assert used == [1]  # the first fit only; the refit warm-starts


def _recording_filter(monkeypatch, model):
    calls = []
    original = model.filter_factors

    def record(**kw):
        calls.append(kw)
        return original(**kw)

    monkeypatch.setattr(model, "filter_factors", record)
    return calls


def test_first_fit_prunes_upper_layers_but_a_refit_leaves_them_to_the_filter(
    monkeypatch,
):
    """The first fit ends by pruning the upper layers (the rule of the first filter); a refit does not, so the second
    filter judges the layer-0 factors against every upper factor of the refit and then prunes the upper layers by its
    own rule."""
    model = _model()
    calls = _recording_filter(monkeypatch, model)
    model.fit(n_epoch=2)
    assert calls == [{"upper_only": True}]
    del calls[:]
    model.fit(n_epoch=2)
    assert calls == []
    assert all(
        np.array_equal(f, np.arange(n))
        for f, n in zip(model.factor_lists, model.layer_sizes)
    )
    model.fit(n_epoch=2, filter=True)
    assert calls == [{"upper_only": True}]


def test_refit_drops_the_cached_hierarchies():
    model = _model()
    model.fit(n_epoch=2)
    model.adata.uns["biological_hierarchy"] = {"stale": True}
    model.fit(n_epoch=2)
    assert "biological_hierarchy" not in model.adata.uns


def test_multilevel_paga_refuses_a_layer_with_empty_factors():
    """After a refit without a filter some upper factors may hold no cells; PAGA cannot place them, so
    multilevel_paga says what to do instead of failing inside scanpy."""
    model = _model()
    model.fit(n_epoch=2)
    layer = model.layer_names[1]
    model.adata.obs[layer] = model.adata.obs[layer].cat.add_categories(
        ["unused_factor"]
    )
    with pytest.raises(ValueError, match="hold no cells"):
        scd.tl.multilevel_paga(model, layers=[1, 0])
