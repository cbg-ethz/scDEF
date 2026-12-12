"""Training uses 256 cells per minibatch, or more for data sets with more than 23,040 cells such that an epoch has at
most ``scDEF.MAX_STEPS_PER_EPOCH`` minibatches (fits of 40,000 cells or more diverged with 256); a fit whose loss
becomes non-finite stops, and ``learn`` stops after a diverged first fit instead of filtering it."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scdef as scd
import scdef.tools.factor as tf


def _model(n_cells=60):
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(n_cells, 30)).astype(float)
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n_cells)])
    adata = AnnData(counts, obs=obs)
    adata.layers["counts"] = counts.copy()
    return scd.scDEF(adata, counts_layer="counts", n_factors=6, n_layers=3)


@pytest.mark.parametrize(
    "n_cells, expected",
    [
        (1_000, 256),
        (23_000, 256),
        (23_040, 256),
        (23_041, 257),
        (40_000, 445),
        (63_689, 708),
    ],
)
def test_auto_batch_size(monkeypatch, n_cells, expected):
    model = _model()
    monkeypatch.setattr(model, "n_cells", n_cells)
    assert model.auto_batch_size() == expected
    assert (
        int(np.ceil(n_cells / model.auto_batch_size())) <= scd.scDEF.MAX_STEPS_PER_EPOCH
    )


def test_training_stops_on_a_non_finite_loss(monkeypatch):
    model = _model()
    orig = model._get_or_build_learn_step_fns

    def nan_steps(*args, **kwargs):
        lo, go, lu, gu = orig(*args, **kwargs)

        def gu_nan(*a):
            v, new, st = gu(*a)
            return v * np.nan, new, st

        return lo, go, lu, gu_nan

    monkeypatch.setattr(model, "_get_or_build_learn_step_fns", nan_steps)
    model.fit(n_epoch=40)
    assert len(model.elbos[-1]) == 1  # stopped after the first epoch
    assert not np.isfinite(model.final_loss())


def test_learn_stops_after_a_diverged_first_fit(monkeypatch):
    model = _model()
    calls = []

    def diverged_fit(**kw):
        calls.append("fit")
        model.elbos = getattr(model, "elbos", []) + [[np.nan]]

    monkeypatch.setattr(model, "fit", diverged_fit)
    monkeypatch.setattr(tf, "filter_factors", lambda *a, **k: calls.append("filter"))
    assert model.learn() is model
    assert calls == ["fit"]
