"""`cell_alpha_by_batch`: the prior strength of a cell relative to the median library size of its batch.

By default `cell_alpha_factor` is the library size of a cell over the median of all cells, so a batch sequenced to
half the depth gets a looser cell-weight prior than the other. With the option each batch is normalised by its own
median; with a single batch the two are identical.
"""
import numpy as np
import pytest
from anndata import AnnData

import scdef as scd
from scdef.models.extend import _reference_model_kwargs


def _adata(two_batches=True, seed=0):
    rng = np.random.default_rng(seed)
    n, g = 120, 60
    rate = rng.gamma(2.0, 1.0, size=(n, g))
    if two_batches:
        rate[n // 2 :] *= 0.5  # second batch at half the depth
    a = AnnData(rng.poisson(rate).astype(np.float32))
    a.layers["counts"] = a.X.copy()
    a.obs["batch"] = np.where(np.arange(n) < n // 2, "A", "B")
    return a


def _factor(m):
    return np.asarray(m.cell_alpha_factor).ravel()


def test_each_batch_is_normalised_by_its_own_median():
    a = _adata()
    off = scd.scDEF(
        a, counts_layer="counts", batch_key="batch", n_factors=6, n_layers=2
    )
    on = scd.scDEF(
        a,
        counts_layer="counts",
        batch_key="batch",
        n_factors=6,
        n_layers=2,
        cell_alpha_by_batch=True,
    )
    b = a.obs["batch"].to_numpy()
    # default: the shallow batch sits below the global median
    assert np.median(_factor(off)[b == "B"]) < 0.8
    # option: each batch has median 1
    for k in ("A", "B"):
        assert np.median(_factor(on)[b == k]) == pytest.approx(1.0)
    assert on.cell_alpha_by_batch is True


def test_single_batch_is_unchanged():
    a = _adata(two_batches=False)
    off = scd.scDEF(a, counts_layer="counts", n_factors=6, n_layers=2)
    on = scd.scDEF(
        a, counts_layer="counts", n_factors=6, n_layers=2, cell_alpha_by_batch=True
    )
    np.testing.assert_allclose(_factor(on), _factor(off))


def test_derived_models_inherit_the_option():
    a = _adata()
    m = scd.scDEF(
        a,
        counts_layer="counts",
        batch_key="batch",
        n_factors=6,
        n_layers=2,
        cell_alpha_by_batch=True,
    )
    kw = _reference_model_kwargs(m, [len(f) for f in m.factor_lists])
    assert kw["cell_alpha_by_batch"] is True
