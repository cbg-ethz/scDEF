"""A model with one layer (``layer_sizes=[K]``, no layer above layer 0) runs through ``learn``: the factor
diagnostics give each layer-0 factor one effective parent, so the hierarchy rules of the filters hold and the BRD,
ARD and cell rules decide, and the refit warm-starts the single layer. A deeper model must still keep two layers
when collapsed."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scdef as scd


def _one_layer(k=6):
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(60, 30)).astype(float)
    adata = AnnData(counts, obs=pd.DataFrame(index=[f"c{i}" for i in range(60)]))
    adata.layers["counts"] = counts.copy()
    adata.obsm["X_pca"] = rng.normal(size=(60, 5))
    return scd.scDEF(adata, counts_layer="counts", layer_sizes=[k], seed=0)


def test_one_layer_factor_diagnostics_have_trivial_parents():
    m = _one_layer()
    m.fit(n_epoch=2)
    scd.tl.factor_diagnostics(m)
    fo = m.adata.uns["factor_obs"]
    assert len(fo) == 6
    assert sorted(fo["original_factor_idx"].astype(int)) == list(range(6))
    assert (fo["n_eff_parents"] == 1.0).all() and (fo["avg_n_eff_parents"] == 1.0).all()
    assert fo["is_sensible_top_factor"].all()


def test_one_layer_learn_filters_and_refits():
    m = _one_layer()
    m.learn(n_epoch=2)
    assert m.n_layers == 1
    assert 1 <= len(m.factor_lists[0]) <= 6


def test_collapsed_refit_init_of_a_deeper_model_still_needs_two_layers():
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(60, 30)).astype(float)
    adata = AnnData(counts, obs=pd.DataFrame(index=[f"c{i}" for i in range(60)]))
    adata.layers["counts"] = counts.copy()
    adata.obsm["X_pca"] = rng.normal(size=(60, 5))
    m = scd.scDEF(adata, counts_layer="counts", layer_sizes=[6, 2], seed=0)
    m.fit(n_epoch=2)
    with pytest.raises(ValueError, match="at least two layers"):
        m._build_collapsed_refit_init([0])
