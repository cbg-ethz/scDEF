"""``fit(refit_upper="insert_top")`` (experimental, off by default) keeps every factor of the warm start and inserts,
above the layer below the root, a layer of the groups of its factors whose gene scores correlate; other values of
``refit_upper`` are refused."""
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import scdef as scd


def _inits(psi_rows):
    """Warm start with sizes [3, 3, 1]: layer 0 is the identity on three genes blocks, so the gene scores of the
    layer below the root are its rows of ``W``."""
    rng = np.random.default_rng(0)
    w0 = np.kron(np.eye(3), np.ones((1, 4))).astype(np.float32)
    w1 = np.asarray(psi_rows, dtype=np.float32)
    w2 = np.array([[0.5, 0.3, 0.2]], dtype=np.float32)
    z = [rng.gamma(1.0, size=(20, k)).astype(np.float32) for k in (3, 3, 1)]
    return [3, 3, 1], z, [w0, w1, w2]


def test_correlated_factors_get_a_common_parent_and_keep_their_own():
    sizes, z, w = _inits([[1.0, 0.9, 0.0], [0.9, 1.0, 0.1], [0.0, 0.0, 1.0]])
    new_sizes, new_z, new_w, groups = scd.scDEF._insert_top_refit_init(
        None, sizes, z, w, 0.2
    )
    assert new_sizes == [3, 3, 2, 1]
    assert groups == [[0, 1]]
    # the layers below keep their warm start
    assert np.array_equal(new_z[1], z[1]) and np.array_equal(new_w[1], w[1])
    # the inserted layer: cell weights summed over each group, W the fraction of each member in its group
    assert np.allclose(new_z[2][:, 0], z[1][:, 0] + z[1][:, 1])
    assert np.allclose(new_z[2][:, 1], z[1][:, 2])
    tot = z[1].sum(0)
    assert np.allclose(
        new_w[2][0], [tot[0] / tot[:2].sum(), tot[1] / tot[:2].sum(), 0.0]
    )
    assert np.allclose(new_w[2][1], [0.0, 0.0, 1.0])
    # the root's weights to a group are the sums of its weights to the members
    assert np.allclose(new_w[3], [[0.8, 0.2]])


@pytest.mark.parametrize(
    "psi",
    [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],  # no pair correlates
        [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.8, 0.0, 0.1]],  # all three form one group
    ],
)
def test_nothing_is_inserted_without_two_groups(psi):
    sizes, z, w = _inits(psi)
    new_sizes, new_z, new_w, groups = scd.scDEF._insert_top_refit_init(
        None, sizes, z, w, 0.2
    )
    assert new_sizes == sizes and groups == []
    assert len(new_z) == 3 and len(new_w) == 3


def _model():
    rng = np.random.default_rng(0)
    counts = rng.poisson(2.0, size=(60, 30)).astype(float)
    adata = AnnData(counts, obs=pd.DataFrame(index=[f"c{i}" for i in range(60)]))
    adata.layers["counts"] = counts.copy()
    return scd.scDEF(adata, counts_layer="counts", n_factors=6, n_layers=3)


@pytest.mark.parametrize("value", ["l0", "pca", "merge_top"])
def test_removed_variants_are_refused(value):
    model = _model()
    model.fit(n_epoch=2)
    with pytest.raises(ValueError, match="insert_top"):
        model.fit(n_epoch=2, refit_upper=value)


def test_insert_top_refit_runs():
    model = _model()
    model.fit(n_epoch=2)
    before = list(model.layer_sizes)
    model.fit(n_epoch=2, refit_upper="insert_top")
    assert len(model.layer_sizes) in (len(before), len(before) + 1)
    assert np.isfinite(model.final_loss(n_iter=1))
