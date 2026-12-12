"""One inverse dispersion per batch with a shared gene_scale (experimental), and keeping the per-batch
dispersions in the decomposed model."""
import numpy as np
import pytest

scanpy = pytest.importorskip("scanpy")
scd = pytest.importorskip("scdef")


@pytest.fixture(scope="module")
def pbmc_adata():
    adata = scanpy.datasets.pbmc3k()[:80].copy()
    adata.X = adata.X.toarray()
    rng = np.random.default_rng(0)
    adata.obs["patient_id"] = rng.choice(["P1", "P2", "P3"], size=adata.n_obs)
    return adata


def test_theta_per_batch_with_a_shared_gene_scale(pbmc_adata):
    m = scd.scDEF(
        pbmc_adata,
        batch_key="patient_id",
        batch_gene_scale=False,
        nb_theta=[2.0, 5.0, 9.0],
        layer_sizes=[6, 3],
        seed=0,
    )
    assert m.n_gene_scale_batches == 1
    np.testing.assert_allclose(m.nb_theta_values(), [2.0, 5.0, 9.0])
    # the effective library of each cell uses the theta of its batch
    X = np.asarray(m.X, dtype=float)
    b = np.asarray(m.batch_indices_onehot).argmax(1)
    th = np.array([2.0, 5.0, 9.0])[b]
    np.testing.assert_allclose(
        m._information_lib_sizes(),
        (X * th[:, None] / (X + th[:, None])).sum(1),
        rtol=1e-6,
    )
    m.fit(n_epoch=3)
    assert np.all(np.isfinite(m.elbos))
    np.testing.assert_allclose(m.nb_theta_values(), [2.0, 5.0, 9.0])


def test_theta_per_batch_must_match_the_batches(pbmc_adata):
    with pytest.raises(ValueError):
        scd.scDEF(
            pbmc_adata,
            batch_key="patient_id",
            batch_gene_scale=False,
            nb_theta=[2.0, 5.0],
            layer_sizes=[6, 3],
            seed=0,
        )
    with pytest.raises(ValueError):
        scd.scDEF(
            pbmc_adata,
            batch_key="patient_id",
            nb_theta=[2.0, -1.0, 3.0],
            layer_sizes=[6, 3],
            seed=0,
        )


def test_decompose_keeps_the_reference_theta_of_each_batch(pbmc_adata):
    ref = scd.scDEF(pbmc_adata, batch_key="patient_id", layer_sizes=[6, 3], seed=0)
    ref.fit(n_epoch=5)
    ref_theta = ref.nb_theta_values()
    assert ref_theta is not None and len(ref_theta) == 3
    shared = scd.scDEF.decompose_batch_effects(ref, n_epoch=3)
    np.testing.assert_allclose(
        shared.nb_theta_values(), [np.mean(ref_theta)], rtol=1e-5
    )
    dec = scd.scDEF.decompose_batch_effects(ref, n_epoch=3, batch_dispersion=True)
    assert dec.n_gene_scale_batches == 1
    np.testing.assert_allclose(dec.nb_theta_values(), ref_theta, rtol=1e-5)
    assert np.all(np.isfinite(dec.elbos))


def test_decompose_batch_dispersion_needs_the_batch_key(pbmc_adata):
    ref = scd.scDEF(pbmc_adata, batch_key="patient_id", layer_sizes=[6, 3], seed=0)
    ref.fit(n_epoch=3)
    with pytest.raises(ValueError):
        scd.scDEF.decompose_batch_effects(
            ref, n_epoch=3, batch_cell_scale=False, batch_dispersion=True
        )
