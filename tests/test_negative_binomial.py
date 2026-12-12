"""The negative binomial likelihood (default since 0.9.0) and the second filter of learn()."""
import numpy as np
import pytest

scanpy = pytest.importorskip("scanpy")
scd = pytest.importorskip("scdef")


def _adata(n=120, batches=False):
    adata = scanpy.datasets.pbmc3k()[:n].copy()
    adata.X = adata.X.toarray()
    adata = adata[:, np.asarray(adata.X.sum(0)).ravel() > 0].copy()
    if batches:
        adata.obs["batch"] = np.where(np.arange(adata.n_obs) % 2 == 0, "a", "b")
    return adata


def test_default_likelihood_is_negative_binomial_and_poisson_is_an_option():
    adata = _adata()
    assert (
        scd.scDEF(adata, layer_sizes=[6, 1], seed=1).likelihood == "negative_binomial"
    )
    m = scd.scDEF(adata, layer_sizes=[6, 1], likelihood="poisson", seed=1)
    assert m.likelihood == "poisson"
    assert m.nb_theta_values() is None
    assert np.asarray(m.global_params[0]).shape[0] == 2


def test_invalid_arguments_raise():
    adata = _adata()
    with pytest.raises(ValueError):
        scd.scDEF(adata, layer_sizes=[6, 1], likelihood="zinb", seed=1)
    with pytest.raises(ValueError):
        scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=0.0, seed=1)
    with pytest.raises(ValueError):
        scd.scDEF(adata, layer_sizes=[6, 1], nb_theta="estimate", seed=1)


def test_theta_is_estimated_from_the_data_or_given():
    adata = _adata()
    m = scd.scDEF(adata, layer_sizes=[6, 1], seed=1)
    th = m._nb_theta_value()
    assert np.isfinite(th) and 1e-2 <= th <= 1e4
    np.testing.assert_allclose(m.nb_theta_values(), th, rtol=1e-5)
    m5 = scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=5.0, seed=1)
    np.testing.assert_allclose(m5.nb_theta_values(), 5.0, rtol=1e-5)


def test_alpha_comes_from_the_effective_library():
    adata = _adata()
    po = scd.scDEF(adata, layer_sizes=[6, 1], likelihood="poisson", seed=1)
    nb = scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=5.0, seed=1)
    X = np.asarray(nb.X, dtype=float)
    eff = (X * 5.0 / (X + 5.0)).sum(1)
    assert po.alpha == pytest.approx(float(np.median(po.batch_lib_sizes)) / 6)
    assert nb.alpha == pytest.approx(float(np.median(eff)) / 6, rel=1e-5)
    assert nb.alpha < po.alpha
    big = scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=1e4, seed=1)
    assert big.alpha == pytest.approx(po.alpha, rel=1e-2)


def test_theta_learned_per_batch_in_the_refit_when_asked():
    adata = _adata(batches=True)
    m = scd.scDEF(
        adata,
        batch_key="batch",
        layer_sizes=[6, 1],
        nb_theta=5.0,
        learn_nb_theta=True,
        seed=1,
    )
    th0 = m.nb_theta_values()
    assert th0.shape == (2,)
    m.fit(n_epoch=2)
    np.testing.assert_allclose(m.nb_theta_values(), th0, rtol=1e-5)
    m.fit(n_epoch=3)
    th1 = m.nb_theta_values()
    assert not np.allclose(th1, th0)
    gp = np.asarray(m.global_params[0][2])
    np.testing.assert_allclose(
        gp,
        np.broadcast_to(gp.mean(axis=-1, keepdims=True), gp.shape),
        rtol=1e-4,
        atol=1e-5,
    )
    fixed = scd.scDEF(
        adata,
        batch_key="batch",
        layer_sizes=[6, 1],
        nb_theta=5.0,
        learn_nb_theta=False,
        seed=1,
    )
    fixed.fit(n_epoch=2)
    fixed.fit(n_epoch=2)
    np.testing.assert_allclose(fixed.nb_theta_values(), 5.0, rtol=1e-5)


def test_negative_binomial_elbo_approaches_the_poisson_elbo():
    import jax

    adata = _adata()
    po = scd.scDEF(adata, layer_sizes=[6, 1], likelihood="poisson", seed=1)
    args = (
        jax.random.PRNGKey(0),
        po.X[:32],
        np.arange(32),
        po.local_params,
        None,
        1.0,
        np.zeros(po.n_layers),
        0.0,
        0.0,
        po.alpha,
    )
    e_po = float(po.elbo(*args[:4], po.global_params, *args[5:]))
    gaps = []
    for theta in (1e2, 1e3, 1e4):
        m = scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=theta, seed=1)
        gaps.append(abs(float(m.elbo(*args[:4], m.global_params, *args[5:])) - e_po))
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 5e-3 * abs(e_po)  # theta is clipped at 1e4


def test_likelihood_survives_save_and_load_and_old_models_load_as_poisson(tmp_path):
    adata = _adata()
    m = scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=5.0, seed=1)
    m.fit(n_epoch=1)
    m.save(str(tmp_path / "nb"))
    m2 = scd.scDEF.load(str(tmp_path / "nb"), adata=adata)
    assert m2.likelihood == "negative_binomial"
    np.testing.assert_allclose(m2.nb_theta_values(), m.nb_theta_values(), rtol=1e-5)
    old = scd.scDEF(adata, layer_sizes=[6, 1], likelihood="poisson", seed=1)
    old.fit(n_epoch=1)
    for attr in (
        "likelihood",
        "nb_theta",
        "learn_nb_theta",
        "_nb_theta_cache",
        "_nb_learn_theta",
    ):
        old.__dict__.pop(attr, None)
    old.save(str(tmp_path / "old"))
    o2 = scd.scDEF.load(str(tmp_path / "old"), adata=adata)
    assert o2.likelihood == "poisson"
    assert np.isfinite(
        float(
            o2.elbo(
                __import__("jax").random.PRNGKey(0),
                o2.X[:16],
                np.arange(16),
                o2.local_params,
                o2.global_params,
                1.0,
                np.zeros(o2.n_layers),
                0.0,
                0.0,
                o2.alpha,
            )
        )
    )


def test_brd_exception_relative_to_the_tree():
    m = scd.scDEF(_adata(), layer_sizes=[6, 1], seed=1)
    brd = np.array([1.0, 2.0, 3.0, 5.0, 8.0])
    tree = np.array([True, True, True, False, False])
    assert m._brd_exception_threshold(4, brd, tree) == 4.0
    assert m._brd_exception_threshold("tree_median", brd, tree) == 2.0
    assert m._brd_exception_threshold("tree_median", brd, np.zeros(5, bool)) == np.inf
    with pytest.raises(ValueError):
        m._brd_exception_threshold("median", brd, tree)


def test_learn_second_filter_uses_the_programme_rule_and_the_tree_median():
    assert scd.scDEF.LEARN_SECOND_FILTER["brd_exceptional"] == "tree_median"
    assert scd.scDEF.LEARN_SECOND_FILTER["programme_cells_max"] == 0.001


def test_filter_with_the_new_rules_runs_on_a_fitted_model():
    adata = _adata(n=150)
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    scd.tl.filter(m, **scd.scDEF.LEARN_FIRST_FILTER)
    m.fit(n_epoch=2)
    scd.tl.filter(m, **scd.scDEF.LEARN_SECOND_FILTER)
    assert len(m.factor_lists[0]) >= 1


def test_models_built_from_a_reference_keep_its_likelihood():
    adata = _adata(n=150)
    ref = scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=5.0, seed=1)
    ref.fit(n_epoch=2)
    new = scd.from_reference(ref, adata.copy())
    assert new.likelihood == "negative_binomial"
    po = scd.scDEF(adata, layer_sizes=[6, 1], likelihood="poisson", seed=1)
    po.fit(n_epoch=1)
    assert scd.from_reference(po, adata.copy()).likelihood == "poisson"


def test_theta_is_fixed_by_default():
    adata = _adata(batches=True)
    m = scd.scDEF(adata, batch_key="batch", layer_sizes=[6, 1], seed=1)
    assert m.learn_nb_theta is False
    th0 = m.nb_theta_values()
    m.fit(n_epoch=2)
    m.fit(n_epoch=2)
    np.testing.assert_allclose(m.nb_theta_values(), th0, rtol=1e-5)


def test_without_abundant_genes_theta_is_the_poisson_limit():
    adata = _adata()
    adata.X = np.minimum(adata.X, 1.0)  # no gene reaches the minimum mean count
    m = scd.scDEF(adata, layer_sizes=[6, 1], seed=1)
    np.testing.assert_allclose(m.nb_theta_values(), 1e4)
    po = scd.scDEF(adata, layer_sizes=[6, 1], likelihood="poisson", seed=1)
    assert m.alpha == pytest.approx(po.alpha, rel=1e-3)


def test_theta_is_estimated_per_batch():
    adata = _adata(n=240, batches=True)
    m = scd.scDEF(adata, batch_key="batch", layer_sizes=[6, 1], seed=1)
    th = m.nb_theta_values()
    assert th.shape == (2,)
    assert np.all((th > 1e-2) & (th <= 1e4))


def test_per_gene_dispersion_is_estimated_per_gene_and_shrunk_to_the_shared_value():
    adata = _adata(n=240)
    with pytest.raises(ValueError):
        scd.scDEF(adata, layer_sizes=[6, 1], nb_dispersion="cell", seed=1)
    shared = scd.scDEF(adata, layer_sizes=[6, 1], seed=1)
    assert shared.nb_dispersion == "batch"
    m = scd.scDEF(adata, layer_sizes=[6, 1], nb_dispersion="gene", seed=1)
    th = m.nb_theta_values()
    assert th.shape == (1, adata.n_vars)
    assert np.all(
        (th >= 1e-2 * (1 - 1e-5)) & (th <= 1e4 * (1 + 1e-5))
    )  # float32 at the bounds
    assert np.ptp(np.log(th)) > 1.0  # the genes differ
    np.testing.assert_allclose(
        m._nb_theta_rows(), shared.nb_theta_values(), rtol=1e-6
    )  # same shared estimate
    rare = np.asarray(m.X).mean(0) < 0.01  # genes with almost no counts keep it
    np.testing.assert_allclose(
        np.log(th[0, rare]), np.log(shared.nb_theta_values()[0]), atol=0.1
    )


def test_per_gene_dispersion_at_a_constant_equals_the_shared_one_and_is_learned_per_gene():
    import jax

    adata = _adata()
    g = scd.scDEF(
        adata,
        layer_sizes=[6, 1],
        nb_theta=5.0,
        nb_dispersion="gene",
        learn_nb_theta=True,
        seed=1,
    )
    b = scd.scDEF(adata, layer_sizes=[6, 1], nb_theta=5.0, seed=1)
    np.testing.assert_allclose(g.nb_theta_values(), 5.0, rtol=1e-5)
    args = (jax.random.PRNGKey(0), b.X[:32], np.arange(32), b.local_params)
    rest = (1.0, np.zeros(b.n_layers), 0.0, 0.0, b.alpha)
    np.testing.assert_allclose(
        float(g.elbo(*args, g.global_params, *rest)),
        float(b.elbo(*args, b.global_params, *rest)),
        rtol=1e-5,
    )
    g.fit(n_epoch=2)
    np.testing.assert_allclose(
        g.nb_theta_values(), 5.0, rtol=1e-5
    )  # fixed in the first fit
    g.fit(n_epoch=3)
    th = g.nb_theta_values()
    assert (
        th.shape == (1, adata.n_vars) and np.ptp(np.log(th)) > 1e-3
    )  # learned gene by gene in the refit


def test_per_gene_dispersion_survives_save_and_load(tmp_path):
    adata = _adata()
    m = scd.scDEF(adata, layer_sizes=[6, 1], nb_dispersion="gene", seed=1)
    m.fit(n_epoch=1)
    m.save(str(tmp_path / "g"))
    m2 = scd.scDEF.load(str(tmp_path / "g"), adata=adata)
    assert m2.nb_dispersion == "gene"
    np.testing.assert_allclose(m2.nb_theta_values(), m.nb_theta_values(), rtol=1e-5)
