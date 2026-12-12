"""Factor names and flags after a filter has renamed the factors.

``adata.uns['factor_obs']`` is keyed by original factor index (``L0_<orig>``) while the
model's names are renumbered by every filter; these tests pin the places that mixed them.
"""
import numpy as np
import pandas as pd
import pytest

scanpy = pytest.importorskip("scanpy")
scd = pytest.importorskip("scdef")


def _make_model(layer_sizes=(4, 2, 1)):
    adata = scanpy.datasets.pbmc3k()[:30].copy()
    adata.X = adata.X.toarray()
    model = scd.scDEF(adata, layer_sizes=list(layer_sizes), seed=0)
    model.init_var_params(init_budgets=True, init_alpha=True, nmf_init=False)
    model.set_posterior_means()
    model.factor_lists = [np.arange(s, dtype=int) for s in layer_sizes]
    model.set_factor_names()
    scd.tl.factor_diagnostics(model)
    for col in ("technical", "global"):
        if col not in model.adata.uns["factor_obs"].columns:
            model.adata.uns["factor_obs"][col] = False
    return model


def _renamed(model):
    # keep the original layer-0 factors 2 and 3: their current names L0_0, L0_1 are
    # not row labels of factor_obs (L0_2, L0_3)
    model.factor_lists[0] = np.array([2, 3], dtype=int)
    model.set_factor_names()
    model._sync_factor_obs_with_filter()
    return model


def test_set_global_factors_flags_no_parent_when_nothing_is_global():
    model = _renamed(_make_model())
    scd.tl.set_global_factors(model, factors=[])
    assert not model.adata.uns["factor_obs"]["global"].astype(bool).any()


def test_set_global_factors_propagates_only_through_resolved_children():
    model = _renamed(_make_model())
    hierarchy = scd.tl.get_hierarchy(model, simplified=False)
    parent = next(
        p for p, ch in hierarchy.items() if p.startswith("L1_") and len(ch) > 0
    )
    scd.tl.set_global_factors(model, factors=list(hierarchy[parent]))
    fo = model.adata.uns["factor_obs"]
    row = scd.tl.factor.factor_obs_row_for_name(model, parent)
    assert bool(fo.loc[row, "global"])  # all of its children are global
    others = [
        p
        for p, ch in hierarchy.items()
        if p.startswith("L1_") and p != parent and len(ch) > 0
    ]
    for p in others:
        assert not bool(
            fo.loc[scd.tl.factor.factor_obs_row_for_name(model, p), "global"]
        )


def _flag_all_children_of_an_l1_parent(model):
    hierarchy = scd.tl.get_hierarchy(model, simplified=False)
    parent = next(
        p for p, ch in hierarchy.items() if p.startswith("L1_") and len(ch) > 0
    )
    others = [p for p in model.factor_names[1] if p != parent]
    scd.tl.set_technical_factors(model, factors=list(hierarchy[parent]))
    return parent, others


def test_drop_technical_leaves_the_fixed_layers_of_a_decomposition():
    model = _make_model(layer_sizes=(4, 2, 1))
    model.decomposition_top_layer = 1
    before = [list(map(int, f)) for f in model.factor_lists]
    _flag_all_children_of_an_l1_parent(model)
    scd.tl.drop_technical(model)
    assert [list(map(int, f)) for f in model.factor_lists[1:]] == before[1:]
    assert len(model.factor_lists[0]) < len(before[0])


def test_drop_technical_drops_a_technical_parent_without_a_decomposition():
    model = _make_model(layer_sizes=(4, 2, 1))
    parent, others = _flag_all_children_of_an_l1_parent(model)
    if not others:
        pytest.skip("the toy model has a single layer-1 parent with children")
    scd.tl.drop_technical(model)
    assert len(model.factor_lists[1]) == 1


def test_filter_drops_caches_keyed_by_factor_name():
    model = _make_model()
    for key in ("obs_scores", "factor_enrichments", "global_hierarchy"):
        model.adata.uns[key] = {"stale": 1}
    model.adata.uns["factor_obs"]["BRD"] = model.adata.uns["factor_obs"].get("BRD", 2.0)
    model.filter_factors(
        brd_min=0.0,
        ard_min=0.0,
        clarity_min=0.0,
        n_eff_parents_max=100.0,
        min_cells_upper=0,
        annotate=False,
    )
    for key in ("obs_scores", "factor_enrichments", "global_hierarchy"):
        assert key not in model.adata.uns


def test_iscdef_second_filter_keeps_marker_names(monkeypatch):
    adata = scanpy.datasets.pbmc3k()[:80].copy()
    adata.X = adata.X.toarray()
    scanpy.pp.filter_genes(adata, min_cells=3)
    genes = list(adata.var_names[:5])
    markers = {f"T{i}": [g] for i, g in enumerate(genes)}
    model = scd.iscDEF(
        adata, markers_dict=markers, markers_layer=0, add_other=1, seed=1
    )
    names0 = list(model.factor_names[0])
    assert len(names0) == 6
    plan = iter([[0, 1, 2, 4, 5], [0, 2, 4]])  # original indices kept by two filters

    def fake_filter(self, **kwargs):
        self.factor_lists = [np.array(next(plan), dtype=int)] + [
            np.asarray(f, dtype=int) for f in self.factor_lists[1:]
        ]
        self.set_factor_names()

    monkeypatch.setattr(scd.scDEF, "filter_factors", fake_filter)
    model.filter_factors(annotate=False)
    assert list(model.factor_names[0]) == [names0[i] for i in (0, 1, 2, 4, 5)]
    model.filter_factors(annotate=False)
    assert list(model.factor_names[0]) == [names0[i] for i in (0, 2, 4)]


def test_within_group_dissimilarity_boxplot_and_dotplot_run():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = _make_model(layer_sizes=(3, 2, 1))
    model.annotate_adata()
    model.adata.obs["grp"] = np.where(np.arange(model.adata.n_obs) % 2 == 0, "a", "b")
    # boxplot(labels=) was removed in matplotlib 3.11
    scd.pl.within_group_pairwise_dissimilarity(
        model, layer=0, obs_key="grp", show=False
    )
    plt.close("all")
    # indexing the factor-name list with an array raised TypeError with the defaults
    scd.pl.obs_factor_dotplot(model, "grp", layer_idx=0, show=False)
    plt.close("all")


def _known_hierarchy():
    """A toy model with a known hierarchy, unfiltered: names equal row labels.

    Layer-0 factors 1 and 2 load on layer-1 factor 1 alone, layer-0 factor 3 splits
    between layer-1 factors 1 and 2 (ambiguous, about two effective parents), and
    layer-0 factor 0 loads on layer-1 factor 0.
    """
    model = _make_model(layer_sizes=(4, 3, 1))
    eps = 1e-3
    model.pmeans["L1W"] = np.array(
        [
            [1.0, eps, eps, eps],
            [eps, 1.0, 1.0, 0.45],
            [eps, eps, eps, 0.55],
        ],
        dtype=np.float32,
    )
    model.pmeans["L2W"] = np.ones((1, 3), dtype=np.float32)
    scd.tl.factor_diagnostics(model, recompute=True, mc_samples=5)
    return model


def _renamed_hierarchy(recompute=False):
    """`_known_hierarchy` after a filter that drops layer-0 factor 0 and layer-1 factor 0.

    The current names L0_0, L0_1, L0_2 are original 1, 2, 3 and L1_0, L1_1 are
    original 1, 2, while factor_obs keeps the rows L0_1..L0_3, L1_1, L1_2 (and has
    L0_0 again after a recompute, which keeps layer 0 whole).
    """
    model = _known_hierarchy()
    model.factor_lists[0] = np.array([1, 2, 3], dtype=int)
    model.factor_lists[1] = np.array([1, 2], dtype=int)
    model.set_factor_names()
    model._sync_factor_obs_with_filter()
    if recompute:
        scd.tl.factor_diagnostics(model, recompute=True, mc_samples=5)
    return model


def _lineage(model, top):
    return scd.tl.get_lineage_factors(
        model, top, layer_idx=0, n_eff_parents_max=1e9, prob_min=0
    )


def test_sensible_top_factors_and_lineages_on_an_unfiltered_model():
    model = _known_hierarchy()
    assert scd.tl.find_sensible_top_factors(model, store=False) == [
        "L0_3",
        "L1_0",
        "L1_1",
    ]
    assert _lineage(model, "L1_0") == ["L0_0"]
    assert _lineage(model, "L1_1") == ["L0_1", "L0_2"]
    assert _lineage(model, "L1_2") == ["L0_3"]


@pytest.mark.parametrize("recompute", [False, True])
def test_sensible_top_factors_are_the_right_current_names_after_a_filter(recompute):
    model = _renamed_hierarchy(recompute=recompute)
    # original 1 and 2 merge into original L1 factor 1 (now L1_0); original 3 (now
    # L0_2) is ambiguous and is a top factor itself
    assert scd.tl.find_sensible_top_factors(model, store=False) == ["L0_2", "L1_0"]


def test_factor_diagnostics_flags_the_rows_of_the_top_factors_after_a_filter():
    # after a recompute factor_obs has a row for the dropped original
    # L0 factor 0 again, and the flags must land on the rows of the walked factors
    model = _renamed_hierarchy(recompute=True)
    fo = model.adata.uns["factor_obs"]
    flagged = set(fo.index[fo["is_sensible_top_factor"].astype(bool)])
    assert flagged == {"L0_3", "L1_1"}
    assert pd.isna(fo.loc["L0_0", "top_local_gate_pass"])  # not kept: never walked
    # best_parent holds the parent's stable row label, as the index does
    assert fo.loc["L0_1", "best_parent"] == "L1_1"
    assert fo.loc["L0_3", "best_parent"] == "L1_2"
    assert int(fo.loc["L0_3", "best_parent_original_idx"]) == 2


def test_find_sensible_top_layer_after_a_filter():
    model = _renamed_hierarchy()
    # technical: original L1 factor 2, whose current name is L1_1
    model.adata.uns["factor_obs"].loc["L1_2", "technical"] = True
    res = scd.tl.find_sensible_top_layer(model, store=False)
    assert res["recommended_layer"] == "L1"
    assert res["recommended_factors"] == ["L1_0"]
    parents = res["parent_diagnostics"].set_index("parent_factor")
    assert list(parents.index) == ["L1_0"]
    # its two clear children name it (original L1 factor 1) as their best parent
    assert int(parents.loc["L1_0", "n_clear_children"]) == 2


@pytest.mark.parametrize("recompute", [False, True])
def test_get_lineage_factors_after_a_filter(recompute):
    model = _renamed_hierarchy(recompute=recompute)
    # current L1_0 is original L1 factor 1: children original 1 and 2 (now L0_0, L0_1)
    assert _lineage(model, "L1_0") == ["L0_0", "L0_1"]
    # current L1_1 is original L1 factor 2, whose row label is L1_2
    assert _lineage(model, "L1_1") == ["L0_2"]
