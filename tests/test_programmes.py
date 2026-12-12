"""scd.pl.programmes: the parts-based representation with the hierarchy."""
import numpy as np
import pandas as pd
import pytest
import scanpy

import scdef as scd


def _adata(n=120):
    adata = scanpy.datasets.pbmc3k()[:n].copy()
    adata.X = adata.X.toarray()
    return adata[:, np.asarray(adata.X.sum(0)).ravel() > 0].copy()


def test_programmes_plot_renders(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    adata = _adata(n=150)
    adata.obs["group"] = np.where(np.arange(adata.n_obs) % 3 == 0, "x", "y")
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    fig = scd.pl.programmes(
        m, "group", min_share=0.0, show=False, save=str(tmp_path / "p.png")
    )
    assert (tmp_path / "p.png").exists()
    assert len(fig.axes) >= 4


def test_programmes_balance_by():
    """With balance_by, every donor of a population gives the same number of cells (or all of its cells), and the
    mean weights of a population are the means of its donors' means."""
    import pandas as pd

    from scdef.plotting.programmes import _drawn_cells

    adata = _adata(n=150)
    i = np.arange(adata.n_obs)
    adata.obs["group"] = np.where(i % 2 == 0, "x", "y")
    adata.obs["donor"] = np.where(
        i < 100, "d1", np.where(i < 140, "d2", "d3")
    )  # 100, 40 and 10 cells
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    lab = m.adata.obs["group"].astype(str)
    S0, glab, mean0 = _drawn_cells(m, lab, ["x", "y"], 30, 0, "donor")
    donor = m.adata.obs.loc[S0.index, "donor"]
    counts = pd.crosstab(glab, donor)
    assert (
        (counts["d1"] == 10).all()
        and (counts["d2"] == 10).all()
        and (counts["d3"] == 5).all()
    )
    expected = S0.groupby([glab, donor]).mean().groupby(level=0).mean()
    np.testing.assert_allclose(
        mean0.loc[["x", "y"]].to_numpy(), expected.loc[["x", "y"]].to_numpy()
    )
    S1, glab1, mean1 = _drawn_cells(
        m, lab, ["x", "y"], None, 0, None
    )  # no balancing: every cell, plain means
    assert len(S1) == adata.n_obs
    np.testing.assert_allclose(
        mean1.loc["x"].to_numpy(), S1[glab1 == "x"].mean().to_numpy()
    )


def test_programmes_factors():
    """`factors` sets the rows of the plot."""
    import matplotlib

    matplotlib.use("Agg")
    adata = _adata(n=150)
    adata.obs["group"] = np.where(np.arange(adata.n_obs) % 3 == 0, "x", "y")
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    chosen = [str(f) for f in m.factor_names[0][:2]]
    fig = scd.pl.programmes(m, "group", factors=chosen, show=False)
    rows = [
        t.get_text().split()[0]
        for ax in fig.axes
        for t in ax.get_yticklabels()
        if t.get_text()
    ]
    assert sorted(set(rows) & {str(f) for f in m.factor_names[0]}) == sorted(chosen)
    with pytest.raises(ValueError):
        scd.pl.programmes(m, "group", factors=["not_a_factor"], show=False)


def test_programmes_upper_layer():
    """`layer` puts the factors of an upper layer in the rows and draws the graph above them."""
    import matplotlib

    matplotlib.use("Agg")
    adata = _adata(n=150)
    adata.obs["group"] = np.where(np.arange(adata.n_obs) % 3 == 0, "x", "y")
    m = scd.scDEF(adata, layer_sizes=[8, 4, 2, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    upper = {str(f) for f in m.factor_names[1]}
    fig = scd.pl.programmes(m, "group", layer=1, min_share=0.0, show=False)
    names = {str(f) for fl in m.factor_names for f in fl}
    rows = [
        t.get_text().split()[0]
        for ax in fig.axes
        for t in ax.get_yticklabels()
        if t.get_text()
    ]
    rows = [r for r in rows if r in names]
    assert rows and set(rows) <= upper
    with pytest.raises(ValueError):
        scd.pl.programmes(m, "group", layer=m.n_layers - 1, show=False)


def test_programmes_place_parents():
    """place_parents="tree" moves the upper factors to the mean height of the children they are the strongest parent
    of; the edges drawn do not change, and an unknown value is refused."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    adata = _adata(n=150)
    adata.obs["group"] = np.where(np.arange(adata.n_obs) % 3 == 0, "x", "y")
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()

    def graph_lines(fig):
        gx = [a for a in fig.axes if not a.axison and a.lines][
            0
        ]  # the graph: an axis-free panel with edges
        return sorted(tuple(np.round(ln.get_xdata(), 6)) for ln in gx.lines)

    f1 = scd.pl.programmes(m, "group", min_share=0.0, show=False)
    f2 = scd.pl.programmes(m, "group", min_share=0.0, show=False, place_parents="tree")
    assert graph_lines(f1) == graph_lines(f2)  # the same edges, between the same layers
    plt.close(f1)
    plt.close(f2)
    with pytest.raises(ValueError):
        scd.pl.programmes(m, "group", show=False, place_parents="nearest")


def test_programmes_into_a_subplot_spec(tmp_path):
    """With fig and subplot_spec, the plot is drawn into one panel of a larger figure, beside the axes already there."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    adata = _adata(n=150)
    adata.obs["group"] = np.where(np.arange(adata.n_obs) % 3 == 0, "x", "y")
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    fig = plt.figure(figsize=(6, 6))
    G = GridSpec(2, 1, figure=fig)
    other = fig.add_subplot(G[0])
    out = scd.pl.programmes(
        m,
        "group",
        min_share=0.0,
        fig=fig,
        subplot_spec=G[1],
        show=False,
        pie_size=20,
        legend_ncol=1,
    )
    assert out is fig
    assert other in fig.axes and len(fig.axes) >= 5
    top = G[1].get_position(fig).y1
    assert all(
        ax.get_position().y1 <= top + 1e-6
        for ax in fig.axes
        if ax is not other and ax.get_visible() and ax.get_label() != "<colorbar>"
    )
    fig.savefig(tmp_path / "embedded.png")
    plt.close(fig)


def test_programmes_two_groupby_columns(tmp_path):
    """Grouped by two columns: one colour strip each, populations ordered by the first column then the second, pies
    split by another column, and no mean-weight panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    adata = _adata(n=160)
    adata.obs["ctype"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) % 2 == 0, "t1", "t2")
    )
    adata.obs["batch"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) % 4 < 2, "b1", "b2")
    )
    adata.uns["batch_colors"] = ["#1f77b4", "#ff7f0e"]
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    fig = scd.pl.programmes(
        m,
        ["ctype", "batch"],
        groups=[["t2", "t1"], None],
        min_share=0.0,
        sort_groups=False,
        pie_by="batch",
        legend=False,
        show_means=False,
        strip_labels=["cell type", "batch"],
        show=False,
    )
    # graph, cell weights, strips and colour bar: no mean-weight panel
    assert len(fig.axes) == 4 and not any(
        a.get_xlabel() == "mean weight" for a in fig.axes
    )
    strips = [
        a for a in fig.axes if a.images and len(a.images[0].get_array().shape) == 3
    ][0]
    img = strips.images[0].get_array()
    assert img.shape[0] == 2  # one strip per column
    # the batch strip is in the batch colours, the cells of t2 come first
    assert {tuple(np.round(c, 3)) for c in img[1].reshape(-1, 3)} <= {
        tuple(np.round(matplotlib.colors.to_rgb(c), 3))
        for c in adata.uns["batch_colors"]
    }
    texts = [t.get_text() for t in strips.texts]
    assert texts == ["cell type", "batch"]
    fig.savefig(tmp_path / "two_columns.png")
    plt.close(fig)
    with pytest.raises(ValueError):
        scd.pl.programmes(m, ["ctype", "batch"], groups=["t1", "t2"], show=False)


def test_programmes_annotate_strips_and_sort_cells_by():
    """``annotate`` adds a strip per column without grouping the cells, and ``sort_cells_by`` orders the cells that
    share their largest factor by that column, so that its values form contiguous stretches within each factor.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    adata = _adata(n=160)
    adata.obs["cond"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) % 2 == 0, "c1", "c2")
    )
    adata.obs["donor"] = pd.Categorical(
        np.array(["d1", "d2", "d3"])[np.arange(adata.n_obs) % 3]
    )
    adata.uns["donor_colors"] = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    fig = scd.pl.programmes(
        m,
        "cond",
        min_share=0.0,
        sort_groups=False,
        annotate=["donor"],
        sort_cells_by=["donor"],
        legend=False,
        show_means=False,
        max_cells_per_group=None,
        strip_labels=["condition", "donor"],
        show=False,
    )
    strips = [
        a for a in fig.axes if a.images and len(a.images[0].get_array().shape) == 3
    ][0]
    img = strips.images[0].get_array()
    assert img.shape[0] == 2  # the grouping column, then the annotation
    assert [t.get_text() for t in strips.texts] == ["condition", "donor"]
    # still two populations: one boundary between them in the cell weights
    heat = [
        a
        for a in fig.axes
        if a.images
        and len(a.images[0].get_array().shape) == 2
        and a.get_xlabel() == "cells"
    ][0]
    assert len(heat.lines) == 1
    # donor colours, and within the cells of a condition that share their largest factor, the donors are contiguous
    rgb = {
        tuple(np.round(matplotlib.colors.to_rgb(c), 3)): d
        for d, c in zip(["d1", "d2", "d3"], adata.uns["donor_colors"])
    }
    donors = [rgb[tuple(np.round(c, 3))] for c in img[1]]
    X = heat.images[0].get_array()
    top = np.asarray(X).argmax(axis=0)
    half = int((adata.obs["cond"] == "c1").sum())
    for lo, hi in ((0, half), (half, len(donors))):
        for f in set(top[lo:hi]):
            seq = [donors[i] for i in range(lo, hi) if top[i] == f]
            assert seq == sorted(seq)
    plt.close(fig)
    with pytest.raises(ValueError):
        scd.pl.programmes(
            m, "cond", annotate=["donor"], strip_labels=["condition"], show=False
        )
    with pytest.raises(ValueError):
        scd.pl.programmes(m, "cond", annotate=["nope"], show=False)


def test_programmes_cell_order_cluster():
    """``cell_order="cluster"`` orders the cells of each population by the leaves of a Ward clustering of their
    normalised weights on all factors of the layer, and keeps the populations apart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import leaves_list, linkage

    from scdef.plotting.programmes import _shares

    adata = _adata(n=160)
    adata.obs["cond"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) < 80, "c1", "c2")
    )
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    fig = scd.pl.programmes(
        m,
        "cond",
        min_share=0.0,
        sort_groups=False,
        max_cells_per_group=None,
        cell_order="cluster",
        legend=False,
        show_means=False,
        show=False,
    )
    heat = [
        a
        for a in fig.axes
        if a.images
        and len(a.images[0].get_array().shape) == 2
        and a.get_xlabel() == "cells"
    ][0]
    X = np.asarray(heat.images[0].get_array())
    rows = [t.get_text().split(" ")[0] for t in heat.get_yticklabels()]
    S = _shares(m, 0)
    for lo, cells in ((0, adata.obs_names[:80]), (80, adata.obs_names[80:])):
        W = S.loc[cells]
        expected = W.iloc[
            leaves_list(linkage(W.to_numpy(), method="ward", optimal_ordering=True))
        ]
        assert np.allclose(X[:, lo : lo + 80], expected[rows].to_numpy().T)
    plt.close(fig)
    with pytest.raises(ValueError):
        scd.pl.programmes(
            m, "cond", cell_order="cluster", sort_cells_by=["cond"], show=False
        )
    with pytest.raises(ValueError):
        scd.pl.programmes(m, "cond", cell_order="random", show=False)


def test_programmes_gene_colors():
    """``gene_colors`` colours the named genes in the labels of the rows and of the nodes, and only them."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnnotationBbox, TextArea

    adata = _adata(n=150)
    adata.obs["group"] = pd.Categorical(
        np.where(np.arange(adata.n_obs) % 3 == 0, "x", "y")
    )
    m = scd.scDEF(adata, layer_sizes=[8, 3, 1], seed=1)
    m.fit(n_epoch=3)
    m.annotate_adata()
    sig = m.get_signatures_dict(top_genes=2)
    gene = str(sig[str(m.factor_names[0][0])][0])
    fig = scd.pl.programmes(
        m,
        "group",
        min_share=0.0,
        factors=[str(m.factor_names[0][0])],
        top_layer=1,
        n_genes=2,
        node_labels="genes",
        gene_colors={gene: "#e08a2c"},
        legend=False,
        show_means=False,
        show=False,
    )
    fig.canvas.draw()

    def areas(box):
        if isinstance(box, TextArea):
            return [box]
        return [a for c in box.get_children() for a in areas(c)]

    words = [
        (a.get_text(), matplotlib.colors.to_hex(a._text.get_color()))
        for ax in fig.axes
        for ab in ax.artists
        if isinstance(ab, AnnotationBbox)
        for a in areas(ab.offsetbox)
    ]
    assert (gene, "#e08a2c") in words
    assert all(c != "#e08a2c" for w, c in words if w != gene)
    assert str(m.factor_names[0][0]) in [w for w, _ in words]
    plt.close(fig)
