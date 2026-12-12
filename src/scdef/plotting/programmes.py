"""The parts-based representation of cells with the hierarchy: which programmes each population uses, and where
those programmes sit in the tree."""

import itertools
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import matplotlib
import matplotlib.figure
import matplotlib.patches
import matplotlib.transforms
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.gridspec import GridSpec, SubplotSpec
from matplotlib.path import Path

from ._colors import FACTOR_CMAP

if TYPE_CHECKING:
    from scdef.models._scdef import scDEF

_INK, _INK_2, _EDGE = "#222222", "#555555", "#8c8c8c"
_SEP = "\x1f"  # joins the values of several groupby columns into one population label


def _shares(model, layer: int) -> pd.DataFrame:
    """Normalised weights (each cell sums to 1 over the kept factors) of ``layer``."""
    key = f"X_{model.layer_names[layer]}_probs"
    if key not in model.adata.obsm:
        model.annotate_adata()
    X = np.asarray(model.adata.obsm[key], dtype=float)
    return pd.DataFrame(
        X,
        index=model.adata.obs_names,
        columns=[str(f) for f in model.factor_names[layer]],
    )


def _parent_weights(model, layer: int) -> pd.DataFrame:
    """Parents x children of ``layer``: the posterior mean weights between kept factors, each child's column
    normalised to sum to 1."""
    up = np.asarray(model.factor_lists[layer], int)
    lo = np.asarray(model.factor_lists[layer - 1], int)
    W = np.asarray(model.pmeans[f"{model.layer_names[layer]}W"])[np.ix_(up, lo)]
    W = W / np.maximum(W.sum(0, keepdims=True), 1e-12)
    return pd.DataFrame(
        W,
        index=[str(f) for f in model.factor_names[layer]],
        columns=[str(f) for f in model.factor_names[layer - 1]],
    )


def _drawn_cells(
    model,
    lab: pd.Series,
    groups: Sequence[str],
    max_cells_per_group: Optional[int],
    seed: int,
    balance_by: Optional[str],
    layer: int = 0,
):
    """The cells shown for each population, their normalised weights at ``layer`` and labels, and the mean weights
    of each population (each value of ``balance_by`` counting equally when it is given).
    """
    obs = model.adata.obs
    rng = np.random.default_rng(seed)
    picked = []
    bal = None if balance_by is None else obs[balance_by].astype(str).to_numpy()
    for g in groups:
        idx = np.where(lab.to_numpy() == g)[0]
        if bal is None:
            if max_cells_per_group is not None and len(idx) > max_cells_per_group:
                idx = np.sort(rng.choice(idx, max_cells_per_group, replace=False))
            picked.extend(idx.tolist())
            continue
        values = sorted(set(bal[idx]))
        per = (
            None
            if max_cells_per_group is None
            else max(1, max_cells_per_group // len(values))
        )
        for v in values:
            iv = idx[bal[idx] == v]
            if per is not None and len(iv) > per:
                iv = np.sort(rng.choice(iv, per, replace=False))
            picked.extend(iv.tolist())
    names = obs.index[np.asarray(picked)]
    S0 = _shares(model, layer).loc[names]
    glab = lab.loc[names]
    if bal is None:
        mean0 = S0.groupby(glab).mean().reindex(groups)
    else:  # each value of balance_by counts equally
        blab = pd.Series(bal, index=obs.index).loc[names]
        mean0 = S0.groupby([glab, blab]).mean().groupby(level=0).mean().reindex(groups)
    return S0, glab, mean0


def _tree_order(model, layer: int = 0) -> List[str]:
    """Factor names of ``layer`` in depth-first order of the strongest-parent tree."""
    from scdef.tools.hierarchy import get_hierarchy

    h = get_hierarchy(model, simplified=False)
    order: List[str] = []

    def walk(f):
        order.append(str(f))
        for ch in sorted(
            h.get(f, []),
            key=lambda x: int(str(x).rsplit("_", 1)[-1])
            if str(x).rsplit("_", 1)[-1].isdigit()
            else 0,
        ):
            walk(ch)

    for top in model.factor_names[model.n_layers - 1]:
        walk(str(top))
    names = [str(f) for f in model.factor_names[layer]]
    seen = [f for f in order if f in set(names)]
    return seen + [f for f in names if f not in set(seen)]


def _group_colors(model, groupby: str, groups: Sequence[str]) -> Dict[str, str]:
    obs = model.adata.obs
    key = f"{groupby}_colors"
    if key in model.adata.uns and hasattr(obs[groupby], "cat"):
        cats = [str(c) for c in obs[groupby].cat.categories]
        cols = list(model.adata.uns[key])
        if len(cols) == len(cats):
            return {g: cols[cats.index(g)] for g in groups}
    cmap = plt.get_cmap("tab20" if len(groups) > 10 else "tab10")
    return {g: matplotlib.colors.to_hex(cmap(i % cmap.N)) for i, g in enumerate(groups)}


# matplotlib scales a custom marker so that its largest absolute vertex is 0.5: a wedge whose arc reaches none of 0, 90,
# 180 and 270 degrees would come out larger than the circle (by up to 1.41 times) and cross its outline. Four move-to
# points on the unit circle, which draw nothing, give every wedge the same scale.
_PIE_ANCHORS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])


def _segment_hits_box(p, q, box):
    """Whether the segment from p to q (display coordinates) meets the box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for pp, qq in (
        (-dx, p[0] - x0),
        (dx, x1 - p[0]),
        (-dy, p[1] - y0),
        (dy, y1 - p[1]),
    ):
        if pp == 0:
            if qq < 0:
                return False
            continue
        t = qq / pp
        if pp < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def _place_clear(fig, gx, pending, nodes, segments, draw, where):
    """Draw each pending node label (layer, factor, words, above) at the place around its node that crosses the fewest
    edges, nodes and labels already placed, preferring the alternating place of ``node_label_placement="alternate"``
    and then the places closest to it."""
    renderer = fig.canvas.get_renderer()
    to_px = fig.dpi / 72.0
    seg_px = [
        (gx.transData.transform(a), gx.transData.transform(b), lw * to_px / 2)
        for a, b, lw in segments
    ]
    node_px = [
        (gx.transData.transform(xy), np.sqrt(size) / 2 * to_px)
        for xy, size in nodes.items()
    ]
    frame = gx.get_window_extent(renderer)
    placed = []
    for k, f, words, above in pending:
        r = np.sqrt(nodes[where(k, f)]) / 2 + 0.8  # node radius in points, and a gap
        below = [
            ((0.5, 1.0), (0, -r)),
            ((0.0, 1.0), (0.4 * r, -r)),
            ((1.0, 1.0), (-0.4 * r, -r)),
        ]
        upper = [
            ((0.5, 0.0), (0, r)),
            ((0.0, 0.0), (0.4 * r, r)),
            ((1.0, 0.0), (-0.4 * r, r)),
        ]
        side = [((0.0, 0.5), (r + 0.5, 0)), ((1.0, 0.5), (-r - 0.5, 0))]
        far = [
            ((a[0], a[1]), (o[0] * 1.8, o[1] * 1.8)) for a, o in below + upper
        ]  # further from the node
        cands = (upper + below if above else below + upper) + side + far
        best = None
        for rank, (anchor, offset) in enumerate(cands):
            art = draw(k, f, words, anchor, offset)
            bb = art.get_window_extent(renderer)
            box = (
                bb.x0 - 0.5 * to_px,
                bb.y0 - 0.5 * to_px,
                bb.x1 + 0.5 * to_px,
                bb.y1 + 0.5 * to_px,
            )
            hits = 0
            for p, q, pad in seg_px:
                if _segment_hits_box(
                    p, q, (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
                ):
                    hits += 1
            nodes_hit = sum(
                1
                for c, rad in node_px
                if box[0] - rad < c[0] < box[2] + rad
                and box[1] - rad < c[1] < box[3] + rad
            )
            labels_hit = sum(
                1
                for o in placed
                if box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3]
            )
            # to the left of the graph is margin; to its right are the row labels
            outside = float(box[0] < frame.x0 - 0.25 * fig.dpi or box[2] > frame.x1 + 2)
            score = (
                10 * hits + 10 * nodes_hit + 30 * labels_hit + 20 * outside + 0.5 * rank
            )
            art.remove()
            if best is None or score < best[0]:
                best = (score, anchor, offset)
        art = draw(k, f, words, best[1], best[2])
        bb = art.get_window_extent(renderer)
        placed.append((bb.x0, bb.y0, bb.x1, bb.y1))


def _pie_codes(n_arc):
    return (
        [Path.MOVETO]
        + [Path.LINETO] * n_arc
        + [Path.CLOSEPOLY]
        + [Path.MOVETO] * len(_PIE_ANCHORS)
    )


def _pie(ax, x, y, fracs, colors, size, zorder=3):
    fr = np.asarray(fracs, float)
    fr = np.ones_like(fr) if fr.sum() <= 0 else fr
    fr = fr / fr.sum()
    start = 0.0
    for f, c in zip(fr, colors):
        if f < 1e-3:
            continue
        t = np.linspace(2 * np.pi * start, 2 * np.pi * (start + f), max(3, int(60 * f)))
        verts = np.vstack(
            [[0, 0], np.column_stack([np.cos(t), np.sin(t)]), [0, 0], _PIE_ANCHORS]
        )
        ax.scatter(
            [x],
            [y],
            marker=Path(verts, _pie_codes(len(t))),
            s=size,
            color=c,
            linewidths=0,
            zorder=zorder,
        )
        start += f
    ax.scatter(
        [x],
        [y],
        s=size,
        facecolors="none",
        edgecolors=_INK_2,
        linewidths=0.4,
        zorder=zorder + 1,
    )


def _words(
    ax,
    xy,
    names,
    gene_lists,
    gene_colors,
    fontsize,
    color,
    transform,
    box_alignment,
    offset,
    halo=False,
):
    """A label of factor names and genes as a row of words, the factor names upright and the genes in italics, each
    gene in its colour in ``gene_colors`` (others in ``color``), aligned at ``xy`` like a text with ``box_alignment``
    (fractions of its width and height) and moved by ``offset`` points: one space between genes, two after the factor
    names, as in the plain labels. With ``halo``, the words have a white outline, to stay legible over edges.
    """
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

    effects = (
        [patheffects.withStroke(linewidth=1.6, foreground="white")] if halo else None
    )

    def area(w, c, style="italic"):
        return TextArea(
            w,
            textprops=dict(
                fontsize=fontsize, style=style, color=c, path_effects=effects
            ),
        )

    space = 0.28 * fontsize  # the width of a space in points, about
    parts = [area(str(n), color, style="normal") for n in names]
    for genes in gene_lists:
        if len(genes):
            parts.append(
                HPacker(
                    children=[
                        area(str(g), gene_colors.get(str(g), color)) for g in genes
                    ],
                    align="baseline",
                    pad=0,
                    sep=space,
                )
            )
    box = HPacker(children=parts, align="baseline", pad=0, sep=2 * space)
    return ax.add_artist(
        AnnotationBbox(
            box,
            xy,
            xycoords=transform,
            xybox=offset,
            boxcoords="offset points",
            box_alignment=box_alignment,
            frameon=False,
            pad=0,
            annotation_clip=False,
        )
    )


def programmes(
    model: "scDEF",
    groupby: Union[str, Sequence[str]],
    groups: Optional[Sequence[str]] = None,
    top_layer: Optional[int] = None,
    min_share: float = 0.08,
    min_frac: float = 0.02,
    edge_threshold: float = 0.1,
    max_cells_per_group: Optional[int] = 200,
    n_genes: int = 3,
    vmax: Optional[float] = None,
    figsize: Optional[Sequence[float]] = None,
    fontsize: float = 7.0,
    seed: int = 0,
    sort_groups: bool = True,
    balance_by: Optional[str] = None,
    factors: Optional[Sequence[str]] = None,
    layer: int = 0,
    place_parents: str = "edges",
    show: bool = True,
    save: Optional[str] = None,
    fig: Optional[matplotlib.figure.Figure] = None,
    subplot_spec: Optional[SubplotSpec] = None,
    pie_size: float = 52.0,
    legend_ncol: Optional[int] = None,
    width_ratios: Sequence[float] = (0.55, 0.62, 1, 0.24),
    node_labels: str = "both",
    colorbar_label: Optional[str] = None,
    pie_by: Optional[str] = None,
    legend: bool = True,
    show_means: bool = True,
    strip_labels: Optional[Sequence[str]] = None,
    annotate: Optional[Sequence[str]] = None,
    sort_cells_by: Optional[Sequence[str]] = None,
    cell_order: str = "factor",
    gene_colors: Optional[Dict[str, str]] = None,
    node_fontsize: Optional[float] = None,
    node_genes: Optional[int] = None,
    repeat_node_labels: bool = True,
    node_label_halo: bool = False,
    node_label_placement: str = "alternate",
) -> Optional[matplotlib.figure.Figure]:
    """The parts-based representation of the cells, with the hierarchy of the programmes they use.

    Three aligned panels, one row per factor of ``layer`` (layer 0 by default):

    - left: the hierarchy above the shown factors, up to ``top_layer``. Each node is a pie of how much each
      population uses it (its mean normalised weight per population, normalised over the populations), and each
      edge joins a factor to a parent that holds at least ``edge_threshold`` of its parent weights (the strongest
      parent always). A programme shared by two populations sits under their common ancestor, or has edges to both
      branches;
    - middle: the normalised weights of the cells at ``layer`` (each cell's weights sum to 1), cells grouped by
      population and ordered within a population by their largest factor (in the order of the rows), then by its
      weight: the parts each cell is made of;
    - right (``show_means``): the mean normalised weight of each factor in each population.

    The rows are the factors that a population uses with a mean of at least ``min_share``, or that are the
    largest part of at least ``min_frac`` of the cells shown (or the ``factors`` given), in the depth-first order of
    the tree.

    Args:
        model: a fitted scDEF model.
        groupby: column of ``model.adata.obs`` with the populations (cell types, conditions, batches), or several
            columns (for example ``["cell_type", "batch"]``): the populations are then their combinations, ordered by
            the first column and then by the next, and each column has its own colour strip above the cell weights,
            in its own colours (``adata.uns[f"{column}_colors"]`` when it matches the categories).
        groups: populations to show (default: all, in the order of the categories); with several ``groupby``
            columns, one list of values per column (or None for all of its values).
        top_layer: highest layer of the graph (default: three layers above ``layer``, at most the layer below the
            top layer).
        min_share: smallest mean weight with which a population must use a factor for it to be shown.
        min_frac: smallest share of the shown cells whose largest factor it is for a factor to be shown.
        edge_threshold: smallest child-normalised weight of a second parent for its edge to be drawn.
        max_cells_per_group: at most this many cells of each population are shown, drawn at random (None for all).
        n_genes: number of top genes in the row and node labels.
        vmax: upper limit of the colour scale of the weights (default: the 99th percentile of the shown weights).
        figsize: figure size (default from the number of rows).
        fontsize: base font size.
        seed: seed of the subsampling of cells.
        sort_groups: if True (default), the populations are ordered by the place in the tree of the programmes they
            use (the row of their most used programme, then the mean row of their use), so that populations that
            share branches are next to each other; if False, they keep the order of ``groups``.
        balance_by: column of ``model.adata.obs`` (for example the donor or the patient) whose values count equally
            in each population: the same number of cells is drawn from each value (``max_cells_per_group`` divided
            by the number of values in the population, or all the cells of a value that has fewer), and the mean
            weights of a population are the means over its values of their mean weights. Use it to compare
            conditions when the donors contribute different numbers of cells to each condition.
        factors: factors of ``layer`` to show, in place of those selected by ``min_share`` and ``min_frac`` (for
            example programmes that are a small part of every cell but change between conditions).
        layer: the layer whose factors are the rows (default 0). An upper layer shows how populations use the groups
            of programmes, which are shared more widely than the layer-0 programmes, for example across patients
            whose layer-0 programmes are their own.
        place_parents: how the graph places a factor of an upper layer: ``"edges"`` (default) at the mean height of
            all its children joined by an edge, weighted by the edges; ``"tree"`` at the mean height of the children
            whose strongest parent it is and that are the largest factor of at least one cell (else of all the
            children whose strongest parent it is, else of all its children), so that factors whose parent weights
            are spread over several lineages, or that are the largest factor of no cell (programmes, often drawn below
            the populations), do not pull their parents away from the populations they hold. The edges drawn are the
            same.
        show: whether to show the figure.
        save: path to save the figure to.
        fig: draw into this figure, in ``subplot_spec`` (for example one panel of a multi-panel figure), instead of
            a new figure; the colour bar is then drawn below the cell weights, and ``show`` and ``save`` apply to
            ``fig``.
        subplot_spec: the part of ``fig`` to draw into (a ``SubplotSpec``), with ``fig``.
        pie_size: marker size of the pies of the upper layers (the layer-0 pies are 0.7 of it).
        legend_ncol: number of columns of the legend of the populations (default: up to 5).
        width_ratios: widths of the graph, the gap, the cell weights and the mean weights.
        node_labels: labels of the nodes of the upper layers: ``"both"`` (default) the factor above the node and up to
            two top genes below it, ``"genes"`` only the genes, ``"names"`` only the factor, ``"none"`` no labels (for
            a crowded graph).
        colorbar_label: label of the colour bar of the cell weights (default: the layer's weight of the cell,
            normalised); drawn to the left of the bar when ``fig`` is given.
        pie_by: column of ``model.adata.obs`` by which the pies of the graph are split, in its own colours: the mean
            normalised weight of the shown cells of each of its values on the factor, normalised over the values
            (default: the populations with one ``groupby`` column, the first column with several). For example the
            batch, to show which factors one batch uses more than the other.
        legend: whether to draw the legend of the populations (with several ``groupby`` columns, one per column).
        show_means: whether to draw the panel of the mean weights on the right.
        strip_labels: labels written to the left of the colour strips, one per ``groupby`` column and then one per
            ``annotate`` column (default: none with one strip, the column names with several).
        annotate: columns of ``model.adata.obs`` drawn as further colour strips below those of ``groupby``, each cell
            in the colour of its value, without grouping the cells by them (for example the patient and the sampling
            site of cells grouped by condition).
        sort_cells_by: columns of ``model.adata.obs`` by which the cells of a population that share their largest
            factor are ordered (in the order of the categories), before their weight on it; for example the patient,
            so that the patients that use each factor show as contiguous stretches of the ``annotate`` strips.
            Only with ``cell_order="factor"``.
        cell_order: how the cells of a population are ordered: ``"factor"`` (default) by their largest shown factor,
            in the order of the rows, then by its weight; ``"cluster"`` by the leaves of a hierarchical clustering of
            their normalised weights on all factors of ``layer`` (Ward linkage with optimal leaf ordering), so that
            cells with similar weights are next to each other whichever factor is their largest.
        gene_colors: colours of genes, by name, wherever they appear in the labels of the rows and of the nodes (for
            example the interferon-stimulated genes in the colour in which another panel marks them); the other genes
            keep the colour of their label. The row labels are then drawn word by word, the factor names upright.
        node_fontsize: font size of the gene labels of the nodes of the graph (default: ``fontsize`` - 1.8).
        node_genes: number of top genes in the label of a node of the graph (default: two if they are short, else one).
        repeat_node_labels: if False, a node whose gene label is the same as that of its strongest parent in the graph
            is not labelled, so that a programme that keeps its top genes over several layers is labelled once, at its
            highest node.
        node_label_halo: whether the gene labels of the nodes have a white outline, so that they stay legible where
            they cross an edge.
        node_label_placement: ``"alternate"`` (default) puts the gene labels of every other layer above its nodes and
            the others below; ``"clear"`` puts each label at the place around its node (below, above, beside, or
            below or above to one side) where it crosses the fewest edges, nodes and labels placed before it, the
            labels of the higher layers first.

    Returns:
        The matplotlib figure if ``show`` is False, otherwise None (the figure is shown).
    """
    obs = model.adata.obs
    cols = [groupby] if isinstance(groupby, str) else [str(c) for c in groupby]
    if not cols:
        raise ValueError("groupby must name at least one column of model.adata.obs.")
    extra = [] if annotate is None else [str(c) for c in annotate]
    by = [] if sort_cells_by is None else [str(c) for c in sort_cells_by]
    if cell_order not in ("factor", "cluster"):
        raise ValueError(
            f"cell_order must be 'factor' or 'cluster', not {cell_order!r}."
        )
    if cell_order == "cluster" and by:
        raise ValueError("sort_cells_by applies only with cell_order='factor'.")
    missing = [c for c in extra + by if c not in obs.columns]
    if missing:
        raise ValueError(f"Not columns of model.adata.obs: {missing}.")

    def _values(c):
        return (
            [str(v) for v in obs[c].cat.categories]
            if hasattr(obs[c], "cat")
            else sorted(obs[c].astype(str).unique())
        )

    if len(cols) == 1:
        lab = obs[cols[0]].astype(str)
        if groups is None:
            groups = _values(cols[0])
        groups = [str(g) for g in groups]
    else:
        given = [None] * len(cols) if groups is None else list(groups)
        if len(given) != len(cols) or any(
            g is not None and isinstance(g, str) for g in given
        ):
            raise ValueError(
                "With several groupby columns, groups is one list of values per column (or None)."
            )
        vals = [
            _values(c) if g is None else [str(v) for v in g]
            for c, g in zip(cols, given)
        ]
        lab = obs[cols[0]].astype(str)
        for c in cols[1:]:
            lab = lab + _SEP + obs[c].astype(str)
        groups = [_SEP.join(t) for t in itertools.product(*vals)]
    groups = [g for g in groups if (lab == g).any()]
    if not groups:
        raise ValueError("None of the groups has cells.")
    layer = int(layer)
    if not 0 <= layer < model.n_layers - 1:
        raise ValueError(f"layer must be between 0 and {model.n_layers - 2}.")
    if top_layer is None:
        top_layer = int(min(layer + 3, max(layer + 1, model.n_layers - 2)))
    top_layer = int(min(max(top_layer, layer + 1), model.n_layers - 1))
    S0, glab, mean0 = _drawn_cells(
        model, lab, groups, max_cells_per_group, seed, balance_by, layer
    )
    cells = pd.DataFrame(
        {"label": glab, "g": glab.map({g: i for i, g in enumerate(groups)})}
    )
    argmax = S0.idxmax(axis=1).value_counts()
    nmin = max(10, int(min_frac * len(cells)))
    if factors is not None:
        cand = {str(f) for f in factors}
        unknown = sorted(cand - set(mean0.columns))
        if unknown:
            raise ValueError(f"Not factors of layer {layer} of the model: {unknown}.")
    else:
        cand = set(mean0.columns[(mean0 >= min_share).any(axis=0)]) | set(
            argmax.index[argmax >= nmin]
        )
    rows = [f for f in _tree_order(model, layer) if f in cand]
    if not rows:
        raise ValueError(
            f"No factor of layer {layer} passes min_share or min_frac for these populations."
        )
    if sort_groups:
        M = mean0[rows]
        position = np.arange(len(rows), dtype=float)

        def _place_vec(row):
            v = row.to_numpy(dtype=float)
            return (
                int(np.argmax(v)),
                float((v * position).sum() / max(v.sum(), 1e-12)),
            )

        def _place(g):
            return _place_vec(M.loc[g])

        if len(cols) == 1:
            groups = sorted(groups, key=_place)
        else:  # the values of the first column by the place of their mean use; the others keep their order
            outer = [g.split(_SEP)[0] for g in groups]
            Mo = M.groupby(outer).mean()
            rank = {
                o: i
                for i, o in enumerate(
                    sorted(dict.fromkeys(outer), key=lambda o: _place_vec(Mo.loc[o]))
                )
            }
            groups = sorted(
                groups, key=lambda g: (rank[g.split(_SEP)[0]], groups.index(g))
            )
        mean0 = mean0.reindex(groups)
        cells["g"] = cells["label"].map({g: i for i, g in enumerate(groups)})
    # within a population, cells by their largest shown factor (row order), then by its weight
    R = S0.loc[cells.index, rows].to_numpy()
    cells["top"] = R.argmax(axis=1)
    cells["score"] = R.max(axis=1)
    for i, c in enumerate(by):
        cv = obs[c].loc[cells.index]
        cats = (
            [str(v) for v in cv.cat.categories]
            if hasattr(cv, "cat")
            else sorted(cv.astype(str).unique())
        )
        cells[f"_by{i}"] = (
            cv.astype(str).map({v: j for j, v in enumerate(cats)}).to_numpy()
        )
    keys = ["g", "top"] + [f"_by{i}" for i in range(len(by))] + ["score"]
    cells = cells.sort_values(keys, ascending=[True, True] + [True] * len(by) + [False])
    if cell_order == "cluster":
        from scipy.cluster.hierarchy import leaves_list, linkage

        parts = []
        for gi in range(len(groups)):
            idx = cells.index[cells["g"].to_numpy() == gi]
            if len(idx) > 2:
                idx = idx[
                    leaves_list(
                        linkage(
                            S0.loc[idx].to_numpy(), method="ward", optimal_ordering=True
                        )
                    )
                ]
            parts.append(cells.loc[idx])
        cells = pd.concat(parts)
    S0 = S0.loc[cells.index]
    shown, edges = {layer: rows}, []
    for k in range(layer + 1, top_layer + 1):
        P = _parent_weights(model, k)
        ups: List[str] = []
        for c in shown[k - 1]:
            col = P[c]
            for u, w in col.items():
                if w >= edge_threshold or u == col.idxmax():
                    edges.append((k, u, c, float(w)))
                    if u not in ups:
                        ups.append(u)
        shown[k] = ups
    if pie_by is None and len(cols) == 1:
        pie_lab, pie_cats = cells["label"], list(groups)
    else:
        pcol = cols[0] if pie_by is None else str(pie_by)
        if pcol not in obs.columns:
            raise ValueError(
                f"pie_by must be a column of model.adata.obs, not {pcol!r}."
            )
        pie_lab = obs[pcol].astype(str).loc[cells.index]
        pie_cats = [v for v in _values(pcol) if (pie_lab == v).any()]
    pie_colors = (
        _group_colors(model, cols[0], groups)
        if pie_by is None and len(cols) == 1
        else _group_colors(model, pcol, pie_cats)
    )
    use = {}
    for k in range(layer, top_layer + 1):
        mk = (
            _shares(model, k).loc[cells.index].groupby(pie_lab).mean().reindex(pie_cats)
        )
        for f in shown[k]:
            v = mk[f].to_numpy()
            use[f] = v / max(v.sum(), 1e-12)
    sig = {
        str(k): [str(g) for g in v[:n_genes]]
        for k, v in model.get_signatures_dict(top_genes=n_genes).items()
    }
    colors = _group_colors(model, cols[0], groups) if len(cols) == 1 else None
    X = S0[rows].to_numpy().T
    vmax = float(np.quantile(X, 0.99)) if vmax is None else float(vmax)

    if node_labels not in ("both", "genes", "names", "none"):
        raise ValueError(
            f"node_labels must be 'both', 'genes', 'names' or 'none', not {node_labels!r}."
        )
    if node_label_placement not in ("alternate", "clear"):
        raise ValueError(
            f"node_label_placement must be 'alternate' or 'clear', not {node_label_placement!r}."
        )
    nrow = len(rows)
    ncol = 4 if show_means else 3
    wr = list(width_ratios)
    if len(wr) == 4 and not show_means:
        wr = wr[:3]
    if len(wr) != ncol:
        raise ValueError(
            f"width_ratios needs {ncol} values (graph, gap, cell weights{', mean weights' if show_means else ''})."
        )
    hr = [0.04 * (len(cols) + len(extra)), 1]
    embedded = fig is not None and subplot_spec is not None
    if embedded:
        from matplotlib.gridspec import GridSpecFromSubplotSpec

        gs = GridSpecFromSubplotSpec(
            2,
            ncol,
            subplot_spec=subplot_spec,
            height_ratios=hr,
            width_ratios=wr,
            hspace=0.03,
            wspace=0.03,
        )
    else:
        if figsize is None:
            figsize = (10.5 if show_means else 9.0, max(3.0, 0.24 * nrow + 1.8))
        fig = plt.figure(figsize=figsize)
        gs = GridSpec(
            2,
            ncol,
            figure=fig,
            height_ratios=hr,
            width_ratios=wr,
            hspace=0.03,
            wspace=0.03,
        )
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(
        X, aspect="auto", cmap=FACTOR_CMAP, vmin=0, vmax=vmax, interpolation="nearest"
    )
    ax.set_yticks(range(nrow))
    if gene_colors:
        # each label as a row of words, so that each gene can have its own colour, where the tick label would be
        ax.set_yticklabels([""] * nrow)
        to_row = matplotlib.transforms.blended_transform_factory(
            ax.transAxes, ax.transData
        )
        ink = plt.rcParams["ytick.labelcolor"]
        ink = (
            plt.rcParams["ytick.color"] if ink == "inherit" else ink
        )  # the colour of the plain labels
        for r, f in enumerate(rows):
            _words(
                ax,
                (0, r),
                [f],
                [sig.get(f, [])],
                gene_colors,
                fontsize - 0.5,
                ink,
                to_row,
                (1.0, 0.5),
                (-1.5, 0),
            )
    else:
        ax.set_yticklabels(
            [f"{f}  {' '.join(sig.get(f, []))}" for f in rows],
            fontsize=fontsize - 0.5,
            style="italic",
        )
    ax.tick_params(axis="y", length=0, pad=1.5)
    bounds = np.cumsum([0] + [int((cells["label"] == g).sum()) for g in groups])
    ax.set_xticks([])
    ax.set_xlabel("cells", fontsize=fontsize - 0.5, labelpad=2)
    outer_of = [g.split(_SEP)[0] for g in groups]
    for i, b in enumerate(bounds[1:-1]):
        # with several groupby columns, the boundaries between values of the first column are wider
        wide = len(cols) == 1 or outer_of[i] != outer_of[i + 1]
        ax.axvline(b - 0.5, color="white", lw=0.8 if wide else 0.35)
    for sp in ax.spines.values():
        sp.set_visible(False)
    tb = fig.add_subplot(gs[0, 2], sharex=ax)
    if len(cols) == 1:
        strip_colors = [colors]
        cell_values = [cells["label"]]
    else:
        cell_values = [obs[c].astype(str).loc[cells.index] for c in cols]
        strip_colors = [
            _group_colors(model, c, list(dict.fromkeys(v)))
            for c, v in zip(cols, cell_values)
        ]
    for c in extra:
        v = obs[c].astype(str).loc[cells.index]
        vals = (
            [str(x) for x in obs[c].cat.categories if str(x) in set(v)]
            if hasattr(obs[c], "cat")
            else sorted(set(v))
        )
        cell_values.append(v)
        strip_colors.append(_group_colors(model, c, vals))
    tb.imshow(
        [
            [matplotlib.colors.to_rgb(cm[x]) for x in v]
            for cm, v in zip(strip_colors, cell_values)
        ],
        aspect="auto",
        interpolation="nearest",
    )
    for i in range(1, len(cell_values)):
        tb.axhline(i - 0.5, color="white", lw=0.6)
    tb.axis("off")
    n_strips = len(cell_values)
    labels = (
        strip_labels
        if strip_labels is not None
        else (cols + extra if n_strips > 1 else None)
    )
    if labels is not None:
        if len(labels) != n_strips:
            raise ValueError(
                "strip_labels needs one label per groupby column and per annotate column."
            )
        for i, t in enumerate(labels):
            tb.text(
                -0.01,
                i,
                str(t),
                transform=matplotlib.transforms.blended_transform_factory(
                    tb.transAxes, tb.transData
                ),
                ha="right",
                va="center",
                fontsize=fontsize - 0.5,
                color=_INK,
            )
    if legend and n_strips == 1:
        tb.legend(
            handles=[
                matplotlib.patches.Patch(color=colors[g], label=f"{g} ({b - a:,})")
                for g, a, b in zip(groups, bounds[:-1], bounds[1:])
            ],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.05),
            ncol=legend_ncol or min(len(groups), 5),
            frameon=False,
            fontsize=fontsize - 0.5,
            handlelength=1.0,
            handleheight=0.8,
            columnspacing=1.2,
            borderaxespad=0,
        )
    elif legend:
        for i, (cm, v) in enumerate(zip(strip_colors, cell_values)):
            counts = v.value_counts()
            leg = tb.legend(
                handles=[
                    matplotlib.patches.Patch(color=cm[x], label=f"{x} ({counts[x]:,})")
                    for x in cm
                ],
                loc="lower left" if i % 2 == 0 else "lower right",
                bbox_to_anchor=(0.0 if i % 2 == 0 else 1.0, 1.05 + 0.5 * (i // 2)),
                ncol=legend_ncol or min(len(cm), 3),
                frameon=False,
                fontsize=fontsize - 0.5,
                handlelength=1.0,
                handleheight=0.8,
                columnspacing=1.0,
                borderaxespad=0,
            )
            tb.add_artist(leg)
    # the graph
    gx = fig.add_subplot(gs[1, 0], sharey=ax)
    y = {f: float(i) for i, f in enumerate(rows)}
    if place_parents not in ("edges", "tree"):
        raise ValueError(
            f"place_parents must be 'edges' or 'tree', not {place_parents!r}."
        )
    for k in range(layer + 1, top_layer + 1):
        below = model.layer_names[k - 1]
        held = set(obs[below].astype(str).unique()) if below in obs.columns else set()
        kids: Dict[str, list] = {}
        strongest: Dict[str, tuple] = {}
        for kk, u, c, w in edges:
            if kk == k:
                kids.setdefault(u, []).append((c, w))
                if c not in strongest or w > strongest[c][1]:
                    strongest[c] = (u, w)
        placed_by_own = set()
        for u in shown[k]:
            ch = kids.get(u, [])
            if place_parents == "tree":
                own = [(c, w) for c, w in ch if strongest[c][0] == u]
                if own:
                    placed_by_own.add(u)
                ch = [(c, w) for c, w in own if c in held] or own or ch
            y[u] = sum(w * y[c] for c, w in ch) / sum(w for _, w in ch)
        # within half a row, a factor placed by the children it is the strongest parent of comes first, so that a
        # factor placed by the children of others does not push it away from its own
        order = sorted(
            shown[k],
            key=lambda f: y[f]
            + (0.0 if f in placed_by_own or place_parents != "tree" else 0.5),
        )
        ys = [y[f] for f in order]
        for i in range(1, len(ys)):
            ys[i] = max(
                ys[i], ys[i - 1] + max(1.0, min(1.45, (nrow - 1) / max(len(ys) - 1, 1)))
            )
        shift = np.mean([y[f] for f in order]) - np.mean(ys)
        for f, v in zip(order, ys):
            y[f] = v + shift
    xpos = lambda k: top_layer - k  # noqa: E731
    nfs = fontsize - 1.8 if node_fontsize is None else float(node_fontsize)
    halo = (
        [patheffects.withStroke(linewidth=1.6, foreground="white")]
        if node_label_halo
        else None
    )

    def _node_words(f):
        gl = sig.get(f, [])[:2]
        if node_genes is not None:
            return list(sig.get(f, [])[: int(node_genes)])
        return gl if len(" ".join(gl)) <= 9 else gl[:1]

    for k, u, c, w in edges:
        gx.plot(
            [xpos(k), xpos(k - 1)],
            [y[u], y[c]],
            color=_EDGE,
            lw=0.4 + 2.6 * w,
            alpha=0.35 + 0.6 * w,
            solid_capstyle="round",
            zorder=1,
        )
    pcols = [pie_colors[g] for g in pie_cats]
    pending = (
        []
    )  # node labels placed once the axes are final (node_label_placement="clear")
    for k in range(layer, top_layer + 1):
        for f in shown[k]:
            _pie(
                gx,
                xpos(k),
                y[f],
                use[f],
                pcols,
                pie_size if k > layer else 0.7 * pie_size,
            )
            if k > layer:
                gl = sig.get(f, [])[:2]
                if node_labels in ("both", "names"):
                    gx.text(
                        xpos(k),
                        y[f] - 0.42,
                        f,
                        fontsize=fontsize - 1.6,
                        color=_INK_2,
                        ha="center",
                        va="bottom",
                    )
                if node_labels in ("both", "genes"):
                    # with the genes alone, every other layer has them above its nodes, so that the labels of
                    # neighbouring layers do not run into each other
                    above = node_labels == "genes" and (k - layer) % 2 == 0
                    words = _node_words(f)
                    if not repeat_node_labels and k < top_layer:
                        ups = [
                            (w, u)
                            for kk, u, c, w in edges
                            if kk == k + 1 and c == f and u in shown[k + 1]
                        ]
                        if ups and _node_words(max(ups)[1]) == words:
                            continue
                    if node_label_placement == "clear":
                        pending.append((k, f, words, above))
                        continue
                    yl = y[f] - 0.42 if above else y[f] + 0.42
                    if gene_colors and any(g in gene_colors for g in words):
                        _words(
                            gx,
                            (xpos(k), yl),
                            [],
                            [words],
                            gene_colors,
                            nfs,
                            _INK_2,
                            gx.transData,
                            (0.5, 0.0 if above else 1.0),
                            (0, 0),
                            halo=node_label_halo,
                        )
                    else:
                        gx.text(
                            xpos(k),
                            yl,
                            " ".join(words),
                            fontsize=nfs,
                            color=_INK_2,
                            ha="center",
                            va="bottom" if above else "top",
                            style="italic",
                            path_effects=halo,
                        )
    lo = min(y.values()) - 1.0
    for k in range(layer, top_layer + 1):
        gx.text(
            xpos(k),
            lo,
            model.layer_names[k],
            fontsize=fontsize - 0.5,
            color=_INK,
            ha="center",
            va="bottom",
        )
    gx.set_xlim(-0.45, top_layer - layer + 0.3)
    gx.axis("off")
    if show_means:  # mean use per population
        bx = fig.add_subplot(gs[1, 3], sharey=ax)
        h = 0.8 / len(groups)
        # with several groupby columns, each bar has the colour of its value of the first column
        bar_colors = (
            colors
            if colors is not None
            else {g: strip_colors[0][g.split(_SEP)[0]] for g in groups}
        )
        for i, g in enumerate(groups):
            bx.barh(
                np.arange(nrow) - 0.4 + h * (i + 0.5),
                mean0.loc[g, rows].to_numpy(),
                height=h * 0.92,
                color=bar_colors[g],
                lw=0,
            )
        bx.set_xlabel("mean weight", fontsize=fontsize - 0.5, labelpad=1)
        bx.tick_params(axis="y", left=False, labelleft=False)
        bx.tick_params(axis="x", labelsize=fontsize - 1, length=2)
        for sp in ("top", "right", "left"):
            bx.spines[sp].set_visible(False)
    ax.set_ylim(max(nrow - 0.5, max(y.values()) + 0.9), min(-1.1, lo))
    if pending:
        segments = [
            ((xpos(k), y[u]), (xpos(k - 1), y[c]), 0.4 + 2.6 * w)
            for k, u, c, w in edges
        ]

        def draw(k, f, words, anchor, offset):
            if gene_colors and any(g in gene_colors for g in words):
                return _words(
                    gx,
                    (xpos(k), y[f]),
                    [],
                    [words],
                    gene_colors,
                    nfs,
                    _INK_2,
                    gx.transData,
                    anchor,
                    offset,
                    halo=node_label_halo,
                )
            return gx.annotate(
                " ".join(words),
                (xpos(k), y[f]),
                xytext=offset,
                textcoords="offset points",
                ha={0.0: "left", 0.5: "center", 1.0: "right"}[anchor[0]],
                va={0.0: "bottom", 0.5: "center", 1.0: "top"}[anchor[1]],
                fontsize=nfs,
                color=_INK_2,
                style="italic",
                path_effects=halo,
                annotation_clip=False,
            )

        _place_clear(
            fig,
            gx,
            sorted(pending, key=lambda t: -t[0]),
            {
                (xpos(k), y[f]): pie_size if k > layer else 0.7 * pie_size
                for k in range(layer, top_layer + 1)
                for f in shown[k]
            },
            segments,
            draw,
            lambda k, f: (xpos(k), y[f]),
        )
    if embedded:
        cax = ax.inset_axes([0.0, -0.075, 0.35, 0.02])
    else:
        cax = fig.add_axes([0.42, 0.02, 0.2, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    label = (
        colorbar_label
        if colorbar_label is not None
        else f"{model.layer_names[layer]} weight of the cell (normalised)"
    )
    if embedded:
        cax.text(
            -0.04,
            0.5,
            label,
            transform=cax.transAxes,
            ha="right",
            va="center",
            fontsize=fontsize - 0.5,
        )
    else:
        cb.set_label(label, fontsize=fontsize - 0.5)
    cb.ax.tick_params(labelsize=fontsize - 1)
    if save is not None:
        fig.savefig(save, bbox_inches="tight", dpi=200)
    if show:
        plt.show()
        return None
    return fig
