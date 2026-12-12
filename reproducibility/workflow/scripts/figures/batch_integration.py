"""Figure 5 (fig4_batch_integration): batch integration with the batch workflow, on two PBMC data sets as parallel
columns. Correct with the batch key, then decompose:

- two healthy donors (two-donor PBMCs);
- control against IFN-beta (interferon PBMCs), where batch is confounded with condition.

Rows: UMAPs of the corrected fit by cell type and by batch at layers 0-2; what the per-batch gene scaling absorbed;
the programmes plot (scd.pl.programmes) of the decomposition, layer 0 up to the fixed layer 2, with the cells grouped
by batch, up to the same number of cells of each of six cell types in each batch, ordered within each batch by
hierarchical clustering of their normalized layer-0 weights, a strip for the batch and one for the cell type (which
does not group the cells) in the colours of the UMAPs, pies by cell type, and no mean weights.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

import scdef as scd  # noqa: E402
from _benchmark import models  # noqa: E402

cfg = sm.params.cfg
ISG = list(cfg["isg"])
ISG_COLOR = "#e08a2c"
LAYERS = list(cfg["layers"])
INK, MUTED, FIT = fc.INK, fc.MUTED, fc.FIT
fc.apply_batch_style()


def isg_axes(ref, dec, adata):
    """Where the interferon programme lives: best |r| of any single dimension with the ISG score."""
    import harmonypy
    a = adata.copy()
    a.X = a.layers["counts"].copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.tl.score_genes(a, [g for g in ISG if g in a.var_names], score_name="isg", random_state=0)
    isg = a.obs["isg"].to_numpy()

    def best(rep):
        r = np.array([abs(np.corrcoef(rep[:, j], isg)[0, 1]) for j in range(rep.shape[1])])
        return float(np.nanmax(r)), int(np.nanargmax(r))

    out = {}
    for key, m in (("corrected", ref), ("audit", dec)):
        r, j = best(np.asarray(m.adata.obsm["X_L0"]))
        out[key] = dict(r=r, factor=m.factor_names[0][j])
    # Harmony on the tutorial's PCA (normalise, log, regress out depth and mt, scale)
    sc.pp.regress_out(a, ["total_counts", "pct_counts_mt"])
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=50, svd_solver="arpack", random_state=0)
    ho = harmonypy.run_harmony(a.obsm["X_pca"], a.obs, ["batch"], verbose=False)
    z = np.asarray(ho.Z_corr)
    z = z if z.shape[0] == a.n_obs else z.T
    out["harmony"] = dict(r=best(z)[0], factor=None)
    gs = scd.tl.get_batch_specific_genes_from_gene_scale(ref)
    col = [c for c in gs.columns if "STIM" in str(c) or "IFN" in str(c)][0]
    pct = gs[col].rank(pct=True)
    out["gene_scale_isg_median_percentile"] = float(np.median(pct[[g for g in ISG if g in pct.index]]))
    return out


def umap_grid(fig, spec, m, batch_label):
    scd.tl.umap(m, layers=[2, 1, 0])
    obs = m.adata.obs
    types = sorted(obs["cell_type"].unique())
    tcol = fc.batch_figure_palette(types)
    bcol = fc.batch_colors(obs["batch"].unique())         # control blue, IFN-beta orange
    g = GridSpecFromSubplotSpec(2, 3, subplot_spec=spec, wspace=0.05, hspace=0.08)
    order = np.random.default_rng(0).permutation(m.adata.n_obs)            # no batch drawn on top of the other
    for j, layer in enumerate(LAYERS):
        xy = np.asarray(m.adata.obsm[f"X_umap_{layer}"])
        for i, (key, col) in enumerate((("cell_type", tcol), ("batch", bcol))):
            ax = fig.add_subplot(g[i, j])
            fc.umap(ax, xy, [col[v] for v in obs[key].to_numpy()], order=order)
            if i == 0:
                ax.set_title(f"Layer {layer[1]}", pad=2)
            if j == 0:
                ax.set_ylabel("cell type" if i == 0 else batch_label, labelpad=2)
    return tcol, bcol


def legend_row(ax, colors, title, ncol, loc="upper left", fontsize=None):
    ax.axis("off")
    h = [plt.Line2D([], [], marker="o", ls="", ms=3.2, mfc=c, mec="none") for c in colors.values()]
    ax.legend(h, list(colors), title=title, ncol=ncol, frameon=False, loc=loc, fontsize=fontsize,
              handletextpad=0.1, columnspacing=0.6 if fontsize is None else 0.35, title_fontsize=6, borderaxespad=0)


def gene_scale_panel(ax, ref, ratio_label, annotate_top=0, step=8, n_isg=6):
    """What the per-batch gene scaling absorbed: genes ranked by the log2 ratio of the second batch's scaling to the
    first's; interferon-stimulated genes in orange."""
    gs = scd.tl.get_batch_specific_genes_from_gene_scale(ref)
    cols = [c for c in gs.columns if c in set(map(str, ref.batches))]
    v = gs[cols[-1]].sort_values(ascending=False)
    x = np.arange(len(v))
    isg = np.isin(v.index, ISG)
    ax.scatter(x[~isg], v.to_numpy()[~isg], s=1.0, lw=0, color="#b5b5b5", rasterized=True)
    ax.scatter(x[isg], v.to_numpy()[isg], s=6, lw=0, color=ISG_COLOR, zorder=3, label="interferon-stimulated genes")
    labelled = [g for g in v.index[isg] if v.index.get_loc(g) < 300][:n_isg]
    labelled += [g for g in v.index[:annotate_top] if g not in labelled]
    # the labels in a row along the top of the panel, above the points (the y axis has room for them), each joined to
    # its gene by a thin line to the middle of its lower edge, the interferon-stimulated genes in orange as their points;
    # left to right in the order of the genes' log2 ratios, the legend at the lower left
    fs = 5.4
    lo, hi = float(v.min()), float(v[labelled].max()) if labelled else float(v.max())
    top = lo + (hi - lo) / 0.66 if labelled else float(v.max())
    ax.set_ylim(lo - 0.04 * (top - lo), top)
    width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    xt = 0.035
    for g in sorted(labelled, key=lambda g: -v[g]):
        ax.annotate(g, (x[v.index.get_loc(g)], v[g]), xytext=(xt, 0.99), textcoords="axes fraction", ha="left",
                    va="top", fontsize=fs, style="italic", color=ISG_COLOR if g in ISG else MUTED,
                    arrowprops=dict(arrowstyle="-", lw=0.3, color=MUTED, shrinkA=1.0, shrinkB=0.8,
                                    relpos=(0.5, 0.0)))
        xt += (len(g) * 0.62 + 2.2) * fs / width_pt
    ax.axhline(0, color="#cccccc", lw=0.5)
    # an x-axis label and a legend instead of text in the corners; the median percentile stays in the numbers file
    ax.set_xlabel("ranked genes", labelpad=2)
    ax.set_ylabel(f"log2 ratio\n{ratio_label}", labelpad=1)
    ax.set_xticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=5.4, handletextpad=0.1, markerscale=1.2, borderaxespad=0.2)
    pct = v.rank(pct=True)[[g for g in ISG if g in v.index]]
    return float(np.median(pct))


def load(token, data, kind):
    return models.load(fc.model_dir(token), data, kind)


a2b, aif = models.read_prepared(sm.input.data_2b), models.read_prepared(sm.input.data_ifn)
ref2b, dec2b = load(sm.input.batch_2b, a2b, "batch"), load(sm.input.dec_2b, a2b, "decomposed")
refif, decif = load(sm.input.batch_ifn, aif, "batch"), load(sm.input.dec_ifn, aif, "decomposed")
isg = isg_axes(refif, decif, aif)


def annotate_colors(m, types, batches, tcol, bcol):
    """The cell type and batch colours of the UMAPs, as the categories and colours of the decomposition's AnnData, so
    that the colour strips and pies of the programmes plot match the UMAP legends (two annotations, no merged
    palette)."""
    obs = m.adata.obs
    for key, values, cmap in (("cell_type", types, tcol), ("batch", batches, bcol)):
        cats = sorted(set(obs[key].astype(str)))
        obs[key] = pd.Categorical(obs[key].astype(str), categories=cats)
        m.adata.uns[f"{key}_colors"] = [plt.matplotlib.colors.to_hex(cmap[c]) if c in cmap else "#dddddd" for c in cats]


def programme_rows(m, types, batches):
    """The rows of the programmes plot as they were selected when the cells were grouped by cell type and batch: the
    layer-0 factors that a cell type of a batch uses with a mean normalised weight of at least ``min_share``, or that
    are the largest factor of at least ``min_frac`` of the cells shown (at least 10), in the order of the tree; so that
    grouping the cells by batch alone does not change which programs are shown."""
    from scdef.plotting.programmes import _drawn_cells, _tree_order
    obs = m.adata.obs
    lab = obs["cell_type"].astype(str) + "|" + obs["batch"].astype(str)
    groups = [g for g in (f"{t}|{b}" for t in types for b in batches) if (lab == g).any()]
    S0, glab, mean0 = _drawn_cells(m, lab, groups, int(cfg["programmes"]["cells_per_group"]), 0, None, 0)
    argmax = S0.idxmax(axis=1).value_counts()
    nmin = max(10, int(0.02 * len(S0)))
    cand = set(mean0.columns[(mean0 >= float(cfg["programmes"]["min_share"])).any(axis=0)]) | set(
        argmax.index[argmax >= nmin])
    return [f for f in _tree_order(m, 0) if f in cand]


def programme_numbers(m, types, batches):
    """Mean normalised layer-0 weight of every factor in each cell type and batch, and the top genes, for the text."""
    from scdef.plotting.programmes import _shares
    S = _shares(m, 0)
    obs = m.adata.obs.loc[S.index]
    lab = obs["cell_type"].astype(str) + " | " + obs["batch"].astype(str)
    groups = [f"{t} | {b}" for t in types for b in batches]
    mean = S.groupby(lab).mean().loc[groups]
    sig = {str(k): [str(g) for g in v[:10]] for k, v in m.get_signatures_dict(top_genes=10).items()}
    return dict(mean_weight=mean.round(4).to_dict("index"), top_genes={f: sig.get(f, []) for f in mean.columns})


# 7.2 x 5.8 in, without titles over the two columns: the caption names the two data sets
fig = plt.figure(figsize=(7.2, 5.8))
G = GridSpec(3, 2, figure=fig, height_ratios=[1.6, 0.68, 2.55], width_ratios=[1, 1],
             hspace=0.24, wspace=0.2, left=0.06, right=0.985, top=0.975, bottom=0.06)
columns = ((ref2b, dec2b, "donor", "donor 2 / donor 1", 4, 3, list(cfg["programmes"]["pbmcs2b"])),
           (refif, decif, "condition", "IFN-β / control", 5, 0, list(cfg["programmes"]["ifn"])))
letters, numbers = [], {}
for c, (ref, dec, blabel, rlabel, ncol, top, types) in enumerate(columns):
    g1 = GridSpecFromSubplotSpec(2, 1, subplot_spec=G[0, c], height_ratios=[1, 0.3], hspace=0.04)
    tcol, bcol = umap_grid(fig, g1[0], ref, blabel)
    legend_row(fig.add_subplot(g1[1]), {**tcol, **bcol}, None, ncol, fontsize=5.4)
    gB = GridSpecFromSubplotSpec(1, 2, subplot_spec=G[1, c], width_ratios=[0.12, 1], wspace=0)
    axB = fig.add_subplot(gB[1])
    gene_scale_panel(axB, ref, rlabel, annotate_top=top, step=5.5, n_isg=5)
    batches = fc.batch_order(dec.adata.obs["batch"].astype(str).unique())
    annotate_colors(dec, types, batches, tcol, bcol)
    gC = GridSpecFromSubplotSpec(2, 1, subplot_spec=G[2, c], height_ratios=[0.04, 1], hspace=0)
    # cells grouped by batch, the same number of cells of each of the six cell types in each batch, clustered within
    # each batch, with the cell type as a strip that does not group them (as Supplementary Figure
    # hgsoc_programmes); the cells of the other types are left out through a batch column that only they lack
    obs = dec.adata.obs
    shown = obs["cell_type"].astype(str).isin(types).to_numpy()
    obs["batch_of_shown_types"] = pd.Categorical(np.where(shown, obs["batch"].astype(str), "other"),
                                                 categories=list(batches) + ["other"])
    bcolors = dict(zip(obs["batch"].cat.categories, dec.adata.uns["batch_colors"]))
    dec.adata.uns["batch_of_shown_types_colors"] = [bcolors[b] for b in batches] + ["#dddddd"]
    rows = programme_rows(dec, types, batches)
    # node pies by cell type, in the colours of the cell type strip
    # the tree up to layer 3: L3_1 of the interferon decomposition is the parent of the
    # control (L2_0) and stimulated (L2_2) monocyte branches
    # legible tree labels: the
    # gene labels of the nodes at 5.3 pt with a white outline, the top gene of each node, each programme labelled once,
    # at its highest node, a wider tree and a narrower heatmap; factor names upright, genes in italics
    n_axes = len(fig.axes)
    scd.pl.programmes(dec, groupby="batch_of_shown_types", groups=batches, balance_by="cell_type",
                      annotate=["cell_type"], cell_order="cluster", factors=rows, top_layer=3, layer=0,
                      sort_groups=False, max_cells_per_group=int(cfg["programmes"]["cells_per_group"]) * len(types),
                      n_genes=2, fontsize=5.9,
                      fig=fig, subplot_spec=gC[1], show=False, pie_size=20, node_labels="genes",
                      width_ratios=(1.22, 1.0, 0.95) if c == 0 else (1.0, 1.22, 0.95),   # room for F's labels
                      colorbar_label="normalized L0 weight",
                      place_parents="tree", pie_by="cell_type", legend=False, show_means=False,
                      strip_labels=[blabel, "cell type"], gene_colors={g: ISG_COLOR for g in ISG},
                      node_fontsize=5.3, node_genes=1, repeat_node_labels=False, node_label_halo=True,
                      node_label_placement="clear")
    for a_ in fig.axes[n_axes:]:
        for ch in a_.child_axes:        # the colour bar's ticks at 5.3 pt
            ch.tick_params(labelsize=5.3)
        if a_.get_xlabel() == "cells" and a_.child_axes:
            # "cells" centred directly under the heatmap and the colour bar below it, so that the label is not read as
            # the colour bar's; the axes reach below
            # the heatmap, as they share y with the tree, so the label is placed from the bottom of the image
            h_pt = a_.get_position().height * fig.get_figheight() * 72
            y0 = a_.transAxes.inverted().transform(a_.transData.transform((0, a_.images[0].get_extent()[2])))[1]
            a_.xaxis.set_label_coords(0.5, y0 - 1.5 / h_pt)
            top = y0 - (1.5 + 1.25 * a_.xaxis.label.get_fontsize() + 2.0) / h_pt
            for ch in a_.child_axes:
                ch.set_axes_locator(lambda ax_, r_, p=a_, b=(0.0, top - 0.02, 0.35, 0.02):
                                    Bbox.from_bounds(*b).transformed(p.transAxes - p.figure.transSubfigure))
    # the interferon-stimulated genes in orange wherever they label a row or a node, as in E; the rows with one among their top 10 genes stay in the numbers file
    isg_rows = {}
    if blabel == "condition":
        top10 = {str(k): [str(g) for g in v[:10]] for k, v in dec.get_signatures_dict(top_genes=10).items()}
        isg_rows = {f: [g for g in top10.get(f, []) if g in ISG] for f in rows}
        isg_rows = {f: g for f, g in isg_rows.items() if g}
    numbers["pbmcs2b" if c == 0 else "ifn"] = dict(programmes=dict(programme_numbers(dec, types, batches), rows=rows,
                                                                   interferon_rows=isg_rows),
                                                    layer_sizes=dict(corrected=[len(f) for f in ref.factor_lists],
                                                                     decomposed=[len(f) for f in dec.factor_lists]))
    base = "ABC" if c == 0 else "DEF"
    letters += list(zip((g1[0], gB[0], gC[0]), base))
for spec, letter in letters:
    bb = spec.get_position(fig)
    fig.text(bb.x0 - 0.04, bb.y1 + 0.003, letter, fontsize=10, fontweight="bold", va="bottom")
fc.save(fig, sm.output.pdf, sm.output.png, dpi=400)
plt.close(fig)
numbers["ifn"]["isg"] = isg
fc.write_json(numbers, sm.output.numbers)
print("wrote", sm.output.pdf)
