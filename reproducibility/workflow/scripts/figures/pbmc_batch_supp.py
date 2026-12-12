"""Supplementary figures of the two PBMC batch data sets (supp_pbmcs2b, supp_ifn) and their trees (supp_pbmcs2b_tree,
supp_ifn_tree).

The uncorrected embedding (cell type, batch, Leiden), scDEF without and with batch annotations at layers 0 and 2, and
no panel of batch mixing per layer (its values are in the numbers) or of the per-batch gene scaling.
The tree is of the fit named in figures.batch.supp (with batch annotations for two donors, the decomposition for the
interferon data), top 10 genes per factor.
"""
import os
import sys
import textwrap

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

import scdef as scd  # noqa: E402
from _benchmark import figures_pbmc, graphs, models  # noqa: E402

cfg = sm.params.cfg
spec = cfg["supp"][sm.wildcards.which]
ISG = list(cfg["isg"])
LAYERS = list(cfg["layers"])
INK, MUTED, FIT = fc.INK, fc.MUTED, fc.FIT
fc.apply_batch_style()


def placement(m):
    return figures_pbmc.placement(m, LAYERS, int(cfg["min_cells"]))


def uncorrected_embedding(adata):
    """The tutorials' scanpy embedding: normalise, log, regress out depth and mt, scale, PCA, 10-neighbour graph on
    40 PCs, UMAP, Leiden at resolution 1."""
    a = adata.copy()
    a.X = a.layers["counts"].copy()
    a.uns.pop("log1p", None)              # X is raw counts again
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.regress_out(a, ["total_counts", "pct_counts_mt"])
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, svd_solver="arpack", random_state=0)
    sc.pp.neighbors(a, n_neighbors=10, n_pcs=40, random_state=0)
    sc.tl.umap(a, random_state=0)
    sc.tl.leiden(a, resolution=1.0, key_added="leiden", flavor="igraph", n_iterations=2, directed=False,
                 random_state=0)
    return np.asarray(a.obsm["X_umap"]), a.obs["leiden"].astype(str).to_numpy()


def big_palette(cats):
    pal = sc.pl.palettes.default_102
    return {c: pal[i % len(pal)] for i, c in enumerate(cats)}


def scatter(ax, xy, values, colors, title, order=None):
    fc.umap(ax, xy, [colors[v] for v in values], order=order, title=title)


def factor_legend(ax, values, colors):
    """The factors of a layer as a legend right of the UMAP, in the order of their numbers."""
    names = sorted(set(values), key=lambda v: (len(v), v))
    h = [plt.Line2D([], [], marker="o", ls="", ms=2.6, mfc=colors[v], mec="none") for v in names]
    ax.legend(h, names, ncol=1 if len(names) <= 12 else 2, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0),
              fontsize=5.2, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.25, columnspacing=0.5)


def supp_figure(title_batch, a, nob, ref, dec, extra):
    xy, leiden = uncorrected_embedding(a)
    obs = a.obs
    order = np.random.default_rng(0).permutation(a.n_obs)
    types = sorted(obs["cell_type"].astype(str).unique())
    batches = fc.batch_order(obs["batch"].astype(str).unique())     # control blue, IFN-beta orange

    # two rows; the batch ARI
    # within cell types of the three models is still written to the numbers (placement_*)
    fig = plt.figure(figsize=(7.2, 6.2))
    G = GridSpec(3, 1, figure=fig, height_ratios=[1.15, 1.0, 1.0], hspace=0.36, left=0.07, right=0.97, top=0.96,
                 bottom=0.02)
    # A-C: uncorrected
    gA = GridSpecFromSubplotSpec(1, 3, subplot_spec=G[0], wspace=0.62)
    tcol = fc.batch_figure_palette(types)
    bcol = dict(zip(batches, fc.BATCH_COLORS))
    lcol = big_palette(sorted(set(leiden), key=int))
    axA = fig.add_subplot(gA[0]); scatter(axA, xy, obs["cell_type"].astype(str).to_numpy(), tcol, "cell type", order=order)
    axB = fig.add_subplot(gA[1]); scatter(axB, xy, obs["batch"].astype(str).to_numpy(), bcol, title_batch, order=order)
    axC = fig.add_subplot(gA[2]); scatter(axC, xy, leiden, lcol, "Leiden clusters", order=order)
    h = [plt.Line2D([], [], marker="o", ls="", ms=3, mfc=c, mec="none") for c in tcol.values()]
    # 5.2 pt, the long names on two lines
    axA.legend(h, [textwrap.fill(t, 20) for t in types], ncol=1, frameon=False, loc="upper left",
               bbox_to_anchor=(1.0, 1.0), fontsize=5.2, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.25)
    h = [plt.Line2D([], [], marker="o", ls="", ms=3, mfc=c, mec="none") for c in bcol.values()]
    axB.legend(h, batches, ncol=1, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0),
               fontsize=5.2, handletextpad=0.05, borderaxespad=0.1)
    # D, E: scDEF factors on the uncorrected embedding, layers 0 and 2, one row per model, each with its legend
    rows = []
    for k, (m, lab) in enumerate(((nob, FIT["nobatch"]), (ref, FIT["ref"]))):
        gD = GridSpecFromSubplotSpec(1, 4, subplot_spec=G[1 + k], width_ratios=[1, 0.62, 1, 0.62], wspace=0.05)
        rows.append(gD[0])
        for j, layer in enumerate(("L0", "L2")):
            vals = m.adata.obs[layer].astype(str).reindex(obs.index).to_numpy()
            col = big_palette(sorted(set(vals), key=lambda v: (len(v), v)))
            ax = fig.add_subplot(gD[2 * j])
            scatter(ax, xy, vals, col, f"L{layer[1]} {lab}", order=order)
            factor_legend(ax, vals, col)
    for ax in fig.axes:      # no white panel backgrounds, which cut the legends that reach into the next panel
        ax.patch.set_visible(False)
    letters = [(axA, "A"), (axB, "B"), (axC, "C"), (rows[0], "D"), (rows[1], "E")]
    for obj, letter in letters:
        bb = obj.get_position(fig)
        lift = 0.012
        fig.text(bb.x0 - 0.03, bb.y1 + lift, letter, fontsize=10, fontweight="bold", va="bottom")
    fc.save(fig, sm.output.pdf, sm.output.png, dpi=400)
    plt.close(fig)
    return dict(n_leiden=int(len(set(leiden))))


a = models.read_prepared(sm.input.data)
nob = models.load(fc.model_dir(sm.input.nobatch), a, "nobatch")
ref = models.load(fc.model_dir(sm.input.batch), a, "batch")
dec = models.load(fc.model_dir(sm.input.decomposed), a, "decomposed")
numbers = supp_figure(spec["batch_label"], a, nob, ref, dec, bool(spec["extra"]))
numbers["placement_no_batch_key"] = placement(nob).round(3).to_dict("index")
numbers["placement_batch_key"] = placement(ref).round(3).to_dict("index")
numbers["placement_decomposed"] = placement(dec).round(3).to_dict("index")
fc.write_json(numbers, sm.output.numbers)

tree_model = {"batch": ref, "decomposed": dec, "nobatch": nob}[spec["tree"]]
tree_token = {"batch": sm.input.batch, "decomposed": sm.input.decomposed, "nobatch": sm.input.nobatch}[spec["tree"]]
bcol = fc.batch_colors(tree_model.adata.obs["batch"].astype(str).unique())     # the pies in the colours of A-C
tree_model.adata.uns["batch_colors"] = [bcol[str(b)] for b in tree_model.adata.obs["batch"].cat.categories]
scd.tl.set_confident_signatures(tree_model)      # filtering clears them; make_graph needs them
labels = graphs.factor_labels(tree_model)
g = scd.pl.make_graph(tree_model, wedged="batch", show_signatures=True, top_genes=10, factor_annotations=labels,
                      n_cells_label=True)
graphs.render_pdf(g, sm.output.tree)
fc.write_json(graphs.tree_numbers(tree_model, model=os.path.realpath(fc.model_dir(tree_token)), annotations=labels),
              sm.output.tree_numbers)
print("wrote", sm.output.pdf, sm.output.tree)
