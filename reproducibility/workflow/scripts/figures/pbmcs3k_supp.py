"""Supplementary figures of the 3k PBMCs: the unsupervised hierarchy (supp_pbmcs3k), the correspondence with the
annotated types (supp_pbmcs3k_scores) and the tree with signatures (supp_pbmcs3k_tree).

The tree prints each signature's posterior stability on every node; the stabilities are also in the
numbers of supp_pbmcs3k (signature_stability).

supp_pbmcs3k: A hierarchy; B UMAPs of the layers; C BRD of every layer-0 factor before the last filter, D against the
Gini index of its loadings; E the posterior predictive check of each layer-0 factor of the learned model (rule
predictive_check; the model shown is the learned model without the factors that fail it); F, G the cell and
gene scales.
supp_pbmcs3k_scores: A F1 of factors against annotated types; B signature scores of
the tutorial's markers.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

import scdef as scd  # noqa: E402
from scdef.utils import data_utils  # noqa: E402
from _benchmark import figures_pbmc, graphs  # noqa: E402

cfg = sm.params.cfg
TYPES = list(cfg["types"])
fc.apply_batch_style()


def umap_panels(fig, spec, m, tcol):
    """Every layer below the root. The raw
    weights of two factors draw threads; with ``umap_log`` (as in the planaria figure) the UMAPs are of the log cell
    weights, and layer 4 of the negative binomial model, two factors, shows its two groups."""
    layers = figures_pbmc.shown_layers(m)
    scd.tl.umap(m, layers=layers, use_log=bool(cfg.get("umap_log", False)))
    obs = m.adata.obs
    order = np.random.default_rng(0).permutation(m.adata.n_obs)
    g = GridSpecFromSubplotSpec(1, len(layers), subplot_spec=spec, wspace=0.05)
    for i, k in enumerate(layers):
        ax = fig.add_subplot(g[i])
        xy = np.asarray(m.adata.obsm[f"X_umap_{m.layer_names[k]}"])
        fc.umap(ax, xy, [tcol[t] for t in obs["cell_type"].to_numpy()], order=order, title=f"Layer {k}")
    return fig.axes[-len(layers)]


def signature_stability(m):
    """The posterior stability of each factor's signature (weighted Jaccard with the top genes of each posterior
    sample), as the tree prints it, and the number of genes of each signature."""
    out = {}
    for k in range(m.n_layers):
        sigs, _, conf = scd.tl.get_stored_confident_signatures(m, layer_idx=k, return_combined_scores=True,
                                                                return_signature_confidences=True)
        out[m.layer_names[k]] = {f: (round(float(conf[f]), 3) if np.isfinite(conf.get(f, np.nan)) else None)
                                 for f in m.factor_names[k]}
        out[m.layer_names[k] + "_n_genes"] = {f: len(sigs.get(f, [])) for f in m.factor_names[k]}
    return out


def relevance_panels(ax_c, ax_d, m, assessed):
    """BRD of every layer-0 factor of the final fit, and against the sparsity (Gini) of its loadings; the factors kept,
    removed by the predictive check (``assessed``: the layer-0 factors that the last filter kept and the check assessed)
    and removed by the last filter marked apart, such that the counts agree with E. Axis labels as scd.pl.gini_brd and scd.pl.relevance draw them."""
    brd = np.asarray(m.pmeans["brd"]).ravel()
    W = np.asarray(m.pmeans[f"{m.layer_names[0]}W"])
    gini = np.array([scd.utils.score_utils.gini(W[k]) for k in range(W.shape[0])])
    idx = np.arange(brd.size)
    kept = np.isin(idx, np.asarray(m.factor_lists[0]))
    by_check = np.isin(idx, np.asarray(assessed)) & ~kept
    by_filter = ~kept & ~by_check
    col = np.where(kept, "#2f6f9e", "#b5b5b5")
    ax_c.bar(idx, brd, color=np.where(by_filter, "white", col), edgecolor=np.where(by_filter, "#6e6e6e", col),
             linewidth=0.6, width=0.8)
    ax_c.set_xlabel("Factor", labelpad=6)
    ax_c.set_ylabel("BRD posterior mean", labelpad=1)
    ax_c.set_xticks([])
    ax_d.scatter(gini[by_check], brd[by_check], s=10, color="#b5b5b5", lw=0)
    ax_d.scatter(gini[kept], brd[kept], s=10, color="#2f6f9e", lw=0)
    ax_d.scatter(gini[by_filter], brd[by_filter], s=12, facecolor="white", edgecolor="#6e6e6e", lw=0.7, zorder=3)
    ax_d.set_xlabel("Gini index", labelpad=1)
    ax_d.set_ylabel("BRD posterior mean", labelpad=1)
    ax_d.set_xlim(0, 1)
    for a in (ax_c, ax_d):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    return dict(n_l0_before_last_filter=int(brd.size), n_kept=int(kept.sum()), n_removed_by_check=int(by_check.sum()),
                n_removed_by_filter=int(by_filter.sum()),
                spearman_gini_brd=float(pd.Series(gini).corr(pd.Series(brd), method="spearman")))


def check_panel(ax, table):
    """Observed against predicted co-detection of the top genes of each layer-0 factor of the learned model (scd.tl.
    factor_predictive_check), the factors kept and removed by the check marked as in D; the line where they are equal
    and the threshold of the check (dashed)."""
    passes = table["passes"].astype(str).str.lower().eq("true").to_numpy()
    x, y = table["predicted"].to_numpy(float), table["observed"].to_numpy(float)
    lo, hi = 0.05, 30.0
    end = 12.0  # the lines stop past the largest factor, below the legend
    ax.plot([lo, end], [lo, end], color="0.6", lw=0.6, zorder=0)
    ax.plot([lo, end], [0.75 * lo, 0.75 * end], color="0.6", lw=0.6, ls="--", zorder=0)
    ax.scatter(x[~passes], y[~passes], s=10, color="#b5b5b5", lw=0)
    ax.scatter(x[passes], y[passes], s=10, color="#2f6f9e", lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted co-detection", labelpad=1)
    ax.set_ylabel("Observed co-detection", labelpad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    r = table["ratio"].to_numpy(float)
    return dict(n_factors=int(len(table)), n_kept=int(passes.sum()), n_removed=int((~passes).sum()),
                removed_cells=int(table["n_cells"][~passes].sum()),
                ratio_kept=[round(float(np.nanmin(r[passes])), 2), round(float(np.nanmax(r[passes])), 2)],
                ratio_removed=[round(float(np.nanmin(r[~passes])), 2), round(float(np.nanmax(r[~passes])), 2)]
                if (~passes).any() else None)


def scale_panels(ax_e, ax_f, m):
    """Posterior means of the cell scales against the library sizes, and of the gene scales against the total counts of
    each gene (scd.pl.scales, drawn here in the style of panel D)."""
    lib = np.asarray(m.batch_lib_sizes).ravel()
    cs = np.asarray(m.pmeans["cell_scale"]).ravel()
    tot = np.asarray(m.X.sum(axis=0)).ravel()
    gs = np.asarray(m.pmeans["gene_scale"]).ravel()
    for a, x, y, xl, yl in ((ax_e, lib, cs, "Observed library size", "Learned cell size factor"),
                            (ax_f, tot, gs, "Observed gene scale", "Learned gene size factor")):  # scd.pl.scales labels
        a.scatter(x, y, s=2, color="#2f6f9e", lw=0, alpha=0.5, rasterized=True)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel(xl, labelpad=1); a.set_ylabel(yl, labelpad=1)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    sp = lambda x, y: float(pd.Series(x).corr(pd.Series(y), method="spearman"))
    return dict(spearman_cell_scale_library=sp(lib, cs), spearman_gene_scale_total=sp(tot, gs))


m = figures_pbmc.annotate_3k(fc.load(sm.input.fitted, sm.input.data, "nobatch"), TYPES)
markers = sm.params.markers
tcol = fc.palette(TYPES)
f1 = data_utils.get_assignment_scores(m, "Cell types", TYPES)
sig = data_utils.get_signature_scores(m, "Cell types", TYPES, markers=markers, top_genes=int(cfg["signature_top_genes"]))

fig = plt.figure(figsize=(7.2, 6.3))
G = GridSpec(3, 1, figure=fig, height_ratios=[2.3, 1.05, 1.15], hspace=0.42, left=0.085, right=0.985, top=0.99,
             bottom=0.065)
letters = []
# node labels at 28, legible in print; nodes have a fixed size, so the layout is unchanged
ax = fig.add_subplot(G[0]); graphs.hierarchy_panel(ax, m, fontsize="28", pad=0.3, tree=True); letters.append((ax, "A"))  # tree edges
letters.append((umap_panels(fig, G[1], m, tcol), "B"))
handles = [plt.Line2D([], [], marker="o", lw=0, ms=3, color=tcol[t], label=t) for t in TYPES]
fig.legend(handles=handles, loc="upper center", ncol=9, frameon=False, fontsize=5.6,
           bbox_to_anchor=(0.53, G[1].get_position(fig).y0 - 0.004), handletextpad=0.1, columnspacing=0.8)
# row C-G across the page width
g2 = GridSpecFromSubplotSpec(1, 6, subplot_spec=G[2], width_ratios=[1.1, 1, 1, 1, 1, 0.06], wspace=0.75)
ax_c, ax_d = fig.add_subplot(g2[0]), fig.add_subplot(g2[1])
brd_numbers = relevance_panels(ax_c, ax_d, m, fc.load(sm.input.learned, sm.input.data, "nobatch").factor_lists[0])
ax_e = fig.add_subplot(g2[2])
check_numbers = check_panel(ax_e, pd.read_csv(sm.input.check, index_col=0))
ax_f, ax_g = fig.add_subplot(g2[3]), fig.add_subplot(g2[4])
scale_numbers = scale_panels(ax_f, ax_g, m)
letters += [(ax_c, "C"), (ax_d, "D"), (ax_e, "E"), (ax_f, "F"), (ax_g, "G")]
# one legend for C to E above them, with the counts of each group
x0, x1 = ax_c.get_position().x0, ax_e.get_position().x1
fig.legend(handles=[plt.Line2D([], [], marker="o", lw=0, ms=3, color="#2f6f9e", label=f"kept ({brd_numbers['n_kept']})"),
                    plt.Line2D([], [], marker="o", lw=0, ms=3, color="#b5b5b5",
                               label=f"removed by the predictive check ({brd_numbers['n_removed_by_check']})"),
                    plt.Line2D([], [], marker="o", lw=0, ms=3, markerfacecolor="white", markeredgecolor="#6e6e6e",
                               markeredgewidth=0.6, label=f"removed by the last filter ({brd_numbers['n_removed_by_filter']})")],
           loc="lower center", ncol=3, frameon=False, fontsize=5.6, handletextpad=0.1, columnspacing=1.0,
           bbox_to_anchor=((x0 + x1) / 2, ax_c.get_position().y1 + 0.028))
for a, letter in letters:
    bb = a.get_position()
    fig.text(max(bb.x0 - 0.075, 0.005), bb.y1 + 0.004, letter, fontsize=10, fontweight="bold", va="bottom")
fc.save(fig, sm.output.pdf, sm.output.png, dpi=400)
plt.close(fig)

# the correspondence with the annotated types, its own figure
fig = plt.figure(figsize=(7.2, 3.9))
G = GridSpec(2, 1, figure=fig, hspace=0.55, left=0.1, right=0.95, top=0.95, bottom=0.11)
letters = [(figures_pbmc.score_blocks(fig, G[0], m, f1, "F1", "viridis", TYPES), "A"),
           (figures_pbmc.score_blocks(fig, G[1], m, sig, "score", "viridis", TYPES), "B")]
for a, letter in letters:
    bb = a.get_position()
    fig.text(max(bb.x0 - 0.085, 0.005), bb.y1 + 0.01, letter, fontsize=10, fontweight="bold", va="bottom")
fc.save(fig, sm.output.scores_pdf, sm.output.scores_png, dpi=400)
plt.close(fig)

labels = graphs.factor_labels(m)
g = scd.pl.make_graph(m, wedged="Cell types", show_signatures=True, top_genes=int(cfg["tree_top_genes"]),
                      factor_annotations=labels, n_cells_label=True,
                      show_confidences=bool(cfg["tree_show_stability"]))
graphs.render_pdf(g, sm.output.tree)

obs = m.adata.obs
model = os.path.realpath(fc.model_dir(sm.input.fitted))
numbers = dict(model=os.path.basename(model), n_cells=int(m.adata.n_obs), n_genes=int(m.adata.n_vars),
               layer_sizes=[len(f) for f in m.factor_lists], brd=brd_numbers, predictive_check=check_numbers,
               scales=scale_numbers, composition={})
for k in figures_pbmc.shown_layers(m):
    col = m.layer_names[k]
    ct = pd.crosstab(obs[col].astype(str), obs["cell_type"])
    numbers["composition"][col] = {f: {t: round(v, 2) for t, v in (r / r.sum()).sort_values(ascending=False).items()
                                       if v >= 0.1} | {"n": int(r.sum())} for f, r in ct.iterrows()}
scores = dict(best_f1_per_type={m.layer_names[k]: dict(zip(TYPES, np.round(np.nanmax(f1[k], axis=1), 2).tolist()))
                                for k in figures_pbmc.shown_layers(m)},
              best_signature_score_per_type={
                  m.layer_names[k]: dict(zip(TYPES, np.round(np.nanmax(sig[k], axis=1), 2).tolist()))
                  for k in figures_pbmc.shown_layers(m)})
fc.write_json(dict(model=os.path.basename(model), **scores), sm.output.scores_numbers)
numbers["signature_stability"] = signature_stability(m)
fc.write_json(numbers, sm.output.numbers)
fc.write_json(graphs.tree_numbers(m, model=model, annotations=labels), sm.output.tree_numbers)
print("wrote", sm.output.pdf)
