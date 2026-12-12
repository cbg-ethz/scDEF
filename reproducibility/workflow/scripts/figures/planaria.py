"""Figure 4 (fig3_planaria) and the planaria tree (supp_planaria_tree).

Figure: A UMAP of the cell weights of the first layers, by cell type (legend grouped by tissue); B hierarchy with nodes
split by cell type; C association (F1) between tissues and the factors of each layer; D hierarchy colored by the scores
of two genes; E the effective number of layer-0 factors of each cell, by differentiation stage; F the position of
neoblasts, progenitors and differentiated cells along the differentiation path of each lineage.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import re  # noqa: E402
import time  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

import scdef as scd  # noqa: E402
from scdef.utils import data_utils  # noqa: E402
from _benchmark import graphs, models  # noqa: E402

cfg = sm.params.cfg
STAGES = list(cfg["stages"])
STAGE_COLORS = dict(zip(STAGES, ["#8c8c8c", "#e0a33a", "#2f6f9e"]))
LINEAGES = list(cfg["lineages"])
# F1 in viridis; the type in A and C at 5.2 pt or more (5 pt at print size)
F1_CMAP = "viridis"
LEGEND_FS = 5.3
fc.apply_batch_style()


def load():
    a = models.read_prepared(sm.input.data)
    m = models.load(fc.model_dir(sm.input.fitted), a, "nobatch")
    obs = m.adata.obs
    for k in ("clusters", "clusters_coarse"):
        obs[k] = pd.Categorical(a.obs.loc[obs.index, k].astype(str), categories=a.obs[k].cat.categories)
        m.adata.uns[f"{k}_colors"] = list(a.uns[f"{k}_colors"])
    cl, coarse = obs["clusters"].astype(str), obs["clusters_coarse"].astype(str)
    # tissue neoblasts ("epidermal neoblasts", "epidermis DVb neoblast") are neoblasts too, not differentiated cells
    stage = np.where((coarse == "stem cells") | cl.str.contains("neoblast"), "neoblast",
                     np.where(cl.str.contains("progenitor"), "progenitor", "differentiated"))
    obs["stage"] = pd.Categorical(stage, STAGES)
    # The paper's script read the confident signatures cached in the AnnData pickled with the model; with the
    # prepared data they are computed again (deterministic: the package's fixed random_seed).
    scd.tl.set_confident_signatures(m)
    return m


def shown_layers(m):
    """All layers but a top layer made of a single root factor, which has no grouping."""
    return list(range(m.n_layers - (1 if len(m.factor_names[-1]) == 1 else 0)))


def colors(m, key):
    return dict(zip(m.adata.obs[key].cat.categories, m.adata.uns[f"{key}_colors"]))


def umap_row(fig, spec, m):
    """Layers 0 to 4 (config umap_layers: layer 4 of the log weights shows its three groups, and panel C goes to layer 4). With ``umap_log`` the UMAPs are of the log cell weights:
    layers 1 and 3 of the negative binomial model put almost all the weight of a cell on one factor (median 0.99 and
    0.95), and the raw weights then draw threads."""
    layers = shown_layers(m)[: int(cfg["umap_layers"])]
    g = GridSpecFromSubplotSpec(1, len(layers), subplot_spec=spec, wspace=0.04)
    scd.tl.umap(m, layers=layers, use_log=bool(cfg.get("umap_log", False)))
    col = colors(m, "clusters")
    v = m.adata.obs["clusters"].astype(str).to_numpy()
    for k in layers:
        ax = fig.add_subplot(g[k])
        fc.scatter(ax, np.asarray(m.adata.obsm[f"X_umap_{m.layer_names[k]}"]), v, col, f"Layer {k}")


def type_legend(fig, spec, m, ncols=4):
    """Cell types grouped by tissue, in the colors of panel A: whole tissue blocks flowed into ``ncols`` columns.
    The neoblast clusters are one entry, colored as their middle cluster."""
    obs = m.adata.obs
    col = colors(m, "clusters")
    tissue_of = obs.groupby("clusters", observed=True)["clusters_coarse"].agg(lambda x: x.astype(str).mode().iloc[0])
    ax = fig.add_subplot(spec)
    ax.axis("off")
    blocks = []
    for t in [t for t in obs["clusters_coarse"].cat.categories if t in set(tissue_of)]:
        types = [c for c in tissue_of.index if tissue_of[c] == t]
        neo = [c for c in types if re.fullmatch(r"neoblast \d+", c)]
        if len(neo) > 2:
            nums = sorted(int(c.split()[-1]) for c in neo)
            mid = f"neoblast {nums[len(nums) // 2]}"
            types = [c for c in types if c not in neo] + [(f"neoblast {nums[0]}–{nums[-1]}", col[mid])]
        blocks.append((t, [(c, col[c]) if isinstance(c, str) else c for c in types]))
    rows = max(max(len(b) + 1 for _, b in blocks), int(np.ceil(sum(len(b) + 1 for _, b in blocks) / ncols)))
    while True:                                   # the fewest rows that fit every block into ncols columns
        cols, used = 1, 0
        for _, b in blocks:
            if used and used + len(b) + 1 > rows:
                cols, used = cols + 1, 0
            used += len(b) + 1
        if cols <= ncols:
            break
        rows += 1
    colof, c, used = [], 0, 0
    for t, b in blocks:
        if used and used + len(b) + 1 > rows:
            c, used = c + 1, 0
        colof.append((c, used)); used += len(b) + 1
    longest = [max(max((len(n) + 3 for _, bb in [blk] for n, _ in bb), default=0), len(blk[0])) for blk in blocks]
    widths = [max([longest[i] for i, (cc, _) in enumerate(colof) if cc == k] or [1]) for k in range(colof[-1][0] + 1)]
    xs = np.concatenate([[0], np.cumsum(widths)[:-1]]) / sum(widths)
    dy = 1.0 / rows
    for (t, b), (c, used) in zip(blocks, colof):
        x = xs[c]
        y = 1.0 - used * dy
        ax.text(x, y, t, fontsize=LEGEND_FS + 0.2, fontweight="bold", va="top", transform=ax.transAxes)
        for i, (c, color) in enumerate(b, start=1):
            yy = y - i * dy
            ax.scatter([x + 0.005], [yy - 0.4 * dy], s=7, color=color, transform=ax.transAxes, clip_on=False, lw=0)
            ax.text(x + 0.014, yy, c, fontsize=LEGEND_FS, va="top", transform=ax.transAxes)


def association_panel(fig, spec, m):
    """F1 score between each tissue and each factor of each layer (hard assignments)."""
    mats, clusters, vals = data_utils.prepare_obs_factor_scores(m, ["clusters_coarse"], data_utils.get_assignment_scores)
    mats, tissues = mats["clusters_coarse"], list(vals["clusters_coarse"])
    layers = shown_layers(m)
    widths = [max(len(m.factor_names[k]) + 1, 7) for k in layers]     # room for the title of a narrow layer
    g = GridSpecFromSubplotSpec(1, len(layers), subplot_spec=spec, width_ratios=widths, wspace=0.06)
    out = {}
    for k in layers:
        M = np.asarray(mats[k])
        names = list(m.factor_names[k])
        order = sorted(range(len(names)), key=lambda j: (int(np.argmax(M[:, j])), -float(M[:, j].max())))
        ax = fig.add_subplot(g[k])
        im = ax.imshow(M[:, order], cmap=F1_CMAP, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(order)), [names[j].split("_")[-1] for j in order], fontsize=5.2, rotation=90)
        ax.set_yticks(range(len(tissues)), tissues if k == 0 else [], fontsize=5.4)
        ax.tick_params(length=0, pad=1)
        ax.set_title(f"Layer {k}", fontsize=6, pad=2)
        out[m.layer_names[k]] = pd.DataFrame(M, index=tissues, columns=names).round(3).to_dict()
    cb = fig.colorbar(im, ax=fig.axes[-len(layers):], fraction=0.015, pad=0.008, ticks=[0, 0.5, 1])
    cb.set_label("F1 score", fontsize=5.6, labelpad=1)
    cb.ax.tick_params(labelsize=5.4, length=1.5)
    cb.outline.set_linewidth(0.4)
    return out


def effective_panel(ax, m):
    """Effective number of layer-0 factors of each cell (inverse of the sum of the squared fractions of its layer-0
    weights, as in the cell-weights supplementary figure), by differentiation stage.

    Rather than the finest confidently assigned layer: in this model layers 1, 3 and 4 are nearly one-hot for
    every cell, such that rule measured how concentrated each layer is rather than the cells. The stages are also
    compared within quantiles of the total counts of the cells (numbers only, for the text)."""
    obs = m.adata.obs
    z0 = np.asarray(m.adata.obsm[f"X_{m.layer_names[0]}"], float)
    share = z0 / z0.sum(1, keepdims=True)
    eff = 1.0 / (share ** 2).sum(1)
    X = m.adata.layers["counts"] if "counts" in m.adata.layers else m.adata.X
    depth = np.asarray(X.sum(1)).ravel()
    stage = obs["stage"].astype(str).to_numpy()
    nums = dict(n_factors=int(z0.shape[1]), by_stage={}, by_quantile=[])
    rng = np.random.default_rng(0)
    for r, s in enumerate(STAGES):
        v = eff[stage == s]
        nums["by_stage"][s] = dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.quantile(v, 0.25)),
                                   q75=float(np.quantile(v, 0.75)), median_counts=float(np.median(depth[stage == s])))
        col = STAGE_COLORS[s]
        # every box with its cells: up to dots_per_group cells drawn at random
        k = rng.choice(len(v), min(len(v), int(cfg["dots_per_group"])), replace=False)
        ax.scatter(v[k], r + (rng.random(len(k)) - 0.5) * 0.5, s=0.5, color=col, alpha=0.45, lw=0, rasterized=True,
                   zorder=1)
        ax.boxplot(v, positions=[r], widths=0.6, vert=False, patch_artist=True, manage_ticks=False,
                   showfliers=False, zorder=2,
                   boxprops=dict(facecolor="none", edgecolor="0.15", lw=0.6),
                   medianprops=dict(color="0.1", lw=0.9), whiskerprops=dict(color="0.15", lw=0.6),
                   capprops=dict(color="0.15", lw=0.6))
    q = pd.qcut(depth, int(cfg["depth_quantiles"]), labels=False)
    for k in range(int(cfg["depth_quantiles"])):
        d = depth[q == k]
        row = dict(counts=[float(d.min()), float(d.max())])
        for s in STAGES:
            v = eff[(q == k) & (stage == s)]
            row[s] = dict(n=int(len(v)), median=float(np.median(v)) if len(v) else None)
        nums["by_quantile"].append(row)
    ax.set_yticks(range(len(STAGES)), STAGES, fontsize=5.6)
    ax.set_ylim(len(STAGES) - 0.4, -0.6)
    ax.set_xlim(1, z0.shape[1])
    ax.set_xticks([1, 10, 20, 30, z0.shape[1]])
    ax.set_xlabel("Effective number of L0 factors", fontsize=5.8, labelpad=1)
    ax.tick_params(axis="x", labelsize=5.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return nums


def lineage_paths(m):
    """For each lineage, the differentiation path to the layer-0 factor with most of its differentiated cells
    (highest path weight product), and the position of every neoblast and of the progenitors and differentiated cells
    of that tissue along it: the mean normalized weight of the cell on the path's factors below the single root
    (scd.tl.score_paths; the root is left out, as every cell gives it the same weight)."""
    scd.tl.build_differentiation_paths(m)
    scd.tl.score_paths(m, paths_key="differentiation_paths")
    obs = m.adata.obs
    paths = list(m.adata.uns["differentiation_paths"]["paths"])
    pos = m.adata.obsm["differentiation_paths_positions"]
    coarse = obs["clusters_coarse"].astype(str).to_numpy()
    stage = obs["stage"].astype(str).to_numpy()
    l0 = obs["L0"].astype(str).to_numpy()
    out = {}
    for t in LINEAGES:
        leaf = pd.Series(l0[(coarse == t) & (stage == "differentiated")]).value_counts()
        if leaf.empty:
            continue
        leaf = leaf.index[0]
        cand = [(i, p) for i, p in enumerate(paths) if p["nodes"][-1] == leaf]
        if not cand:
            continue
        i, p = max(cand, key=lambda ip: ip[1].get("path_weight_product", 0.0))
        sel = (coarse == t) | (stage == "neoblast")
        ok = [s for s in STAGES if (sel & (stage == s)).sum() >= int(cfg["min_stage_cells"])]
        vals = {s: pos[sel & (stage == s), i] for s in ok}
        out[t] = dict(path=list(p["nodes"]), median_position={s: float(np.nanmedian(v)) for s, v in vals.items()},
                      quartiles={s: [float(np.nanquantile(v, 0.25)), float(np.nanquantile(v, 0.75))]
                                 for s, v in vals.items()},
                      frac_below_0_1={s: float(np.mean(v < 0.1)) for s, v in vals.items()},
                      n_cells={s: int((sel & (stage == s)).sum()) for s in STAGES}, values=vals)
    return out


def lineage_panel(ax, lin):
    """Every cell (up to dots_per_group of each stage and lineage, drawn at random), with the median of all cells as a
    black line."""
    rows = [t for t in LINEAGES if t in lin]
    rng = np.random.default_rng(0)
    off = dict(zip(STAGES, (-0.27, 0.0, 0.27)))
    for r, t in enumerate(rows):
        for s, v in lin[t]["values"].items():
            v = v[np.isfinite(v)]
            k = rng.choice(len(v), min(len(v), int(cfg["dots_per_group"])), replace=False)
            y0 = r + off[s]
            ax.scatter(v[k], y0 + (rng.random(len(k)) - 0.5) * 0.2, s=0.35, color=STAGE_COLORS[s], alpha=0.5, lw=0,
                       rasterized=True, zorder=1)
            ax.plot([np.median(v)] * 2, [y0 - 0.12, y0 + 0.12], color="0.1", lw=0.8, zorder=2)
    ax.set_yticks(range(len(rows)), rows, fontsize=5.6)
    ax.set_ylim(len(rows) - 0.55, -0.55)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Mean normalized weight on the path", fontsize=5.8, labelpad=1)
    ax.tick_params(axis="x", labelsize=5.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    h = [plt.Line2D([], [], marker="o", ls="", ms=3.5, mfc=STAGE_COLORS[s], mec="none") for s in STAGES]
    ax.legend(h, STAGES, fontsize=5.6, frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              handletextpad=0.1, columnspacing=0.5, borderaxespad=0.2)


def step(name, t0=[None]):
    now = time.time()
    if t0[0] is not None:
        print(f"  {name}: {now - t0[0]:.0f} s since the last step", flush=True)
    t0[0] = now


def gene_score_colorbar(fig, spec):
    """The color bar of the gene trees of D: the score of the gene in each factor relative to the factor's top gene,
    in the gene colormap that make_graph(gene_score=...) uses."""
    import matplotlib
    holder = fig.add_subplot(spec)
    holder.axis("off")
    cax = holder.inset_axes([0.2, 0.25, 0.6, 0.75])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=scd.pl.GENE_CMAP),
                      cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_label("Normalized gene score", fontsize=5.6, labelpad=1)
    cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)


def figure(m):
    """7.2 x 6.4 in: A the UMAPs, with the legend of
    the cell types beside B in the second row; C across the page width, such that the factor numbers of every layer
    can be read; D, E and F in the last row."""
    step("start")
    fig = plt.figure(figsize=(7.2, 6.4))
    G = GridSpec(6, 1, figure=fig, height_ratios=[1.25, 1.45, 0.06, 1.4, 0.12, 1.3], hspace=0.17, left=0.012,
                 right=0.988, top=0.973, bottom=0.063)   # rows 2 and 4: spacers (the letter of C, the numbers of C)
    letters = []
    gA = GridSpecFromSubplotSpec(1, 2, subplot_spec=G[0], width_ratios=[0.05, 1], wspace=0)
    umap_row(fig, gA[1], m)
    letters.append((gA[1], "A"))
    step("umap (A)")
    gR1 = GridSpecFromSubplotSpec(1, 3, subplot_spec=G[1], width_ratios=[0.05, 4.9, 1.75], wspace=0.0)
    type_legend(fig, gR1[1], m)
    ax = fig.add_subplot(gR1[2])
    graphs.render_into(ax, graphs.radial(scd.pl.make_graph(m, hierarchy=scd.tl.get_hierarchy(m, simplified=True),
                                                           wedged="clusters", show_signatures=False, n_cells=True,
                                                           show_label=False), m), "4,4")
    letters.append((gR1[2], "B"))
    step("radial tree (B)")
    numbers = dict(layer_sizes=[len(f) for f in m.factor_lists])
    gC = GridSpecFromSubplotSpec(1, 3, subplot_spec=G[3], width_ratios=[0.62, 6.23, 0.35], wspace=0)
    numbers["association_f1"] = association_panel(fig, gC[1], m)
    letters.append((gC[1], "C"))
    step("association (C)")
    gR3 = GridSpecFromSubplotSpec(1, 3, subplot_spec=G[5], width_ratios=[1.05, 0.95, 1.2], wspace=0.42)
    gD = GridSpecFromSubplotSpec(2, 2, subplot_spec=gR3[0], height_ratios=[1, 0.16], hspace=0.12, wspace=0.05)
    for i, gene in enumerate(cfg["gene_trees"]):
        ax = fig.add_subplot(gD[0, i])
        graphs.render_into(ax, graphs.radial_tree(m, gene_score=gene), "4,4", anchor="S")
        ax.set_title(gene, fontsize=6, pad=1, style="italic")
    gene_score_colorbar(fig, gD[1, :])
    letters.append((gR3[0], "D"))
    step("gene trees (D)")
    ax = fig.add_subplot(gR3[1])
    numbers["effective_factors_by_stage"] = effective_panel(ax, m)
    letters.append((gR3[1], "E"))
    step("effective factors (E)")
    ax = fig.add_subplot(gR3[2])
    lin = lineage_paths(m)
    lineage_panel(ax, lin)
    numbers["lineage_paths"] = {t: {k: v for k, v in d.items() if k != "values"} for t, d in lin.items()}
    letters.append((gR3[2], "F"))
    step("paths (F)")
    for spec, letter in letters:
        bb = spec.get_position(fig)
        dx = {"A": 0.035, "B": 0.0, "C": 0.075, "D": 0.0, "E": 0.11, "F": 0.09}[letter]
        fig.text(max(bb.x0 - dx, 0.002), bb.y1 + 0.006, letter, fontsize=10, fontweight="bold", va="bottom")
    fc.save(fig, sm.output.pdf, sm.output.png, dpi=400)
    plt.close(fig)
    return numbers


m = load()
fc.check_genes(m, cfg["gene_trees"], "figures.planaria.gene_trees")
numbers = figure(m)
fc.write_json(numbers, sm.output.numbers)
g = scd.pl.make_graph(m, wedged="clusters_coarse", show_signatures=True, top_genes=int(cfg["tree_top_genes"]),
                      n_cells_label=True)
graphs.render_pdf(g, sm.output.tree)
fc.write_json(graphs.tree_numbers(m, model=os.path.realpath(fc.model_dir(sm.input.fitted))), sm.output.tree_numbers)
print("wrote", sm.output.pdf, sm.output.tree)
