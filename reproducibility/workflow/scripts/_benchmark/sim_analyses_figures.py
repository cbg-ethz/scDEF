"""The figures of the simulation-side analyses, each returning (figure, numbers behind it):

- supp_sims_programme_example, supp_readouts, supp_ablation, supp_ablation_real;
- supp_extra_baselines;
- kappa_grid;
- brd_grid, structure_grid, the prior shape (supp_prior_shape).

The paper's figures were drawn with two sets of rcParams: the factor-evaluation family (``_benchmark.style.RC``) and the
grids (``RC_GRIDS``; the hyperparameter grids with 6.5 pt titles). They are kept apart so that each figure renders as in
the paper. Box plots and panel letters are
``_benchmark.style``'s.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import style  # noqa: E402

COLORS = dict(style.METHOD_COLORS)
PRECISION_LABEL = style.PRECISION_LABEL
ABLATION_COLOR = "0.45"
RC_GRIDS = {"font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.titlesize": 7,
            "axes.linewidth": 0.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
RC_HYPER = dict(RC_GRIDS, **{"axes.titlesize": 6.5})
PROGS = [("branchA", "Top\nbranch"), ("branchB", "Middle\ngroup"), ("substate", "Finest\ngroup"), ("cross", "Shared")]
SIMS = (("Low", "Low similarity"), ("High", "High similarity"))


def _rc(rc):
    """Each figure starts from Matplotlib's defaults (the rc file), as the paper's scripts did in a fresh process."""
    matplotlib.rc_file_defaults()
    plt.rcParams.update(rc)


def _box(ax, values, pos, name, width=0.6, hatch=None):
    style.box(ax, values, pos, COLORS[name], width=width, hatch=hatch)


def _vals(s):
    return [float(x) for x in s]


def _patch(name, label, hatch=None):
    if hatch:
        return matplotlib.patches.Patch(facecolor="white", edgecolor=COLORS[name], hatch=hatch, lw=0.7, label=label)
    return matplotlib.patches.Patch(facecolor=matplotlib.colors.to_rgba(COLORS[name], 0.45), edgecolor=COLORS[name],
                                    lw=0.7, label=label)


ACTIVITY_METHODS = [("scDEF", "scDEF (share)"), ("NMF", "NMF"), ("scHPF", "scHPF"), ("f-scLVM", "fscLVM"),
                    ("Leiden", "PCA")]
# the factor models alone: a Leiden cluster's cell score is its membership, 0 or 1, which tells whether the cells of a
# program form a cluster rather than how closely a score follows the program's graded activity
FACTOR_MODELS = [mk for mk in ACTIVITY_METHODS if mk[0] != "Leiden"]


def _activity_axes(fig, cells, sim, ylim=(-0.75, 1.0), methods=ACTIVITY_METHODS):
    """One axis per similarity, in the gridspec cells given: for each program and method, the Spearman correlation
    between the true activity of the program and the cell scores of the component that best matches it by genes.
    Panel D of supp_sims_programme_example. Returns the axes and the numbers."""
    w = 0.8 / len(methods)
    numbers, axes = {}, []
    for c, (simk, title) in enumerate(SIMS):
        ax = fig.add_subplot(cells[c])
        numbers[simk] = {}
        for i, (p, _) in enumerate(PROGS):
            numbers[simk][p] = {}
            for j, (m, key) in enumerate(methods):
                v = sim[(sim.method == key) & (sim.similarity == simk) & (sim.program == p)].cell_spearman
                _box(ax, v, i - 0.4 + w * (j + 0.5), m, width=w * 0.8)
                numbers[simk][p][key] = _vals(v)
        ax.axhline(0, color="0.7", lw=0.5, ls="--", zorder=0)
        ax.set_xticks(range(len(PROGS)))
        ax.set_xticklabels([lab for _, lab in PROGS])
        ax.set_ylim(*ylim)
        ax.set_title(title)
        if c == 0:
            ax.set_ylabel("Correlation with the\ntrue activity in cells")
        else:
            ax.set_yticklabels([])
        axes.append(ax)
    return axes, numbers


def _activity_legend(fig, y, methods=ACTIVITY_METHODS):
    fig.legend(handles=[_patch(m, "Leiden + Wilcoxon" if m == "Leiden" else m) for m, _ in methods],
               loc="center", ncol=len(methods), frameon=False, fontsize=6, bbox_to_anchor=(0.5, y))


# =========================================================================== supp_readouts
READOUT_METHODS = [("scDEF", "scDEF (weights)", "scDEF (share)"), ("NMF", "NMF", "NMF (share)"),
                   ("f-scLVM", "fscLVM", "fscLVM (share)")]
OWN_HATCH = "//////"


def supp_readouts(sim):
    """The simulated programmes recovered by scDEF, NMF and f-scLVM with the genes of each factor ranked by the
    factor's own gene scores (hatched) and by the factor's fraction of each gene's total score (filled)."""
    _rc(style.RC)
    fig = plt.figure(figsize=(7.2, 2.8))
    gs = fig.add_gridspec(1, 1, left=0.08, right=0.99, top=0.85, bottom=0.24)
    numbers = {}
    ax = fig.add_subplot(gs[0, 0])
    xt, xl = [], []
    w = 0.8 / (2 * len(READOUT_METHODS))
    for i, (sim_, _) in enumerate(SIMS):
        numbers[sim_] = {}
        for j, (p, pl) in enumerate(PROGS):
            x = i * 4.6 + j
            numbers[sim_][p] = {}
            for k, (m, own, frac) in enumerate(READOUT_METHODS):
                for r, (key, h) in enumerate(((own, OWN_HATCH), (frac, None))):
                    v = sim[(sim.method == key) & (sim.similarity == sim_) & (sim.program == p)].gene_precision
                    _box(ax, v, x - 0.4 + w * (2 * k + r + 0.5), m, width=w * 0.85, hatch=h)
                    numbers[sim_][p][key] = _vals(v)
            xt.append(x)
            xl.append(pl)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=5.5)
    ax.text(1.5, 1.0, "Low similarity", ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=6)
    ax.text(6.1, 1.0, "High similarity", ha="center", va="bottom", transform=ax.get_xaxis_transform(), fontsize=6)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel(style.PRECISION_LABEL)
    handles = [_patch(m, m) for m, _, _ in READOUT_METHODS]
    handles += [matplotlib.patches.Patch(facecolor="white", edgecolor="0.3", hatch=OWN_HATCH, lw=0.7,
                                         label="Own gene scores"),
                matplotlib.patches.Patch(facecolor="0.8", edgecolor="0.3", lw=0.7, label="Fraction among the factors")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.005))
    return fig, numbers


# =========================================================================== supp_ablation, supp_ablation_real
ABL = [("full", "Full model"), ("no_hierarchy", "No hierarchy"), ("no_brd", "No BRD"), ("no_ard", "No ARD"),
       ("no_brd_ard", "No BRD or ARD"), ("poisson", "Poisson")]
# the variants the ablation figures show: not the ARD ablations, which are still fitted and scored (the ARD is there to
# keep the BRD from being confounded by factor scale)
ABL_FIG = [a for a in ABL if a[0] in ("full", "no_hierarchy", "no_brd", "poisson")]


def _ablation_boxes(ax, get, colors, labels=False, store=None):
    for i, (v, _) in enumerate(ABL_FIG):
        vals = get(v)
        style.box(ax, vals, i, colors["scDEF" if v == "full" else "ablation"], width=0.62)
        if store is not None:
            store[v] = _vals(vals)
    ax.set_xticks(range(len(ABL_FIG)))
    ax.set_xticklabels([lab for _, lab in ABL_FIG] if labels else [], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(ABL_FIG) - 0.4)


def supp_ablation(P, F):
    """The full model against the model without its hierarchy, BRD, ARD, or BRD and ARD, on the ten programme
    simulations. Full model in scDEF green, ablations in grey. The PBMC panels are supp_ablation_real."""
    _rc(style.RC)
    colors = dict(COLORS, ablation=ABLATION_COLOR)
    numbers = dict(A={}, B={}, C={}, D={})
    fig = plt.figure(figsize=(7.2, 6.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.5, left=0.08, right=0.99, top=0.94,
                             bottom=0.1)
    progs = [("branchA", "Top branch"), ("branchB", "Middle group"), ("substate", "Finest group"), ("cross", "Shared")]
    gA = outer[0].subgridspec(2, 4, wspace=0.12, hspace=0.12)
    for r, (simk, rl) in enumerate(SIMS):
        numbers["A"][simk] = {}
        for c, (p, title) in enumerate(progs):
            ax = fig.add_subplot(gA[r, c])
            q = P[(P.similarity == simk) & (P.program == p)]
            numbers["A"][simk][p] = {}
            _ablation_boxes(ax, lambda v: q[q.variant == v].gene_precision, colors, labels=(r == 1),
                            store=numbers["A"][simk][p])
            ax.set_ylim(-0.03, 1.03)
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"{rl}\n{PRECISION_LABEL}")
            else:
                ax.set_yticklabels([])
            if r == 0 and c == 0:
                style.letter(fig, ax, "A")
    gRow = outer[1].subgridspec(1, 3, wspace=0.3, width_ratios=[3, 3, 1.15])
    gB, gC = gRow[0].subgridspec(1, 3, wspace=0.12), gRow[1].subgridspec(1, 3, wspace=0.12)
    for c, (lvl, title) in enumerate((("GroupC", "Eight groups"), ("GroupB", "Four groups"), ("GroupA", "Two groups"))):
        ax = fig.add_subplot(gB[c])
        numbers["B"][lvl] = {}
        _ablation_boxes(ax, lambda v: F[F.variant == v][f"ari_{lvl}"], colors, labels=True, store=numbers["B"][lvl])
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(title)
        if c == 0:
            ax.set_ylabel("ARI of the best layer")
            style.letter(fig, ax, "B")
        else:
            ax.set_yticklabels([])
    # C: every layer-0 factor, and those that match a simulated group or programme or nothing (SA.matched_layer0)
    top = max(F.n_l0.max(), 1)
    for c, (col, title) in enumerate((("n_l0", "All"), ("n_l0_matched", "Matched"), ("n_l0_unmatched", "Unmatched"))):
        ax = fig.add_subplot(gC[c])
        numbers["C"][col] = {}
        _ablation_boxes(ax, lambda v: F[F.variant == v][col], colors, labels=True, store=numbers["C"][col])
        ax.set_ylim(-0.03 * top, 1.05 * top)
        ax.set_title(title)
        if c == 0:
            ax.set_ylabel("L0 factors")
            style.letter(fig, ax, "C")
        else:
            ax.set_yticklabels([])
    ax = fig.add_subplot(gRow[2])
    _ablation_boxes(ax, lambda v: F[F.variant == v].top50_weight_share, colors, labels=True, store=numbers["D"])
    ax.set_ylabel("Weight in the top 50 genes")
    ax.set_ylim(0, 1)
    style.letter(fig, ax, "D")
    return fig, numbers


def supp_ablation_real(RF):
    """The full model against the model without its hierarchy or without BRD, on the training cells of split 0 of the
    3k and interferon PBMCs, in the order the text cites them: (A)
    the number of layer-0 factors, (B) the weight in the top 50 genes and (C) the log-likelihood per count of the
    training cells."""
    _rc(style.RC)
    colors = dict(COLORS, ablation=ABLATION_COLOR)
    RF = RF.copy()
    RF["n_l0"] = RF.sizes.str.split("-").str[0].astype(int)
    numbers = dict(A={}, B={}, C={})
    MK = (("pbmcs3k", "o", "3k\nPBMCs"), ("pbmcsifn", "s", "Interferon\nPBMCs"))
    fig = plt.figure(figsize=(7.2, 2.6))
    outer = fig.add_gridspec(1, 3, wspace=0.5, left=0.08, right=0.98, top=0.82, bottom=0.29)
    cols = [outer[c].subgridspec(1, 2, wspace=0.6) for c in range(3)]
    slots = [(cols[0][0], cols[0][1], "n_l0", "L0 factors", "A", (0, None)),
             (cols[1][0], cols[1][1], "top50_weight_share", "Weight in the\ntop 50 genes", "B", (0, None)),
             (cols[2][0], cols[2][1], "loglik_per_count", "Log-likelihood\nper count", "C", None)]
    for s0, s1, col, ylab, L, ylim in slots:
        for c, (data, mk, title) in enumerate(MK):
            ax = fig.add_subplot((s0, s1)[c])
            q = RF[RF.data == data].set_index("variant")[col]
            numbers[L][data] = {}
            for i, (v, _) in enumerate(ABL_FIG):
                if v in q:
                    cc = colors["scDEF"] if v == "full" else colors["ablation"]
                    ax.plot(i, q[v], mk, ms=4, mfc=matplotlib.colors.to_rgba(cc, 0.45), mec=cc, mew=0.7)
                    numbers[L][data][v] = float(q[v])
            ax.set_xticks(range(len(ABL_FIG)))
            ax.set_xticklabels([lab for _, lab in ABL_FIG], rotation=45, ha="right", rotation_mode="anchor")
            ax.set_xlim(-0.6, len(ABL_FIG) - 0.4)
            if ylim is not None:
                ax.set_ylim(bottom=ylim[0])
            ax.set_title(title)
            if c == 0:
                ax.set_ylabel(ylab)
                style.letter(fig, ax, L, dx=0.07)
    return fig, numbers


# =========================================================================== supp_extra_baselines
PINK, BLUE, GREEN = COLORS["PCA"], COLORS["NMF"], COLORS["scDEF"]
POINTS = [("PCA", "PCA", PINK, "o"), ("PCA_drop5", "PCA (no PCs 1–5)", PINK, "^"),
          ("PCA_drop10", "PCA (no PCs 1–10)", PINK, "s"),
          ("NMF", "NMF", BLUE, "o"), ("NMF_sparse_0.0001", "NMF ($\\alpha=10^{-4}$)", BLUE, "^"),
          ("NMF_sparse_0.001", "NMF ($\\alpha=10^{-3}$)", BLUE, "s"),
          ("NMF_sparse_0.01", "NMF ($\\alpha=10^{-2}$)", BLUE, "D")]
EXTRA_ROWS = [("NMF_sparse_0", "NMF"), ("NMF_sparse_0.0001", "$\\alpha=10^{-4}$"),
              ("NMF_sparse_0.001", "$\\alpha=10^{-3}$"), ("NMF_sparse_0.01", "$\\alpha=10^{-2}$")]


def extra_knn_means(knn_all, knn_extra):
    """Means over the replicates of four distinct batches of the mixing of the shared groups and the separation of the
    batch-specific groups (rules bench_sim_batch_knn, analysis_extra_batch_knn; BRAS and isolated labels); scDEF is the model
    with batch annotations (as Supplementary Figure sims_batch_groups A)."""
    d = pd.concat([knn_all, knn_extra])
    d["similarity"] = d["id"].map(lambda s: "Low" if "fs2.0" in s else "High")
    m = d.groupby(["similarity", "method"])[["shared", "specific"]].mean()
    keys = [k for k, *_ in POINTS] + ["scDEF"]
    return {sim: {k: (float(m.loc[(sim, k), "shared"]), float(m.loc[(sim, k), "specific"])) for k in keys}
            for sim in ("Low", "High")}


def supp_extra_baselines(knn_all, knn_extra, programs_extra, programs):
    """(A) the mixing of the shared groups (BRAS) and the separation of the batch-specific groups (isolated labels) on
    four distinct batches, one box per setting, at low and high similarity (benchmark_figures.metric_box_row); (B) the programme genes recovered by NMF without and
    with the L1 penalty, and by scDEF (share readout)."""
    from .benchmark_figures import metric_box_row
    _rc(style.RC)
    gm = extra_knn_means(knn_all, knn_extra)
    d = pd.concat([knn_all, knn_extra])
    fig = plt.figure(figsize=(7.2, 5.0))
    G = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.95, left=0.07, right=0.99, top=0.94, bottom=0.11)
    rows = [("scDEF", "scDEF", GREEN, "o")] + POINTS   # labelled "scDEF"
    nums_a = []
    axs = metric_box_row(fig, G[0], d, rows, nums_a)   # as Supplementary Figure sims_batch_groups A
    style.letter(fig, axs[0], "A", dx=0.055)
    gs = G[1].subgridspec(1, 3, width_ratios=[0.02, 1.25, 0.9], wspace=0.0)
    ax = fig.add_subplot(gs[1])
    numbers_c = {}
    for i, (k, _) in enumerate(EXTRA_ROWS):
        v = programs_extra[programs_extra.method == k].gene_precision
        _box(ax, v, i, "NMF", width=0.6)
        numbers_c[k] = _vals(v)
    v = programs[programs.method == "scDEF (share)"].gene_precision
    _box(ax, v, len(EXTRA_ROWS), "scDEF", width=0.6)
    numbers_c["scDEF (share)"] = _vals(v)
    ax.set_xticks(range(len(EXTRA_ROWS) + 1))
    ax.set_xticklabels(["NMF"] + [lab for _, lab in EXTRA_ROWS[1:]] + ["scDEF"], rotation=30, ha="right",
                       rotation_mode="anchor")
    ax.set_xlim(-0.6, len(EXTRA_ROWS) + 0.6)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel(PRECISION_LABEL)
    ax.set_title("Simulated programs")
    style.letter(fig, ax, "B", dx=0.055)
    return fig, dict(shared_specific=gm, shared_specific_rows=nums_a, programme_gene_precision=numbers_c)


# =========================================================================== the sensitivity grids
# Four figures (BRD prior, kappa, layers and L0 factors, prior shape) with the same measures in the same order:
# factors per layer, ARI to each true level at its best layer, signature AUPRC there, cell-type ARI and cell-type ASW
# at L0 (in separate panels), groups kept at L0; the kappa grid adds batch ASW at L0, which its text cites, and the BRD
# grid the fraction of the gene weights of an L0 factor in its top 50 genes. Bounded measures are shown on
# their full range (ARI, AUPRC, the weight fraction 0 to 1; silhouette widths -1 to 1, the range beyond the values
# compressed behind breaks, as in the benchmark figures).
LEVELS = (("GroupC", "0.1", "8 groups"), ("GroupB", "0.45", "4 groups"), ("GroupA", "0.7", "2 groups"))
LAYER_MARK, LAYER_GREY = "os^Dv<", ["0.1", "0.3", "0.45", "0.6", "0.72", "0.82"]
MEASURES = ["sizes", "ari", "auprc", "ct_ari", "ct_asw", "groups"]
ROW_LABELS = {"sizes": "Factors per layer", "ari": "Best-layer ARI", "auprc": "Best-layer\nsignature AUPRC",
              "ct_ari": "L0 cell-type ARI", "ct_asw": "L0 cell-type ASW", "groups": "L0 groups kept\n(of 4)",
              "batch_asw": "L0 batch ASW", "top50": "L0 weight in the\ntop 50 genes"}
WIDE_TITLES = {"sizes": "Factors per layer", "ari": "Best-layer ARI", "auprc": "Best-layer\nsignature AUPRC",
               "ct_ari": "L0 cell-type\nARI", "ct_asw": "L0 cell-type\nASW", "groups": "L0 groups kept\n(of 4)",
               "batch_asw": "L0 batch\nASW", "top50": "L0 weight in the\ntop 50 genes"}
LEGEND_MEASURES = ("sizes", "ari", "groups")
BRD_MEASURES = ["sizes", "ari", "auprc", "ct_ari", "top50"]          # Supplementary Figure brd_simulation A to E
KAPPA_MEASURES = ["sizes", "ct_ari", "groups", "batch_asw"]           # Supplementary Figure kappa_n_layers A to D
# the wide sweep figures: 3.85 in, with room for the panel letters above the column titles and the axes at
# top 0.89 and bottom 0.29 of 3.7 in
WIDE_H = 3.85
WIDE_TOP, WIDE_BOTTOM = 0.89 * 3.7 / WIDE_H, 0.29 * 3.7 / WIDE_H
CELL_ASW_WINDOW = (-0.1, 1.0)      # cell-type ASW: it reaches -0.02
BATCH_ASW_WINDOW = (-0.15, 0.15)   # batch ASW from -0.05 to 0.02


def _column(axs, sub, xticks, xlabel, logx, store, default=None, extra=(), measures=None):
    """One column (or, in the wide figures, one row) of a sweep figure: one axis per measure of MEASURES + extra, or
    of ``measures`` when given, against the setting. The means of every measure go to ``store``, drawn or not.
    No dashed lines at the true numbers of groups or at the default setting; ``default`` is accepted for the callers
    and not drawn."""
    from .benchmark_figures import broken_asw_axis

    measures = MEASURES + list(extra) if measures is None else list(measures)
    ax_of = dict(zip(measures, axs))

    def line(ax, d, color, label, key):
        m = d.groupby("setting")["value"].mean()
        store[key] = {f"{s:g}": float(x) for s, x in m.items()}
        if ax is None:
            return
        ax.plot(m.index, m.values, "-", color=color, lw=1.0, label=label)
        ax.plot(d["setting"], d["value"], "o", ms=2.0, color=color, mec="none", alpha=0.7)

    sizes = sub.drop_duplicates(["id", "setting"])
    store["layer_sizes"] = {f"{r['id']} {r['setting']:g}": json.loads(r["layer_sizes"]) for _, r in sizes.iterrows()}
    ax = ax_of["sizes"]
    for _, r in sizes.iterrows():
        ls = json.loads(r["layer_sizes"])[:-1]
        for k, n in enumerate(ls[:6]):
            x = r["setting"] * (1 + 0.07 * (k - 1)) if logx else r["setting"] + 0.12 * (k - 1)
            ax.plot(x, n, LAYER_MARK[k], ms=2.2, mfc="white", mec=LAYER_GREY[k], mew=0.6)
    ax.set_yscale("log", base=2)
    # ticks to 32, or to 128 when a model keeps more (BRD mu at tau = 1e4 keeps all 100 L0 factors)
    top = max(max(json.loads(s)[:-1] or [1]) for s in sizes["layer_sizes"]) if len(sizes) else 1
    ticks = [1, 2, 4, 8, 16, 32] + ([64, 128] if top > 32 else [])
    ax.set_yticks(ticks, [f"{v}" for v in ticks])
    for tl, col, name in LEVELS:
        line(ax_of.get("ari"), sub[(sub["level"] == tl) & (sub["metric"] == "Level recovery")], col, name,
             f"Level recovery {tl}")
        line(ax_of.get("auprc"), sub[(sub["level"] == tl) & (sub["metric"] == "Level signatures AUPRC")], col, name,
             f"Level signatures AUPRC {tl}")
    l0 = sub[sub["level"] == "layer 0"]
    line(ax_of.get("ct_ari"), l0[l0["metric"] == "Cell Type ARI"], "0.15", "cell-type ARI", "Cell Type ARI")
    line(ax_of.get("ct_asw"), l0[l0["metric"] == "Cell Type ASW"], "0.15", "cell-type ASW", "Cell Type ASW")
    line(ax_of.get("groups"), l0[l0["metric"] == "Specific groups kept"], COLORS["scDEF"], "batch-specific",
         "Specific groups kept")
    line(ax_of.get("groups"), l0[l0["metric"] == "Shared groups kept"], COLORS["scDEF light"], "shared",
         "Shared groups kept")
    for k in ("ari", "auprc", "ct_ari"):
        if k in ax_of:
            ax_of[k].set_ylim(-0.03, 1.03)
            ax_of[k].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    if "ct_asw" in ax_of:
        broken_asw_axis(ax_of["ct_asw"], CELL_ASW_WINDOW)
    if "groups" in ax_of:
        ax_of["groups"].set_ylim(-0.2, 4.2)
        ax_of["groups"].set_yticks([0, 1, 2, 3, 4])
    if "batch_asw" in ax_of:
        line(ax_of["batch_asw"], l0[l0["metric"] == "Batch ASW"], COLORS["scDEF"], "batch ASW", "Batch ASW")
        broken_asw_axis(ax_of["batch_asw"], BATCH_ASW_WINDOW)
        ax_of["batch_asw"].axhline(0, color="0.85", lw=0.5, zorder=0)
    if "top50" in ax_of:
        line(ax_of["top50"], l0[l0["metric"] == "Top 50 weight"], "0.15", "top 50 genes", "Top 50 weight")
        ax_of["top50"].set_ylim(-0.03, 1.03)
        ax_of["top50"].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    for a in axs:
        if logx:
            a.set_xscale("log")
        a.set_xticks(xticks, [f"{v:g}" for v in xticks])
        a.minorticks_off()
    axs[-1].set_xlabel(xlabel)


def _layer_legend_handles():
    return [Line2D([], [], ls="none", marker=LAYER_MARK[k], ms=3, mfc="white", mec=LAYER_GREY[k], label=f"L{k}")
            for k in range(6)]


def _grouped_axes(fig, nrow, ngroup, ncol, left, right, top, bottom, hspace, wspace, gap):
    """nrow x (ngroup * ncol) axes in groups of ncol columns: the y axis is shared along a row within a group only
    (no axis sharing across the parameters), the x axis down a column."""
    outer = fig.add_gridspec(1, ngroup, left=left, right=right, top=top, bottom=bottom, wspace=gap)
    axs = np.empty((nrow, ngroup * ncol), dtype=object)
    for g in range(ngroup):
        inner = outer[g].subgridspec(nrow, ncol, hspace=hspace, wspace=wspace)
        for r in range(nrow):
            for c in range(ncol):
                kw = {}
                if c > 0:
                    kw["sharey"] = axs[r, g * ncol]
                if r > 0:
                    kw["sharex"] = axs[0, g * ncol + c]
                ax = fig.add_subplot(inner[r, c], **kw)
                axs[r, g * ncol + c] = ax
                if c > 0:
                    ax.tick_params(labelleft=False)
                if r < nrow - 1:
                    ax.tick_params(labelbottom=False)
    return axs


def _finish_grouped(fig, axs, measures, ncol):
    """Row labels and letters on the left, the legends right of the last column."""
    for r, k in enumerate(measures):
        axs[r, 0].set_ylabel(ROW_LABELS[k])
        fig.text(0.01, axs[r, 0].get_position().y1 + 0.004, "ABCDEFGH"[r], fontsize=10, fontweight="bold",
                 va="bottom")
        if k == "sizes":
            axs[r, -1].legend(handles=_layer_legend_handles(), loc="center left", bbox_to_anchor=(1.03, 0.5),
                              frameon=False, fontsize=6)
        elif k in LEGEND_MEASURES:
            axs[r, -1].legend(loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=6)
    for c in range(axs.shape[1]):
        if c % ncol:
            for r in range(axs.shape[0]):
                axs[r, c].set_ylabel("")


def _finish_wide(fig, axs, row_names, xlabel, measures):
    """Sweep figures laid out across the page width: one row per similarity, one column per measure (A, B, ...),
    the measure as the column title and the legends under the columns; no overall title."""
    nrow, ncol = axs.shape
    for c, k in enumerate(measures):
        bb = axs[0, c].get_position()
        # the letter above the two-line column title
        fig.text(bb.x0 - 0.045, bb.y1 + 0.33 / fig.get_figheight(), "ABCDEFGH"[c], fontsize=10, fontweight="bold",
                 va="bottom")
        axs[0, c].set_title(WIDE_TITLES[k], pad=4)
        for r in range(nrow):
            axs[r, c].set_xlabel("")
            axs[r, c].set_ylabel("")
        axs[-1, c].set_xlabel(xlabel)
    for r, name in enumerate(row_names):
        bb = axs[r, 0].get_position()
        fig.text(0.022, (bb.y0 + bb.y1) / 2, f"{name} group\nsimilarity", rotation=90, ha="center", va="center",
                 fontsize=6.5)
    below = dict(loc="upper center", bbox_to_anchor=(0.5, -0.42), frameon=False, fontsize=5.6, handlelength=1.4)
    for c, k in enumerate(measures):
        if k == "sizes":
            axs[-1, c].legend(handles=_layer_legend_handles(), ncol=2, columnspacing=0.6, **below)
        elif k in LEGEND_MEASURES:
            axs[-1, c].legend(**below)


def kappa_long(df):
    """The kappa table in the form of the hyperparameter grid's (setting, level, metric, value): ARI to each true level
    at its best layer (the maximum over the layers but the root), the signature AUPRC at that layer, and the layer-0
    metrics."""
    rows = []
    for (i, w), g in df.groupby(["id", "hierarchy_weight"], sort=False):
        base = dict(id=i, setting=float(w), similarity=g["similarity"].iloc[0], layer_sizes=g["layer_sizes"].iloc[0])
        for tl, _, _ in LEVELS:
            ari = g[g["metric"] == f"ARI to {tl}"]["value"]
            rows.append(dict(base, level=tl, metric="Level recovery", value=float(ari.max())))
            au = g[g["metric"] == f"Signature AUPRC to {tl}"]["value"]
            if len(au):
                rows.append(dict(base, level=tl, metric="Level signatures AUPRC", value=float(au.iloc[0])))
        for metric in ("Cell Type ARI", "Cell Type ASW", "Batch ASW", "Specific groups kept", "Shared groups kept"):
            v = g[(g["metric"] == metric) & (g["layer"] == 0)]["value"]
            rows.append(dict(base, level="layer 0", metric=metric, value=float(v.iloc[0])))
    return pd.DataFrame(rows)


def _kappa_numbers(df):
    """The numbers of the kappa figure: means over the replicates by multiplier, and the signature AUPRC."""
    numbers = {}
    for sim in ("High", "Low"):
        sub = df[df["similarity"] == sim]
        st = numbers.setdefault(sim, {})
        sizes = sub.drop_duplicates(["id", "hierarchy_weight"])[["id", "hierarchy_weight", "layer_sizes"]]
        st["layer_sizes"] = {f"{r['id']} w{r['hierarchy_weight']:g}": json.loads(r["layer_sizes"])
                             for _, r in sizes.iterrows()}
        for metric in ("Batch ASW", "Cell Type ARI", "Cell Type ASW", "Specific groups kept", "Shared groups kept"):
            d = sub[(sub["metric"] == metric) & (sub["layer"] == 0)]
            st[metric] = {f"{w:g}": float(x) for w, x in d.groupby("hierarchy_weight")["value"].mean().items()}
        for tl, _, _ in LEVELS:
            d = sub[sub["metric"] == f"ARI to {tl}"].groupby(["id", "hierarchy_weight"], as_index=False)["value"].max()
            st[f"ARI to {tl} (best layer)"] = {f"{w:g}": float(x)
                                               for w, x in d.groupby("hierarchy_weight")["value"].mean().items()}
            d = sub[sub["metric"] == f"Signature AUPRC to {tl}"]
            if len(d):
                st[f"Signature AUPRC to {tl} (best layer)"] = {
                    f"{w:g}": float(x) for w, x in d.groupby("hierarchy_weight")["value"].mean().items()}
    return numbers


def kappa_grid(df, weights):
    """Against the multiplier of kappa, for four distinct batches with similar (top) and separated (bottom) groups, the
    measures of the sensitivity grids and batch ASW at L0. Lines are means over the replicates, dots the replicates."""
    _rc(RC_HYPER)
    long = kappa_long(df)
    # only the panels the text cites; the means of the best-layer ARI, the signature AUPRC and the L0 cell-type ASW
    # stay in the numbers
    measures = KAPPA_MEASURES
    has_auprc = "auprc" not in measures or (long["metric"] == "Level signatures AUPRC").any()
    fig, axs = plt.subplots(2, len(measures), figsize=(7.2, WIDE_H), sharey="col", sharex=True)
    fig.subplots_adjust(left=0.085, right=0.995, top=WIDE_TOP, bottom=WIDE_BOTTOM, hspace=0.16, wspace=0.45)
    for j, sim in enumerate(("High", "Low")):
        sub = long[long["similarity"] == sim]
        _column(axs[j, :], sub, weights, "multiplier of $\\kappa$", True, {}, default=1.0, measures=measures)
    # every value ticked, every other one labelled: 0.1 and 0.3 overlap at this width
    for ax in axs[-1, :]:
        ax.set_xticks(weights, [f"{float(v):g}" if i % 2 == 0 else "" for i, v in enumerate(weights)])
    if not has_auprc:
        for ax in axs[:, measures.index("auprc")]:
            ax.text(0.5, 0.5, "not scored", transform=ax.transAxes, ha="center", va="center", color="0.5")
    _finish_wide(fig, axs, ("High", "Low"), "multiplier of $\\kappa$", measures)
    return fig, _kappa_numbers(df)


def _pow10(v):
    """A tick label: 1 and 10 as they are, other powers of ten as 10 to the power."""
    e = int(round(np.log10(v)))
    return f"{v:g}" if e in (0, 1) else f"$10^{{{e}}}$"


DENSE_SCALES = [0.5, 1.0, 2.0]


def _dense_rows(df, dp):
    """The default fits at one fraction of DE genes (all with ``dp=None``) with the scale of the differential
    expression as the setting: the grid dense (scales 0.5 and 1.0) and the default fits of the tau grid (scale 2.0)."""
    d = df[(df["grid"] == "dense") | ((df["grid"] == "tau") & df["default"].astype(bool))]
    d = (d if dp is None else d[np.isclose(d["de_prob"], dp)]).copy()
    d["setting"] = d["id"].map(lambda s: float(s.split("_fs")[1].split("_")[0]))
    return d


def brd_grid(df, grids, de_probs):
    """BRD tau, BRD mu and, when the table has them, BRD mu at tau = 1e4 (grid mu_tau) and the scale of the
    differential expression at the default hyperparameters (grid dense), three columns each, one per fraction of
    differentially expressed genes; the y axes are shared within each parameter only."""
    _rc(RC_HYPER)
    # only the panels the text cites; the means of the L0 cell-type ASW and the groups kept stay in the numbers
    measures = BRD_MEASURES
    groups = [("tau", "$\\tau$", "BRD $\\tau$"), ("mu", "$\\mu$", "BRD $\\mu$")]
    if "mu_tau" in grids and (df["grid"] == "mu_tau").any():
        groups.append(("mu_tau", "$\\mu$", "BRD $\\mu$ ($\\tau = 10^4$)"))
    if "dense" in grids and (df["grid"] == "dense").any():
        groups.append(("dense", "Scale", "DE scale"))
    fig = plt.figure(figsize=(7.2, 6.4))
    axs = _grouped_axes(fig, len(measures), len(groups), 3, left=0.1, right=0.87, top=0.912, bottom=0.081,
                        hspace=0.34, wspace=0.22 if len(groups) > 3 else 0.12, gap=0.3 if len(groups) > 3 else 0.2)
    numbers = {}
    for c, (g, sym, name) in enumerate(groups):
        for j, dp in enumerate(de_probs):
            if g == "dense":
                sub, vals, default = _dense_rows(df, dp), DENSE_SCALES, None
            else:
                sub = df[(df["grid"] == g) & (np.isclose(df["de_prob"], dp))]
                vals = grids[g]["values"]
                default = None if grids[g].get("fixed") else grids[g]["default"]
            ax = axs[:, 3 * c + j]
            _column(ax, sub, vals, sym, True, numbers.setdefault(g, {}).setdefault(f"{dp:g}", {}), default=default,
                    extra=["top50"], measures=measures)
            ax[0].set_title(f"{dp * 100:g}% DE", pad=3)
            if g == "dense":
                ax[-1].set_xticks(vals, [f"{v:g}" for v in vals])
                ax[-1].margins(x=0.25)
                continue
            # every value is ticked and only 1 and the largest value labelled, since the labels overlap at this width
            lab = [_pow10(v) if np.isclose(v, 1) or v == vals[-1] else "" for v in vals]
            ax[-1].set_xticks(vals, lab)
            if lab[0] and lab[-1]:
                ax[-1].margins(x=0.35)           # labels at both ends: keep them off the neighbouring columns
        if g == "dense":
            # the three columns share the y axis: tick the factors per layer to the largest of the group
            top = max(max(json.loads(s)[:-1] or [1]) for s in _dense_rows(df, None)["layer_sizes"])
            ticks = [1, 2, 4, 8, 16, 32] + ([64, 128] if top > 32 else [])
            axs[0, 3 * c].set_yticks(ticks, [f"{v}" for v in ticks])
        x0, x1 = axs[0, 3 * c].get_position().x0, axs[0, 3 * c + 2].get_position().x1
        fig.text((x0 + x1) / 2, 0.9625, name, ha="center", fontsize=7.5)
    _finish_grouped(fig, axs, measures, 3)
    return fig, numbers


def structure_grid(df, grids):
    """The number of layers L (left two columns) and the initial number of L0 factors K_0 (right two), at high and low
    similarity; the y axes are shared within each parameter only, and no titles over the parameters."""
    _rc(RC_HYPER)
    fig = plt.figure(figsize=(7.2, 7.6))
    axs = _grouped_axes(fig, len(MEASURES), 2, 2, left=0.1, right=0.86, top=0.95, bottom=0.07, hspace=0.34,
                        wspace=0.14, gap=0.22)
    numbers = {}
    for c, (g, xlabel, logx) in enumerate([("layers", "$L$", False), ("factors", "$K_0$", True)]):
        # The paper counts the layers below the single top factor (layer sizes 100, 10, 1 are 2 layers), so L is the
        # package's n_layers minus 1: the grid's 3 to 7 (default 6) are drawn as 2 to 6 (5).
        shift = 1 if g == "layers" else 0
        for j, sim in enumerate(("High", "Low")):
            sub = df[(df["grid"] == g) & (df["similarity"] == sim)]
            sub = sub.assign(setting=sub["setting"] - shift)
            ax = axs[:, 2 * c + j]
            _column(ax, sub, [v - shift for v in grids[g]["values"]], xlabel, logx,
                    numbers.setdefault(g, {}).setdefault(sim, {}), default=grids[g]["default"] - shift)
            ax[0].set_title(f"{sim} group similarity", pad=3)
    _finish_grouped(fig, axs, MEASURES, 2)
    return fig, numbers


SHAPE_DEFAULT = 0.1   # the package default of the prior shape (the grid's config default is null: refitted at 0.1)


def shape_grid(df, grids):
    """The shape of the Gamma prior on the weights between layers, at high and low similarity."""
    _rc(RC_HYPER)
    fig, axs = plt.subplots(2, len(MEASURES), figsize=(7.2, WIDE_H), sharey="col", sharex=True)
    fig.subplots_adjust(left=0.085, right=0.995, top=WIDE_TOP, bottom=WIDE_BOTTOM, hspace=0.16, wspace=0.55)
    numbers = {}
    g = "shape"
    for j, sim in enumerate(("High", "Low")):
        sub = df[(df["grid"] == g) & (df["similarity"] == sim)]
        _column(axs[j, :], sub, grids[g]["values"], "prior shape", True,
                numbers.setdefault(g, {}).setdefault(sim, {}),
                default=grids[g]["default"] if grids[g]["default"] is not None else SHAPE_DEFAULT)
    # every value ticked, every other one labelled: 0.01 and 0.03 overlap at this width
    vals = grids[g]["values"]
    for ax in axs[-1, :]:
        ax.set_xticks(vals, [f"{v:g}" if i % 2 == 0 else "" for i, v in enumerate(vals)])
    _finish_wide(fig, axs, ("High", "Low"), "prior shape", MEASURES)
    return fig, numbers

# =========================================================================== the programmes of one data set
PROG_NAMES = {"branchA": "top-branch program", "branchB": "middle-group program", "substate": "finest-group program",
              "cross": "shared program"}
# the finest and middle groups of the simulation numbered as in the tree of Supplementary Figure
# simulation_procedure A (top-level group 1 holds middle groups 1 and 2 and finest groups 1 to 4)
FINE_NUMBER = {"Group1": "1", "Group8": "2", "Group6": "3", "Group7": "4", "Group5": "5", "Group4": "6", "Group2": "7",
               "Group3": "8"}
MID_NUMBER = {"Group1": "1", "Group4": "2", "Group3": "3", "Group2": "4"}


def supp_sims_programme_example(edges, ds, model_dir, scdef_input, input_h5ad, activity, truth, defacs,
                                programmes=None, scatter=True):
    """scd.pl.programmes on the full model of one programme simulation (rule analysis_programme_edges_fit), A: the layer-0 factors that the groups use and the factors that best match the programmes, with the
    hierarchy up to layer 3, the groups numbered and coloured as in the simulation schematic, and below the heatmap
    the true activity of each programme in the same cells; B, a row below A: the true activity of each programme
    against the weight of its best-matching factor in C; C: the Pearson correlation of the gene scores of every
    layer-0 factor with the simulated gene scores of each finest group (the log of the Splatter DE factors of the
    genes that it, its middle group and its top-level group up-regulate, 0 elsewhere) and of each programme (its log fold change on its
    genes, 0 elsewhere).
    The factors keep their names. The layer-0 factors
    that match nothing simulated are marked technical and removed from this model first (SA.drop_unmatched_layer0); programme_edges.csv is
    computed with every factor, so its factor names are translated to those of the model after removal.
    With ``programmes`` (programs_scores.csv), D, a row below C: the Spearman
    correlation with the true activity on every data set and for every method, for the
    factor models only. With ``scatter=False`` the scatter plots of B are left out and the table and the activity are
    B and C."""
    import anndata as ad
    import scdef as scd
    from scdef.plotting.programmes import _drawn_cells
    from . import analyses_factors as af
    from . import models
    from .benchmark_figures import SIM_LEAF_COLORS

    from . import sim_analyses as SA

    _rc(style.RC)
    m = models.load(model_dir, scdef_input)
    technical, renamed = SA.drop_unmatched_layer0(m, json.load(open(truth)), defacs)
    print(f"supp_sims_programme_example: technical layer-0 factors removed: {technical}", flush=True)
    obs = m.adata.obs
    for _, r in obs.groupby(["GroupA", "GroupB", "GroupC"], observed=True).size().reset_index().iterrows():
        n, b = int(FINE_NUMBER[str(r.GroupC)]), int(MID_NUMBER[str(r.GroupB)])
        assert (n + 1) // 2 == b and (b + 1) // 2 == (1 if str(r.GroupA) == "Group1" else 2), "group numbering"
    groups = list("12345678")
    obs["group"] = pd.Categorical(obs["GroupC"].astype(str).map(FINE_NUMBER), categories=groups)
    m.adata.uns["group_colors"] = list(SIM_LEAF_COLORS)
    e = edges[edges.id == ds]
    tr = json.load(open(truth))
    progs = ["branchA", "branchB", "substate", "cross"]
    # B: correlation of the gene scores of every layer-0 factor with each programme's simulated gene scores
    var = np.asarray(m.adata.var_names).astype(str)
    P = af.psi(m, 0)
    names0 = [str(f) for f in m.factor_names[0]]
    refs = []                                   # (label, colour, simulated gene scores)
    de = pd.read_csv(defacs)
    lv = {lvl: {g: d.set_index("gene")["de_factor"] for g, d in de[de.level == lvl].groupby("group")}
          for lvl in ("GroupA", "GroupB", "GroupC")}
    anc = obs.groupby("GroupC", observed=True)[["GroupB", "GroupA"]].first()
    for c in sorted(anc.index.astype(str), key=lambda x: int(FINE_NUMBER[x])):
        score = np.zeros(len(var))
        for lvl, g in (("GroupC", c), ("GroupB", anc.loc[c, "GroupB"]), ("GroupA", anc.loc[c, "GroupA"])):
            d = lv[lvl][str(g)]
            score += np.array([np.log(d[x]) if x in d.index and d[x] > 1 else 0.0 for x in var])
        refs.append((f"group {FINE_NUMBER[c]}", SIM_LEAF_COLORS[int(FINE_NUMBER[c]) - 1], score))
    for pn in progs:
        score = np.array([np.log(tr["fold"][g]) if tr["gene_program"].get(g) == pn else 0.0 for g in var])
        refs.append((PROG_NAMES[pn], "white", score))
    C = np.array([[np.corrcoef(P[j], s)[0, 1] for (_, _, s) in refs] for j in range(len(names0))])
    # A: every layer-0 factor of the model, after
    # the technical ones are removed
    shown = list(names0)
    # rows: the factors that are the largest factor of some cell first, in the order of the tree, and below them those
    # that are the largest factor of no cell (the programmes and the diffuse factors), whose edges spread over several
    # lineages, so that the lineage-specific edges are not crossed by the others
    import importlib
    scd_prog = importlib.import_module("scdef.plotting.programmes")  # the module: the attribute is the function
    main_of = obs[m.layer_names[0]].astype(str).value_counts()
    tree0 = scd_prog._tree_order(m, 0)
    row_order = [f for f in tree0 if main_of.get(f, 0) > 0] + [f for f in tree0 if main_of.get(f, 0) == 0]
    _orig_tree_order = scd_prog._tree_order
    scd_prog._tree_order = lambda model, layer=0: row_order if layer == 0 else _orig_tree_order(model, layer)
    # an edge where a parent holds at least 1/8 of the parent weights of the factor, the share of each of the eight
    # layer-1 factors under equal weights; the default 0.1 is below it and drew two edges from the middle-group and
    # finest-group programmes to a lineage where they are not active; the edges above layer 1 are the same at both thresholds
    try:
        fig = scd.pl.programmes(m, "group", factors=shown, show=False, figsize=(7.2, 0.15 * len(shown) + 2.5),
                                fontsize=6.5, sort_groups=False, top_layer=3, n_genes=0, seed=0,
                                max_cells_per_group=200, place_parents="tree", edge_threshold=1 / 8)
    finally:
        scd_prog._tree_order = _orig_tree_order
    ax, cax = fig.axes[0], fig.axes[-1]
    for a_ in fig.axes[:-1]:                 # the plot in the top 64% of the figure, the truth below
        p0 = a_.get_position()
        a_.set_position([p0.x0, 0.33 + p0.y0 * 0.64, p0.width, p0.height * 0.64])
    cax.remove()                             # the package's colour bar, drawn again upright beside the mean weights
    allrows = [t_.get_text().split()[0] for t_ in ax.get_yticklabels()]
    ax.set_yticklabels(allrows)
    for t_ in ax.get_yticklabels():
        t_.set_style("normal")
    bx_, tb_ = None, None
    for a_ in fig.axes:
        if a_ is ax:
            continue
        if a_.get_xlabel() == "mean weight":
            bx_ = a_
        elif a_.get_position().y0 > ax.get_position().y1 - 1e-6 and a_.images:
            tb_ = a_
    if tb_ is not None and tb_.get_legend() is not None:
        # the group numbers alone: the package adds the number of cells shown, 200 for every group here
        for t_ in tb_.get_legend().get_texts():
            t_.set_text(t_.get_text().split(" (")[0])
    p_ax, p_bx = ax.get_position(), bx_.get_position()
    bx_.set_position([p_ax.x1 + 0.008, p_bx.y0, p_bx.width, p_bx.height])
    for a_ in (ax, bx_, tb_):                # nearer the hierarchy, leaving room for the colour bars on the right
        if a_ is not None:
            p0 = a_.get_position()
            a_.set_position([p0.x0 - 0.08, p0.y0, p0.width, p0.height])
    ax.set_xlabel("")
    # the cells and their order as scd.pl.programmes drew them (the same seed, sort_groups=False)
    lab = obs["group"].astype(str)
    S0, glab, _ = _drawn_cells(m, lab, groups, 200, 0, None, 0)
    cells = pd.DataFrame({"label": glab, "g": glab.map({g: i for i, g in enumerate(groups)})})
    R = S0.loc[cells.index, allrows].to_numpy()
    cells["top"], cells["score"] = R.argmax(axis=1), R.max(axis=1)
    cells = cells.sort_values(["g", "top", "score"], ascending=[True, True, False])
    if not np.allclose(S0.loc[cells.index, allrows].to_numpy().T, ax.images[0].get_array()):
        raise RuntimeError("the cell order differs from that of scd.pl.programmes")
    inp = ad.read_h5ad(input_h5ad, backed="r")
    act = pd.DataFrame(np.load(activity), index=inp.obs_names, columns=tr["programs"])
    T = np.vstack([act.loc[cells.index, pn].to_numpy() for pn in progs])
    plabel = [PROG_NAMES[pn].replace(" program", "") for pn in progs]
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    y_bot = to_fig.transform(ax.transData.transform((0, len(allrows) - 0.5)))[1]
    y_top = to_fig.transform(ax.transData.transform((0, -0.5)))[1]
    row_h = (y_top - y_bot) / len(allrows)
    pos = ax.get_position()
    # below the heatmap, still panel A: the true activity of each programme in the same cells, in the same order
    h = row_h * len(progs) * 1.3
    y_s = y_bot - 0.085 - h
    tax = fig.add_axes([pos.x0, y_s, pos.width, h])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("act", ["#ffffff", "#5e3c99"])
    tim = tax.imshow(T, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    tax.set_yticks(range(len(progs)), plabel, fontsize=6)
    tax.tick_params(axis="y", length=0, pad=1.5)
    tax.set_xticks([])
    bounds = np.cumsum([0] + [int((cells["label"] == g).sum()) for g in groups])
    for b in bounds[1:-1]:
        tax.axvline(b - 0.5, color="0.6", lw=0.6)
    for sp in tax.spines.values():
        sp.set_visible(False)
    tax.set_title("True activity of the programs in the same cells", fontsize=6.5, pad=2, loc="left")
    # the colour bars, upright, right of each panel
    x_cb = bx_.get_position().x1 + 0.03
    wcax = fig.add_axes([x_cb, pos.y0 + pos.height * 0.2, 0.011, pos.height * 0.6])
    cbw = fig.colorbar(ax.images[0], cax=wcax)
    cbw.set_label("Normalized\nL0 weight", fontsize=6)
    cbw.ax.tick_params(labelsize=5.5)
    tcax = fig.add_axes([x_cb, y_s, 0.011, h])
    cb = fig.colorbar(tim, cax=tcax, ticks=[0, 0.5, 1])
    cb.set_label("Program\nactivity", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    # crop the empty bottom of the figure: keep everything above the bottom of B
    bottom = max(y_s - 0.02, 0.0)
    W, Hh = fig.get_size_inches()
    for a_ in fig.axes:
        p0 = a_.get_position()
        a_.set_position([p0.x0, (p0.y0 - bottom) / (1 - bottom), p0.width, p0.height / (1 - bottom)])
    fig.set_size_inches(W, Hh * (1 - bottom))
    # B and C below: B, a row of four scatter plots, C, the correlation table, and D (with programmes) the activity on
    # every data set and for every method (inches)
    HA, HC, HB = Hh * (1 - bottom), (1.35 if scatter else 0.0), 0.12 * len(refs) + 0.72
    HD = 1.7 if programmes is not None else 0.0
    H = HA + HC + HB + HD
    for a_ in fig.axes:
        p0 = a_.get_position()
        a_.set_position([p0.x0, (p0.y0 * HA + HC + HB + HD) / H, p0.width, p0.height * HA / H])
    fig.set_size_inches(W, H)
    xl, xr, gx_ = 0.62, 0.25, 0.42                      # inches
    scatter_rho = {}
    if scatter:
        # B: for each programme, the true activity of every cell against the normalised layer-0 weight of the factor whose
        # gene scores correlate best with the programme's in C
        from scipy.stats import spearmanr
        keep0 = np.asarray(m.factor_lists[0], dtype=int)
        z0 = np.asarray(m.pmeans[f"{m.layer_names[0]}z"])[:, keep0]
        z0 = z0 / np.maximum(z0.sum(1, keepdims=True), 1e-12)
        act_m = act.loc[m.adata.obs_names]
        cell_col = [SIM_LEAF_COLORS[int(g_) - 1] for g_ in obs["group"].astype(str)]
        wc = (W - xl - xr - 3 * gx_) / 4
        yc0, yc1 = HD + HB + 0.38, HD + HB + HC - 0.3
        for k, pn in enumerate(progs):
            r_ref = len(refs) - len(progs) + k
            j = int(np.argmax(C[:, r_ref]))
            f = names0[j]
            axc = fig.add_axes([(xl + k * (wc + gx_)) / W, yc0 / H, wc / W, (yc1 - yc0) / H])
            order_ = np.random.default_rng(0).permutation(len(z0))
            axc.scatter(act_m[pn].to_numpy()[order_], z0[order_, j], s=0.6, lw=0, alpha=0.7,
                        c=[cell_col[i_] for i_ in order_], rasterized=True)
            rho = spearmanr(act_m[pn].to_numpy(), z0[:, j]).correlation
            scatter_rho[pn] = dict(factor=f, spearman=float(rho))
            axc.set_title(f"{plabel[k]} program: {f}", fontsize=5.5, pad=2)
            axc.text(0.03, 0.95, f"ρ = {rho:.2f}", transform=axc.transAxes, fontsize=5.2, va="top")
            axc.tick_params(labelsize=5, length=2, width=0.4, pad=1)
            for sp in ("top", "right"):
                axc.spines[sp].set_visible(False)
            axc.set_xlim(-0.05, 1.05)
            axc.set_xlabel("True activity", fontsize=5.5, labelpad=1)
            if k == 0:
                axc.set_ylabel("Normalized weight", fontsize=5.5, labelpad=1)
    # C, below B: every layer-0 factor (columns, in the order of A) against each simulated group and programme
    Cs = C[[names0.index(f) for f in allrows]].T          # references x factors
    xb0, xb1 = 1.25 / W, 1 - 0.75 / W
    yb0, yb1 = (HD + 0.5) / H, (HD + HB - 0.15) / H
    mx = fig.add_axes([xb0, yb0, xb1 - xb0, yb1 - yb0])
    lim = max(abs(Cs).max(), 0.1)
    mim = mx.imshow(Cs, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    for r_ in range(Cs.shape[0]):
        for c_ in range(Cs.shape[1]):
            v = Cs[r_, c_]
            mx.text(c_, r_, f"{v:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=4.2,
                    color="white" if abs(v) > 0.6 * lim else "black")
    mx.axhline(8 - 0.5, color="white", lw=1.2)
    mx.set_yticks(range(len(refs)), [lab_ for lab_, _, _ in refs], fontsize=5.5)
    mx.set_xticks(range(len(allrows)), allrows, rotation=90, fontsize=5.5)
    mx.tick_params(length=0, pad=6)
    for sp in mx.spines.values():
        sp.set_visible(False)
    side = fig.add_axes([xb0 - 0.09 / W, yb0, 0.07 / W, yb1 - yb0], sharey=mx)
    side.imshow([[matplotlib.colors.to_rgb(c)] for _, c, _ in refs], aspect="auto", interpolation="nearest")
    side.axis("off")
    mcax = fig.add_axes([xb1 + 0.12 / W, yb0 + (yb1 - yb0) * 0.25, 0.08 / W, (yb1 - yb0) * 0.5])
    cbm = fig.colorbar(mim, cax=mcax)
    cbm.set_label("Pearson correlation", fontsize=6)
    cbm.ax.tick_params(labelsize=5.5)
    fig.text(0.005, 1 - 0.05 / H, "A", fontsize=10, fontweight="bold", va="top")
    letters = iter("BCD")
    if scatter:
        fig.text(0.005, (HD + HB + HC - 0.05) / H, next(letters), fontsize=10, fontweight="bold", va="top")
    fig.text(0.005, (HD + HB - 0.02) / H, next(letters), fontsize=10, fontweight="bold", va="top")
    activity_numbers = None
    if programmes is not None:
        # D: the activity of every program on every data set, for every method
        lo = float(programmes.loc[programmes.method.isin([k for _, k in FACTOR_MODELS]), "cell_spearman"].min())
        gd = fig.add_gridspec(1, 2, wspace=0.06, left=xl / W, right=1 - xr / W, bottom=0.56 / H,
                              top=(HD - 0.28) / H)
        _, activity_numbers = _activity_axes(fig, [gd[0], gd[1]], programmes,
                                             ylim=(min(-0.2, np.floor(lo * 10) / 10 - 0.05), 1.0),
                                             methods=FACTOR_MODELS)
        _activity_legend(fig, 0.1 / H, methods=FACTOR_MODELS)
        fig.text(0.005, (HD - 0.02) / H, next(letters), fontsize=10, fontweight="bold", va="top")
    numbers = dict(dataset=ds, shown_layer0=allrows, layer_sizes=[len(f) for f in m.factor_names],
                   technical_removed=technical,
                   best_match={lab_: names0[int(np.argmax(C[:, k]))] for k, (lab_, _, _) in enumerate(refs)},
                   pearson={f: {lab_: float(C[j, k]) for k, (lab_, _, _) in enumerate(refs)}
                            for j, f in enumerate(names0)},
                   scatter=scatter_rho or None,
                   edges={renamed.get(str(r.factor), str(r.factor)): json.loads(r.edges) for _, r in e.iterrows()},
                   reach={renamed.get(str(r.factor), str(r.factor)): dict(edges=int(r.reach), tree=int(r.tree_reach), truth=int(r.true_reach))
                          for _, r in e.iterrows()})
    if activity_numbers is not None:
        numbers["cell_spearman"] = activity_numbers
    return fig, numbers
