"""The benchmark figures: Figure 2 and the supplementary figures of the benchmarks.

Drawn with ``_benchmark/style.py``. Each function takes the tables it
draws and returns the figure and the numbers behind it (a DataFrame, written next to the figure as
``results/numbers/<name>.csv``).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from . import style  # noqa: E402

SIMS = ["Low", "High"]
LEVEL_LABEL = {"GroupC": "8 groups", "GroupB": "4 groups", "GroupA": "2 groups"}
# Supplementary Figure sims_all_metrics. The hierarchical signature consistency of 2024 is still scored but not shown:
# it rewards a tree of clusters for how its parent signatures are computed (a Wilcoxon
# test on the union of the children's cells) and is 0 for a hierarchy without a group with children.
METRICS_2024 = ["Cell Type ARI", "Cell Type ASW", "Batch ARI", "Batch ASW", "Signature sparsity", "Hierarchy accuracy",
                "Runtime"]
YLABEL = {"Hierarchical signature consistency": "Hierarchical sig.\nconsistency", "Runtime": "Runtime (s)",
          "Signature accuracy": "Signature\naccuracy", "Signature sparsity": "Signature\nsparsity",
          "Hierarchy accuracy": "Hierarchy\naccuracy"}
LAYER_MARKERS = ["o", "s", "^", "D", "v", "P"]
BOUNDED = {"Cell Type ARI", "Batch ARI", "Signature accuracy", "Signature sparsity", "Hierarchy accuracy",
           "Hierarchical signature consistency"}
ORDER_SINGLE = ["scDEF", "PCA", "NMF", "scHPF", "fscLVM", "nSBM"]
ORDER_MULTI = ["scDEF", "PCA", "NMF", "scHPF", "fscLVM", "nSBM", "scVI", "Harmony", "Scanorama"]
HC = ["scDEF_1L_Ward", "Leiden_Ward"]
KEPT_LABEL = "Batch-specific groups recovered\nas batch-specific clusters (of 4)"
NESTED_LABEL = "Batch-specific groups nested\nunder their parent (of 4)"
SHARED_LABEL = "Shared groups recovered\nas batch-mixing clusters (of 4)"


class Sim:
    """The simulation figures' layout: scenarios, method orders, colors and labels (config benchmarks.sim and
    benchmarks.figures)."""

    def __init__(self, sim_cfg, fig_cfg, ward_cfg):
        self.scenarios = list(sim_cfg["scenarios"])
        self.scen_label = {s: v["label"] for s, v in sim_cfg["scenarios"].items()}
        self.hobs = list(sim_cfg["hierarchy_obs"])
        self.colors = dict(style.METHOD_COLORS, **fig_cfg["extra_colors"])
        self.labels = dict(style.METHOD_LABELS, **fig_cfg["extra_labels"])
        self.order = {"single": ORDER_SINGLE + HC, "similar": ORDER_MULTI + HC, "distinct": ORDER_MULTI + HC}
        self.ward = {sc: ["scDEF"] + [f"{m}_Ward" for m in ward_cfg["embeddings_multi" if sc != "single"
                                                                   else "embeddings_single"]] + HC
                     for sc in self.scenarios}
        self.gap_before = {"scDEF_1L_Ward", "PCA", "scVI"}
        self.legend_order = ORDER_MULTI + HC
        self.main_methods = {sc: [m for m in self.order[sc] if m not in HC] for sc in self.scenarios}
        self.main_gaps = {"PCA", "scVI"}
        self.group_methods = list(ORDER_MULTI)
        # Every model is scored on its own clusters: scDEF is the model with batch annotations and
        # its decomposition a separate point (fig_cfg["specific_view"] names it).
        self.view = {}
        self.decomposed = fig_cfg["specific_view"]

    # ------------------------------------------------------------------ helpers
    def base(self, m):
        return m[:-5] if m.endswith("_Ward") and m not in HC else m

    def label(self, m):
        if m.endswith("_Ward") and m not in HC:
            return self.labels.get(self.base(m), self.base(m)) + " + Ward"
        return self.labels.get(m, m)

    def main_label(self, m):
        return {"scDEF_1L_Ward": "1-layer scDEF"}.get(m, self.label(m))

    def style(self, m):
        col = self.colors.get(self.base(m), self.colors.get(m, "0.5"))
        if m == "scDEF_1L_Ward":       # Ward on the factors of 1-layer scDEF: scDEF's color, hatched like the other Ward
            col = self.colors["scDEF"]  # trees; config extra_colors still names its old color
            return dict(facecolor="none", edgecolor=col, hatch="//////", lw=0.7), col
        if m.endswith("_Ward") and m not in HC:
            return dict(facecolor="none", edgecolor=col, hatch="//////", lw=0.7), col
        return dict(facecolor=matplotlib.colors.to_rgba(col, 0.45), edgecolor=col, lw=0.7), col

    def slots(self, methods, gaps=None):
        gaps = set(self.gap_before if gaps is None else gaps)
        x, out = 0.0, []
        for j, m in enumerate(methods):
            if j and m in gaps:
                x += 0.6
            out.append(x)
            x += 1.0
        out = np.array(out)
        return out - (out[-1] if len(out) else 0) / 2, (out[-1] + 1.0 if len(out) else 1.0)

    def boxes(self, ax, df, methods, ylim=None, log=False, gaps=None, group_width=0.9, numbers=None, panel=""):
        off, span = self.slots(methods, gaps)
        w = group_width / span
        for i, sim in enumerate(SIMS):
            for j, m in enumerate(methods):
                v = df.loc[(df["similarity"] == sim) & (df["method"] == m), "value"].astype(float)
                v = v[np.isfinite(v)]
                if not len(v):
                    continue
                pos = i + off[j] * w
                bp, col = self.style(m)
                style.box(ax, v.to_numpy(), pos, col, width=w * 0.82, hatch=bp.get("hatch"))
                if numbers is not None:
                    numbers += [dict(panel=panel, similarity=sim, method=m, value=x) for x in v]
        ax.set_xticks([0, 1])
        ax.set_xticklabels(SIMS)
        ax.set_xlim(-0.5, 1.5)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if ylim is not None:
            ax.set_ylim(*ylim)

    def legend(self, fig, methods, y, extra=(), ncol=7):
        handles = [Patch(label=self.label(m), **self.style(m)[0]) for m in methods] + list(extra)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=min(len(handles), ncol),
                   frameon=False, fontsize=6.3, handlelength=1.3, columnspacing=1.0)

    def present(self, df, order=None):
        have = set(df["method"].unique())
        return [m for m in (order or self.legend_order) if m in have]

    def tradeoff(self, ax, sc_, sim, title, y_metric="Specific groups kept", methods=None, view=None, step=None,
                 ms=5, short=False, numbers=None, panel=""):
        view = self.view if view is None else view
        sub = sc_[(sc_["scenario"] == "distinct") & (sc_["similarity"] == sim)]
        pts = {}
        for m in (methods or self.group_methods):
            y = sub.loc[(sub["method"] == view.get((m, y_metric), m)) & (sub["metric"] == y_metric), "value"].astype(
                float)
            x = sub.loc[(sub["method"] == m) & (sub["metric"] == "Shared groups kept"), "value"].astype(float)
            if len(x) and len(y):
                pts[m] = (float(x.mean()), float(y.mean()))
        if numbers is not None:
            numbers += [dict(panel=panel, similarity=sim, method=m, x_shared_kept=x, y=y, y_metric=y_metric,
                             y_from=view.get((m, y_metric), m)) for m, (x, y) in pts.items()]
        if step is None:
            fig, bb = ax.figure, ax.get_position()
            side = min(bb.width * fig.get_figwidth(), bb.height * fig.get_figheight()) * 72
            step = 1.1 * ms * 4.75 / side
        groups = {}
        for m, (x, y) in pts.items():
            groups.setdefault((round(x, 1), round(y, 1)), []).append(m)
        reach = max([(len(v) - 1) / 2 * step for v in groups.values()] + [0])
        for (x, y), ms_ in groups.items():
            offs = (np.arange(len(ms_)) - (len(ms_) - 1) / 2) * step
            for m, dx in zip(ms_, offs):
                _, col = self.style("scDEF" if m == "scDEF_decomposed" else m)
                big = m in ("scDEF", "scDEF_decomposed")
                ax.plot(x + dx, y, "o", ms=ms * 1.4 if big else ms, mfc="white" if m == "scDEF_decomposed" else col,
                        mec=col if m == "scDEF_decomposed" else ("0.15" if big else col), mew=0.8 if big else 0.5,
                        zorder=4)
        lo = -max(0.25, reach + 0.2)
        ax.set_xlim(lo, 4.5)
        ax.set_ylim(lo, 4.5)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_yticks([0, 1, 2, 3, 4])
        kept = y_metric == "Specific groups kept"
        if short:
            ax.set_xlabel("Shared groups\nrecovered (of 4)")
            ax.set_ylabel("Batch-specific groups\n" + ("recovered (of 4)" if kept else "nested (of 4)"))
        else:
            ax.set_xlabel(SHARED_LABEL)
            ax.set_ylabel(KEPT_LABEL if kept else NESTED_LABEL)
        ax.set_title(title, pad=4)
        ax.set_aspect("equal")

    def tradeoff_row(self, fig, spec, sc_, methods=None, view=None,
                     metrics=("Specific groups kept", "Specific groups nested"), numbers=None, panel=""):
        n = len(metrics)
        ratios = sum(([1, 1, 0.32] for _ in range(n)), [])[:-1]
        g = spec.subgridspec(1, len(ratios), wspace=0.08, width_ratios=ratios)
        axs = []
        for k, metric in enumerate(metrics):
            for j, sim in enumerate(SIMS):
                ax = fig.add_subplot(g[3 * k + j])
                axs.append(ax)
                self.tradeoff(ax, sc_, sim, f"{sim} similarity", y_metric=metric, methods=methods, view=view,
                              ms=4 if n > 1 else 5, short=n > 1, numbers=numbers, panel=panel)
                if j:
                    ax.set_ylabel("")
                    ax.set_yticklabels([])
        same_limits(axs)
        return axs


def same_limits(axs):
    lo = min(ax.get_xlim()[0] for ax in axs)
    for ax in axs:
        ax.set_xlim(lo, 4.5)
        ax.set_ylim(lo, 4.5)


def letter_at(ax, s):
    ax.text(-0.36, 1.1, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def row_limits(v, metric):
    v = v.astype(float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    if metric == "Runtime":
        return (10 ** np.floor(np.log10(max(v.min(), 1e-3))), 10 ** np.ceil(np.log10(v.max())))
    lo, hi = float(v.min()), float(v.max())
    if metric in BOUNDED:
        return (min(-0.03, lo - 0.03), 1.03)
    pad = 0.05 * max(hi - lo, 0.1)
    return (min(lo, 0) - pad, max(hi, 0) + pad)


# =========================================================================== simulation figures
PROG_METHODS = ["scDEF", "PCA", "NMF", "scHPF", "fscLVM"]
PROG_KEYS = {"scDEF": "scDEF (share)", "PCA": "PCA", "NMF": "NMF", "scHPF": "scHPF", "fscLVM": "fscLVM"}
PROGRAMMES = [("branchA", "Top\nbranch"), ("branchB", "Middle\ngroup"), ("substate", "Finest\ngroup"),
              ("cross", "Shared")]
SCDEF_VIEW_LABELS = {"scDEF": "scDEF (batch annotations)", "scDEF_decomposed": "scDEF (decomposed)"}
PRECISION_LABEL = style.PRECISION_LABEL


def _programme_panel(S, ax, pr, sim, title, numbers):
    off, span = S.slots(PROG_METHODS, gaps={"PCA"})
    w = 0.84 / span
    for i, (p, _) in enumerate(PROGRAMMES):
        for j, m in enumerate(PROG_METHODS):
            v = pr.loc[(pr["similarity"] == sim) & (pr["program"] == p) & (pr["method"] == PROG_KEYS[m]),
                       "gene_precision"].astype(float)
            if not len(v):
                continue
            bp, col = S.style(m)
            style.box(ax, v.to_numpy(), i + off[j] * w, col, width=w * 0.82)
            numbers += [dict(panel="B", similarity=sim, program=p, method=m, value=x) for x in v]
    ax.set_xticks(range(len(PROGRAMMES)))
    ax.set_xticklabels([lb for _, lb in PROGRAMMES])
    ax.set_xlim(-0.55, len(PROGRAMMES) - 0.45)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(title, pad=4)


def _placement_panel(S, ax, pr, numbers):
    sub = pr[(pr["method"] == "scDEF (share)") & (pr["gene_precision"] >= 0.5) & pr["program"].isin(
        ["branchA", "branchB", "substate"])]
    _, col = S.style("scDEF")
    for i, (p, _) in enumerate(PROGRAMMES[:3]):
        for k, sim in enumerate(SIMS):
            v = sub.loc[(sub["program"] == p) & (sub["similarity"] == sim), "parent_cells_in_branch"].astype(float)
            x = i + (k - 0.5) * 0.3 + (np.arange(len(v)) - (len(v) - 1) / 2) * 0.05
            ax.plot(x, v, "o" if sim == "Low" else "s", ms=3, mfc=matplotlib.colors.to_rgba(col, 0.45) if sim == "Low"
                    else "white", mec=col, mew=0.7, ls="")
            numbers += [dict(panel="C", similarity=sim, program=p, method="scDEF", value=y) for y in v]
    ax.set_xticks(range(3))
    ax.set_xticklabels([lb for _, lb in PROGRAMMES[:3]])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Cells of the parent factor\nin the program branch")
    ax.set_title("Placement in scDEF", pad=4)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3, mfc=matplotlib.colors.to_rgba(col, 0.45), mec=col,
                              mew=0.7, label="Low similarity"),
                       Line2D([], [], marker="s", ls="", ms=3, mfc="white", mec=col, mew=0.7, label="High similarity")],
              loc="lower left", frameon=False, fontsize=5.5, handletextpad=0.2, borderaxespad=0.2)


def _scenario_row(S, fig, spec, sc_, metric, letter, ylabel, nums, xlabel=True, data=None, level=None):
    g = spec.subgridspec(1, 3, wspace=0.22)
    for c, scen in enumerate(S.scenarios):
        ax = fig.add_subplot(g[c])
        if data is None:
            sub = sc_[(sc_["metric"] == metric) & (sc_["scenario"] == scen)]
        else:
            sub = data[(data["metric"] == metric) & (data["true_level"] == level) & (data["scenario"] == scen)]
        S.boxes(ax, sub, S.main_methods[scen], ylim=(-0.03, 1.03), gaps=S.main_gaps, group_width=0.74,
                numbers=nums, panel=f"{letter} {scen}")
        ax.set_title(S.scen_label[scen], pad=4)
        if xlabel:
            ax.set_xlabel("Group similarity", labelpad=1)
        if c == 0:
            ax.set_ylabel(ylabel)
            fig.text(0.008, ax.get_position().y1 + 0.008, letter, fontsize=10, fontweight="bold", va="bottom")


def fig2_simulations(S, sc_, pr, lv):
    """Figure 2: A cell-type ARI (KMeans at k = 8), B the AUPRC of the signatures of the eight finest groups, C hierarchy
    accuracy, D the simulated programs recovered (the three panels with the scenario layout
    first). With batches, scDEF is the model with batch annotations; the shared and batch-specific groups and
    where scDEF places the programs are in the supplement (supp_sims_batch_groups, supp_sims_programme_example)."""
    style.apply()
    nums = []
    # 7.2 x 6.2 in: rows A-C
    # shorter than D. "Group ARI": the simulated groups are not cell types (caption of A).
    fig = plt.figure(figsize=(7.2, 6.0))
    gs = GridSpec(4, 1, figure=fig, hspace=0.6, height_ratios=[0.8, 0.8, 0.8, 1.0], top=0.965, bottom=0.1,
                  left=0.095, right=0.99)
    _scenario_row(S, fig, gs[0], sc_, "Cell Type ARI", "A", "Group ARI", nums, xlabel=False)
    _scenario_row(S, fig, gs[1], sc_, "Level signatures AUPRC", "B", "Signature AUPRC\n(8 groups)", nums,
                  xlabel=False, data=lv, level=S.hobs[0])  # hierarchy_obs lists the finest level first
    _scenario_row(S, fig, gs[2], sc_, "Hierarchy accuracy", "C", "Hierarchy accuracy", nums)
    gD = gs[3].subgridspec(1, 2, wspace=0.08)
    axd = [fig.add_subplot(gD[0]), fig.add_subplot(gD[1])]
    _programme_panel(S, axd[0], pr, "Low", "Programs at low similarity", nums)
    _programme_panel(S, axd[1], pr, "High", "Programs at high similarity", nums)
    for r in nums:
        if r.get("panel") == "B" and "program" in r:
            r["panel"] = "D"
    axd[0].set_ylabel(PRECISION_LABEL)
    axd[1].set_yticklabels([])
    for ax in fig.axes:   # the same ticks in every panel at the shorter rows
        ax.set_yticks(np.linspace(0, 1, 6))
    axd[1].set_yticklabels([])
    fig.text(0.008, axd[0].get_position().y1 + 0.008, "D", fontsize=10, fontweight="bold", va="bottom")
    methods = [m for m in S.group_methods if m in set(sc_["method"])]
    handles = [Patch(label=S.main_label(m), **S.style(m)[0]) for m in methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=10, frameon=False, fontsize=6,
               handlelength=1.1, columnspacing=0.7, handletextpad=0.4)
    return fig, pd.DataFrame(nums)


def supp_sims_celltypes(S, sc_):
    """ASW of the eight groups in each representation (the cell-type ARI is Figure 2 A)."""
    style.apply()
    nums = []
    rows = ["Cell Type ASW"]
    fig = plt.figure(figsize=(7.2, 2.4))
    gs = GridSpec(len(rows) + 1, 3, figure=fig, hspace=0.45, wspace=0.22, height_ratios=[1, 0.3],
                  top=0.9, bottom=0.06, left=0.095, right=0.99)
    for r, metric in enumerate(rows):
        lim = row_limits(sc_.loc[sc_["metric"] == metric, "value"], metric) if metric == "Cell Type ASW" else (
            -0.03, 1.03)
        for c, scen in enumerate(S.scenarios):
            ax = fig.add_subplot(gs[r, c])
            sub = sc_[(sc_["metric"] == metric) & (sc_["scenario"] == scen)]
            S.boxes(ax, sub, S.main_methods[scen], ylim=lim, gaps=S.main_gaps, group_width=0.74, numbers=nums,
                    panel=f"{'AB'[r]} {scen} {metric}")
            if r == 0:
                ax.set_title(S.scen_label[scen], pad=4)
            if r == len(rows) - 1:
                ax.set_xlabel("Group similarity")
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(YLABEL.get(metric, metric).replace("Cell Type", "Cell-type"))
                if len(rows) > 1:
                    fig.text(0.008, ax.get_position().y1 + 0.008, "AB"[r], fontsize=10, fontweight="bold",
                             va="bottom")
    methods = [m for m in S.group_methods if m in set(sc_.loc[sc_["metric"].isin(rows), "method"])]
    handles = [Patch(label=S.main_label(m), **S.style(m)[0]) for m in methods]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.53, 0.05), ncol=10, frameon=False, fontsize=6,
               handlelength=1.1, columnspacing=0.7, handletextpad=0.4)
    return fig, pd.DataFrame(nums)


LAYER_LINES = {  # Supplementary Figure sims_batch_groups B, C: method -> (label, line style, marker, open marker)
    "scDEF_un": ("scDEF (no batch annotations)", ":", "^", True),
    "scDEF": ("scDEF (batch annotations)", "-", "o", False),
    "scDEF_decomposed": ("scDEF (decomposed)", "--", "o", True),
    "PCA": ("PCA + Leiden", "-", "s", False),
    "Harmony": ("Harmony + Leiden", "-", "s", False),
}


def _layer_lines(S, ax, lb, sim, metric, numbers, panel):
    """One line per method over layers (scDEF) or Leiden levels (PCA, Harmony), finest first: the mean over the
    replicates, with each replicate as a small dot."""
    sub = lb[lb["similarity"] == sim]
    for j, (m, (label, ls, mk, hollow)) in enumerate(LAYER_LINES.items()):
        d = sub[sub["method"] == m]
        if not len(d):
            continue
        col = S.colors["scDEF" if m.startswith("scDEF") else m]
        mean = d.groupby("level")[metric].mean()
        ax.plot(mean.index, mean.to_numpy(), ls=ls, color=col, lw=1.0, marker=mk, ms=3.6,
                mfc="white" if hollow else col, mec=col if m != "scDEF" else "0.15", mew=0.7, zorder=3, label=label)
        for lvl, v in d.groupby("level")[metric]:
            x = lvl + (j - 2) * 0.06
            ax.plot(np.full(len(v), x), v.to_numpy(), ls="", marker=".", ms=1.6, color=col, alpha=0.6, zorder=2)
            numbers += [dict(panel=panel, similarity=sim, method=m, level=int(lvl), value=float(x_)) for x_ in v]
    ax.set_xticks(range(4))
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(-0.05, 1.03)
    ax.axhline(0, color="0.8", lw=0.5, zorder=0)
    ax.set_title(f"{sim} similarity", pad=3)
    ax.set_xlabel("Layer or level", labelpad=1)


# the scib-metrics scores of evaluation.scib_batch_groups
KNN_SHARED_LABEL = "BRAS"
KNN_SPECIFIC_LABEL = "Isolated labels"


def knn_means(knn):
    """{similarity: {method: (shared, specific)}}: means over the replicates of four distinct batches."""
    d = knn.copy()
    d["similarity"] = d["id"].map(lambda s: "Low" if "fs2.0" in s else "High")
    return {sim: {m: (float(g["shared"].mean()), float(g["specific"].mean()))
                  for m, g in d[d["similarity"] == sim].groupby("method")} for sim in ("Low", "High")}


def place_points(pts, sep=0.06, lo=0.0, hi=1.0):
    """Shift points horizontally, apart from each other, until no two are closer than ``sep`` in both coordinates; the
    vertical positions are kept, and the horizontal ones stay within [lo, hi], the range of the measure."""
    keys = list(pts)
    x = np.array([pts[k][0] for k in keys], dtype=float)
    y = np.array([pts[k][1] for k in keys], dtype=float)
    for _ in range(500):
        moved = False
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                dx = x[b] - x[a]
                if abs(y[b] - y[a]) < sep and abs(dx) < sep - 1e-9:
                    d = (sep - abs(dx)) / 2
                    sgn = 1.0 if dx >= 0 else -1.0
                    x[a] = min(max(x[a] - sgn * d, lo), hi)
                    x[b] = min(max(x[b] + sgn * d, lo), hi)
                    moved = True
        if not moved:
            break
    return {k: (x[n], y[n]) for n, k in enumerate(keys)}


def metric_dots(ax, d, rows, metric, sim, numbers, panel, labels=None, ms=4.5):
    """One row per entry of ``rows`` (key, label, color, marker), top to bottom: the mean over the replicates (large
    marker) and each replicate (small dots) of ``metric`` ("shared": BRAS of the shared groups, "specific": isolated
    label score of the batch-specific groups) at similarity ``sim`` (Low, High), on the full range 0 to 1. Drawn instead
    of a trade-off scatter: with BRAS near 1 for most methods, the points of the scatter overlap
    and have to be shifted away from their values."""
    sub = d[d["id"].map(lambda s: ("Low" if "fs2.0" in s else "High") == sim)]
    for i, (key, lab, col, mk) in enumerate(rows):
        v = sub.loc[sub["method"] == key, metric].to_numpy(dtype=float)
        if not len(v):
            continue
        y = -i
        ax.plot(v, np.full(len(v), y) + np.linspace(-0.12, 0.12, len(v)), "o", ms=1.6, mfc=col, mec="none",
                alpha=0.6, zorder=2)
        ax.plot(v.mean(), y, mk, ms=ms, mfc=col, mec=col, zorder=3)
        numbers.append(dict(panel=panel, similarity=sim, method=key, metric=metric, mean=float(v.mean()),
                            values=[float(x) for x in v]))
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0, 0.5, 1])
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([lab for _, lab, _, _ in rows] if labels is None else labels)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color="0.9", lw=0.4, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def metric_dot_row(fig, spec, d, rows, numbers, panel="A", title=True, pad=0.0):
    """BRAS of the shared groups at low and high similarity, then the isolated label score of the batch-specific
    groups at both, as four panels of metric_dots; the row labels on the first panel only, in an empty column of
    relative width ``pad`` on the left."""
    g = spec.subgridspec(1, 6, width_ratios=[max(pad, 1e-3), 1, 1, 0.3, 1, 1], wspace=0.1)
    axs = []
    for j, (metric, xlabel) in enumerate((("shared", KNN_SHARED_LABEL), ("specific", KNN_SPECIFIC_LABEL))):
        for k, sim in enumerate(SIMS):
            ax = fig.add_subplot(g[1 + 3 * j + k])
            metric_dots(ax, d, rows, metric, sim, numbers, panel, labels=None if not axs else [])
            ax.set_xlabel(xlabel)
            if title:
                ax.set_title(f"{sim} similarity", pad=4)
            axs.append(ax)
    return axs


def metric_box_row(fig, spec, d, rows, numbers, panel="A", title=True):
    """BRAS of the shared groups at low and high similarity, then the isolated label score of the batch-specific
    groups at both, as four panels with one box per entry of ``rows`` (key, label, color, marker) over the
    replicates, the methods on the x axis and the measure on its full range 0 to 1 on the y axis, as the boxes of
    Figure 2."""
    g = spec.subgridspec(1, 5, width_ratios=[1, 1, 0.22, 1, 1], wspace=0.08)
    axs = []
    for j, (metric, ylabel) in enumerate((("shared", KNN_SHARED_LABEL), ("specific", KNN_SPECIFIC_LABEL))):
        for k, sim in enumerate(SIMS):
            ax = fig.add_subplot(g[3 * j + k])
            sub = d[d["id"].map(lambda s: ("Low" if "fs2.0" in s else "High") == sim)]
            for i, (key, lab, col, mk) in enumerate(rows):
                v = sub.loc[sub["method"] == key, metric].to_numpy(dtype=float)
                if not len(v):
                    continue
                style.box(ax, v, i, col, width=0.6)
                numbers.append(dict(panel=panel, similarity=sim, method=key, metric=metric, mean=float(v.mean()),
                                    median=float(np.median(v)), values=[float(x) for x in v]))
            ax.set_xlim(-0.6, len(rows) - 0.4)
            ax.set_xticks(range(len(rows)))
            ax.set_xticklabels([lab for _, lab, _, _ in rows], rotation=45, ha="right", rotation_mode="anchor",
                               fontsize=6)
            ax.set_ylim(-0.03, 1.03)
            ax.set_yticks([0, 0.5, 1])
            if k == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.set_yticklabels([])
            if title:
                ax.set_title(f"{sim} similarity", pad=4)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            axs.append(ax)
    return axs


def knn_tradeoff_row(S, fig, spec, knn, methods, numbers, ms=5):
    """The mixing of the shared groups (x, BRAS) against the separation of the batch-specific groups (y, isolated
    labels), at low and high similarity."""
    means = knn_means(knn)
    g = spec.subgridspec(1, 2, wspace=0.08)
    axs = []
    for j, sim in enumerate(SIMS):
        ax = fig.add_subplot(g[j])
        axs.append(ax)
        pts = {m: means[sim][m] for m in methods if m in means[sim]}
        numbers += [dict(panel="A", similarity=sim, method=m, shared=x, specific=y) for m, (x, y) in pts.items()]
        for m, (x, y) in place_points(pts).items():
            _, col = S.style(m)
            ax.plot(x, y, "o", ms=ms, mfc=col, mec=col, mew=0.5, zorder=4)
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.08, 1.08)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_aspect("equal")
        ax.set_title(f"{sim} similarity", pad=4)
        ax.set_xlabel(KNN_SHARED_LABEL)
        if j == 0:
            ax.set_ylabel(KNN_SPECIFIC_LABEL)
        else:
            ax.set_yticklabels([])
    return axs


def supp_sims_batch_groups(S, sc_, lb, knn):
    """Four distinct batches. A the
    mixing of the shared groups against the separation of the batch-specific groups (rule bench_sim_batch_knn; BRAS
    and isolated labels of scib-metrics, evaluation.scib_batch_groups), boxes over the replicates, scDEF as the model with batch
    annotations only (its decomposition is in B and C, layer by
    layer); nSBM has no representation and is not shown; B, C (the upper layers should contain what the batches share
    and the lower layers the batch-specific groups under each parent) layer by layer, the batch ARI within the shared groups and the ARI between the two
    batch-specific groups of each middle group, for the three scDEF models and the Leiden levels of PCA and Harmony."""
    style.apply()
    nums = []
    fig = plt.figure(figsize=(7.2, 5.4))
    G = GridSpec(3, 1, figure=fig, height_ratios=[1, 1, 0.16], hspace=0.75, top=0.95, bottom=0.03, left=0.08,
                 right=0.99)
    methods = [m for m in S.group_methods if m in set(knn["method"])]
    # scDEF labeled "scDEF", the only scDEF box in A
    rows = [(m, S.main_label(m), S.style(m)[1], "o") for m in methods]
    axs = metric_box_row(fig, G[0], knn, rows, nums)
    letter_at(axs[0], "A")
    row = G[1].subgridspec(1, 5, width_ratios=[1, 1, 0.5, 1, 1], wspace=0.08)
    ylab = {"shared_batch_ari": "Batch ARI within\nshared groups", "pair_ari": "ARI between batch-\nspecific siblings"}
    first = {}
    for c, metric in enumerate(("shared_batch_ari", "pair_ari")):
        for k, sim in enumerate(SIMS):
            ax = fig.add_subplot(row[3 * c + k])
            _layer_lines(S, ax, lb, sim, metric, nums, "BC"[c])
            if k == 0:
                ax.set_ylabel(ylab[metric])
                first[c] = ax
            else:
                ax.set_yticklabels([])
    letter_at(first[0], "B")
    letter_at(first[1], "C")
    hl, lb_ = first[0].get_legend_handles_labels()
    lgx = fig.add_subplot(G[2])
    lgx.axis("off")
    lgx.legend(hl, lb_, loc="center", ncol=5, frameon=False, fontsize=6.2, handletextpad=0.3, columnspacing=1.1,
               borderaxespad=0)
    return fig, pd.DataFrame(nums)


def _layer_panel(S, ax, sizes, scenario, ymax, numbers):
    sub = sizes[sizes["scenario"] == scenario]
    for t in (8, 4, 2):
        ax.axhline(t, color="0.55", lw=0.5, ls="--", zorder=0)
    for i, sim in enumerate(SIMS):
        rows = sub[(sub["similarity"] == sim) & (sub["method"] == "scDEF")].sort_values("rep")
        for r, (_, row) in enumerate(rows.iterrows()):
            x = i + (r - 2) * 0.05
            for k, s in enumerate(json.loads(row["sizes"])):
                ax.plot(x, s, LAYER_MARKERS[k % len(LAYER_MARKERS)], ms=2.3, mfc=S.colors["scDEF"], mec="0.2",
                        mew=0.3, zorder=3)
                numbers.append(dict(panel=f"D {scenario}", similarity=sim, method="scDEF", rep=row["rep"], layer=k,
                                    value=s))
    ax.set_yscale("log", base=2)
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_yticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_ylim(0.8, max(ymax * 1.25, 12))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(SIMS)
    ax.set_xlim(-0.5, 1.5)


def row_major(handles, ncol):
    """Reorder legend handles such that a legend filled column by column reads row by row."""
    n = len(handles)
    nrow = -(-n // ncol)
    return [handles[r * ncol + c] for c in range(ncol) for r in range(nrow) if r * ncol + c < n]


ASW_METRICS = {"Cell Type ASW", "Batch ASW"}
STUB = 0.1   # fraction of the axis height for each compressed end of a broken silhouette-width axis


def asw_window(values):
    """The part of -1 to 1 shown at full scale: the values and 0, widened by 0.05 and rounded out to 0.1; an end
    within 0.3 of -1 or 1 is extended to it (no break there)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    lo, hi = (min(float(v.min()), 0.0), max(float(v.max()), 0.0)) if len(v) else (0.0, 0.0)
    a = np.floor((lo - 0.05) * 10 + 1e-9) / 10
    b = np.ceil((hi + 0.05) * 10 - 1e-9) / 10
    a = -1.0 if a <= -0.7 else max(a, -1.0)
    b = 1.0 if b >= 0.7 else min(b, 1.0)
    return a, b


def broken_asw_axis(ax, window, ticklabelsize=None):
    """Silhouette width on its full range, -1 to 1, with the window at full scale and the ends outside it compressed
    to STUB of the height each, marked by breaks on the left spine."""
    a, b = window
    xp, fp = [-1.0], [0.0]
    if a > -1.0:
        xp.append(a)
        fp.append(STUB)
    if b < 1.0:
        xp.append(b)
        fp.append(1.0 - STUB)
    xp.append(1.0)
    fp.append(1.0)
    xp, fp = np.array(xp), np.array(fp)
    slope_lo = (fp[1] - fp[0]) / (xp[1] - xp[0])
    slope_hi = (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])

    def fwd(y):
        y = np.asarray(y, dtype=float)
        return np.where(y < -1, (y + 1) * slope_lo, np.where(y > 1, 1 + (y - 1) * slope_hi, np.interp(y, xp, fp)))

    def inv(u):
        u = np.asarray(u, dtype=float)
        return np.where(u < 0, u / slope_lo - 1, np.where(u > 1, 1 + (u - 1) / slope_hi, np.interp(u, fp, xp)))

    ax.set_yscale("function", functions=(fwd, inv))
    ax.set_ylim(-1.0, 1.0)
    width = b - a
    step = 0.1 if width <= 0.45 else (0.2 if width <= 0.9 else 0.5)
    inner = [round(k * step, 2) for k in range(int(np.ceil(a / step)), int(np.floor(b / step)) + 1)]
    inner = [t for t in inner if (a == -1.0 or t - a >= 0.5 * step - 1e-9) and (b == 1.0 or b - t >= 0.5 * step - 1e-9)
             and -1.0 < t < 1.0]
    ticks = sorted({-1.0, 1.0, 0.0, *inner})
    ax.set_yticks(ticks, [("%g" % t).replace("-", "\u2212") for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if ticklabelsize:
        ax.tick_params(axis="y", labelsize=ticklabelsize)
    d = 0.018
    for u in ([STUB] if a > -1.0 else []) + ([1.0 - STUB] if b < 1.0 else []):
        for off in (-0.012, 0.012):
            ax.plot([-d * 1.6, d * 1.6], [u + off - d, u + off + d], transform=ax.transAxes, color="0.2", lw=0.6,
                    clip_on=False, zorder=5)
        ax.plot([0, 0], [u - 0.012, u + 0.012], transform=ax.transAxes, color="white", lw=1.6, clip_on=False,
                zorder=4)


# The metrics of supp_sims_all_metrics in which Leiden + Ward is computed on the PCA representation, such that its values
# equal PCA's in every replicate (identical in all 100 values): it is left out of these panels and kept where it
# differs
SAME_AS_PCA = {"Cell Type ARI", "Cell Type ASW", "Batch ARI", "Batch ASW"}


def supp_sims_all_metrics(S, sc_):
    """The 2024 metrics: metric rows, scenario columns, low and high similarity, one box per method:
    every bounded metric on its full range (the silhouette widths -1 to 1),
    1-layer scDEF + Ward right after scDEF as in supp_sims_ward, and the legend read row by row in the order of the
    boxes. The hierarchical signature consistency is not shown (see METRICS_2024)."""
    style.apply()
    nums = []
    one = "scDEF_1L_Ward"
    order = {sc: ["scDEF", one] + [m for m in S.order[sc] if m not in ("scDEF", one)] for sc in S.scenarios}
    gaps = {"PCA", "scVI", "Leiden_Ward"}
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = GridSpec(len(METRICS_2024), 3, figure=fig, hspace=0.5, wspace=0.28, top=0.972, bottom=0.095,
                  left=0.1, right=0.99)
    for r, metric in enumerate(METRICS_2024):
        ylim = (-1.0, 1.0) if metric in ASW_METRICS else row_limits(sc_.loc[sc_["metric"] == metric, "value"], metric)
        window = asw_window(sc_.loc[sc_["metric"] == metric, "value"]) if metric in ASW_METRICS else None
        for c, scen in enumerate(S.scenarios):
            ax = fig.add_subplot(gs[r, c])
            if scen == "single" and metric.startswith("Batch"):
                ax.axis("off")
                continue
            sub = sc_[(sc_["metric"] == metric) & (sc_["scenario"] == scen)]
            if metric in SAME_AS_PCA:
                # Leiden + Ward left out where it is the PCA representation itself; its slot stays empty, such that each
                # method keeps its place in every row
                sub = sub[sub["method"] != "Leiden_Ward"]
            S.boxes(ax, sub, order[scen], ylim=ylim, log=metric == "Runtime", gaps=gaps, numbers=nums,
                    panel=f"{scen} {metric}")
            if metric in ASW_METRICS:
                broken_asw_axis(ax, window)
                ax.axhline(0, color="0.85", lw=0.5, zorder=0)
            if r == 0:
                ax.set_title(S.scen_label[scen], pad=4)
            if c == 0 or (metric.startswith("Batch") and c == 1):
                ax.set_ylabel(YLABEL.get(metric, metric).replace("Cell Type", "Cell-type"))
            if r < len(METRICS_2024) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Group similarity")
    have = set(sc_["method"])
    handles = [Patch(label=S.label(m), **S.style(m)[0]) for m in order["distinct"] if m in have]
    ncol = 6
    fig.legend(handles=row_major(handles, ncol), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=ncol,
               frameon=False, fontsize=6.3, handlelength=1.3, columnspacing=1.0)
    return fig, pd.DataFrame(nums)


def supp_sims_ward(S, lv, sc_):
    """Hierarchical clustering baselines and one-layer scDEF: A hierarchy
    accuracy of the Ward trees on each method's embedding, on the factors of 1-layer scDEF and on Leiden clusters,
    against scDEF's hierarchy; B, C the cell-type ARI and ASW of scDEF's layer 0 against the single layer of 1-layer
    scDEF. ``lv`` is not used."""
    style.apply()
    nums = []
    one = "scDEF_1L_Ward"
    # 1-layer scDEF right after scDEF, then the trees on the other methods' embeddings
    ward = {sc: ["scDEF", one] + [m for m in S.ward[sc] if m not in ("scDEF", one)] for sc in S.scenarios}
    fig = plt.figure(figsize=(7.2, 6.4))
    gs = GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.28, top=0.955, bottom=0.13, left=0.1, right=0.99)
    rows = [("Hierarchy accuracy", ward, (-0.03, 1.03)), ("Cell Type ARI", None, (-0.03, 1.03)),
            ("Cell Type ASW", None, None)]
    for r, (metric, order, lim) in enumerate(rows):
        if lim is None:
            lim = row_limits(sc_.loc[(sc_["metric"] == metric) & sc_["method"].isin(["scDEF", one]), "value"], metric)
        for c, scen in enumerate(S.scenarios):
            ax = fig.add_subplot(gs[r, c])
            sub = sc_[(sc_["metric"] == metric) & (sc_["scenario"] == scen)]
            if order is None:
                S.boxes(ax, sub, ["scDEF", one], ylim=lim, gaps=set(), group_width=0.5, numbers=nums,
                        panel=f"{'ABC'[r]} {scen} {metric}")
            else:
                S.boxes(ax, sub, order[scen], ylim=lim, gaps={"PCA_Ward"}, numbers=nums,
                        panel=f"{'ABC'[r]} {scen} {metric}")
            if r == 0:
                ax.set_title(S.scen_label[scen], pad=4)
            if c == 0:
                ax.set_ylabel(YLABEL.get(metric, metric).replace("Cell Type", "Cell-type"))
                fig.text(0.008, ax.get_position().y1 + 0.008, "ABC"[r], fontsize=10, fontweight="bold", va="bottom")
            if r in (0, 2):
                ax.set_xlabel("Group similarity")
            else:
                ax.set_xticklabels([])
    S.legend(fig, [m for m in ward["similar"] if m in set(sc_["method"])], 0.0, ncol=5)
    return fig, pd.DataFrame(nums)


# =========================================================================== real-data figures
def realdata_benchmarks(sets, scores, batch_of):
    """Every real-data benchmark in one figure: one row per data set, one column per metric, the methods at the same
    positions in every row (the integration methods only where there are batches). scDEF's runtime is the kept seed
    (users do not run five seeds by default); the ARIs and hierarchy accuracy span 0 to 1 and the silhouette widths
    -1 to 1."""
    style.apply()
    colors, labels = style.METHOD_COLORS, style.METHOD_LABELS
    metrics = ["Cell Type ARI", "Cell Type ASW", "Batch ARI", "Batch ASW", "Hierarchy accuracy", "Runtime"]
    gap_before = {"PCA", "scVI"}
    ylabel = {"Runtime": "Runtime (s)", "Cell Type ARI": "Cell-type ARI", "Cell Type ASW": "Cell-type ASW"}
    nums = []
    nr, nc = len(sets), len(metrics)
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 1.18 * nr + 0.75), squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.945, bottom=0.115, hspace=0.38, wspace=0.62)
    pos, x = {}, 0.0
    for j, m in enumerate(ORDER_MULTI):
        if j and m in gap_before:
            x += 0.5
        pos[m] = x
        x += 1.0
    windows = {}
    for metric in ASW_METRICS:
        vals = []
        for data, _ in sets:
            q = scores[data]
            ms = ORDER_MULTI if batch_of[data] else ORDER_SINGLE
            vals += list(q.loc[(q["metric"] == metric) & q["method"].isin(ms), "value"].astype(float))
        windows[metric] = asw_window(vals)
    for r, (data, title) in enumerate(sets):
        long = scores[data]
        wide = long.pivot_table(index="metric", columns="method", values="value", aggfunc="first")
        multi = batch_of[data]
        methods = ORDER_MULTI if multi else ORDER_SINGLE
        for c, metric in enumerate(metrics):
            ax = axs[r, c]
            if not multi and metric.startswith("Batch"):
                ax.axis("off")
                continue
            for m in methods:
                v = wide.at[metric, m] if (metric in wide.index and m in wide.columns) else np.nan
                if np.isfinite(v):
                    ax.bar(pos[m], v, width=0.8, color=colors.get(m, "0.5"), edgecolor="white", lw=0.3)
                    nums.append(dict(data=data, metric=metric, method=m, value=v))
            if metric in ("Cell Type ARI", "Batch ARI", "Hierarchy accuracy"):
                vals = [wide.at[metric, m] for m in methods if metric in wide.index and m in wide.columns]
                lo = np.nanmin(vals) if len(vals) else 0.0
                ax.set_ylim(min(0.0, lo - 0.05), 1)
                ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            elif metric in ASW_METRICS:
                broken_asw_axis(ax, windows[metric], ticklabelsize=5.5)
            ax.axhline(0, color="0.2", lw=0.5)
            ax.set_xlim(-0.6, max(pos.values()) + 0.6)
            ax.tick_params(axis="x", length=0)
            ax.tick_params(axis="y", labelsize=5.5)
            ax.set_xticks([pos[m] for m in ORDER_MULTI])
            ax.set_xticklabels([labels.get(m, m) for m in ORDER_MULTI] if r == nr - 1 else [], rotation=90,
                               fontsize=5.5)
        axs[r, 0].text(-0.62, 1.12, "ABCDEF"[r], transform=axs[r, 0].transAxes, fontsize=10, fontweight="bold")
        axs[r, 0].text(-0.38, 1.12, title, transform=axs[r, 0].transAxes, fontsize=6.5, va="bottom")
    for c, metric in enumerate(metrics):
        bb = axs[0, c].get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.985, {"Batch ARI": "Batch ARI", "Batch ASW": "Batch ASW"}.get(
            metric, ylabel.get(metric, metric)), ha="center", va="top", fontsize=6.5)
    return fig, pd.DataFrame(nums)


def supp_realdata_ward(sets, scores):
    """The hierarchical-clustering baselines on the real data: one row per data set and one column per metric, as
    realdata_benchmarks, with the methods on the x axis and the metrics on
    the y axis as in every other benchmark figure: hierarchy accuracy and signature AUPRC;
    per method its own hierarchy (filled) joined to Ward on its embedding (open); scDEF and nSBM their own hierarchy
    only; Leiden + Ward open only; gaps before PCA, scVI and Leiden as in realdata_benchmarks."""
    style.apply()
    plt.rcParams.update({"xtick.major.size": 0})
    colors, labels = style.METHOD_COLORS, style.METHOD_LABELS
    metrics = [("Hierarchy accuracy", "Hierarchy accuracy"), ("Signature AUPRC", "Signature AUPRC")]
    rows_m = list(ORDER_MULTI) + ["Leiden"]
    gap_before = {"PCA", "scVI", "Leiden"}
    xs, xx = [], 0.0
    for j, m in enumerate(rows_m):
        if j and m in gap_before:
            xx += 0.5
        xs.append(xx)
        xx += 1.0
    xs = np.array(xs)
    leiden_colour = "0.15"
    nums = []
    tabs = {d: scores[d].pivot_table(index="method", columns="metric", values="value") for d, _ in sets}

    def panel(ax, s, metric, data, bottom):
        for m, x in zip(rows_m, xs):
            col = leiden_colour if m == "Leiden" else colors[m]
            own = s.at[m, metric] if m != "Leiden" and m in s.index else np.nan
            ward = s.at[f"{m}_Ward", metric] if f"{m}_Ward" in s.index else np.nan
            if np.isfinite(own) and np.isfinite(ward):
                ax.plot([x, x], [own, ward], color=col, lw=0.8, zorder=1)
            if np.isfinite(own):
                ax.plot(x, own, "o", ms=3.4, mfc=col, mec=col, zorder=2)
                nums.append(dict(data=data, metric=metric, method=m, value=own))
            if np.isfinite(ward):
                ax.plot(x, ward, "o", ms=3.4, mfc="white", mec=col, mew=0.9, zorder=3)
                nums.append(dict(data=data, metric=metric, method=f"{m}_Ward", value=ward))
        ax.set_xticks(xs, [labels.get(m, m) if m != "Leiden" else "Leiden" for m in rows_m] if bottom else [],
                      rotation=90, fontsize=5.8)
        ax.set_xlim(-0.7, xs.max() + 0.7)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.tick_params(axis="y", labelsize=6.0)
        ax.grid(axis="y", color="0.9", lw=0.5, zorder=0)
        ax.set_axisbelow(True)

    width = 4.8                                   # included at 0.67 of the text width, so the type is the size of S11's
    # rows of 1.1 in, with 0.45 in above them and 1.1 in below for the method names and the legend, such that the six
    # data sets fit on one page with the caption
    height = 1.1 * len(sets) + 1.55
    fig, axs = plt.subplots(len(sets), len(metrics), figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.985, top=1 - 0.45 / height, bottom=1.1 / height, wspace=0.18, hspace=0.42)
    # pancreas and colorectal have no marker lists, hence no signature AUPRC: their panels of that column
    # are left out and the method names go under the last row that has the metric
    last = {metric: max([r for r, (d, _) in enumerate(sets) if metric in tabs[d].columns], default=len(sets) - 1)
            for metric, _ in metrics}
    for r, (d, title) in enumerate(sets):
        for c, (metric, _) in enumerate(metrics):
            if metric not in tabs[d].columns:
                axs[r, c].set_axis_off()
                continue
            panel(axs[r, c], tabs[d], metric, data=d, bottom=r == last[metric])
        bb = axs[r, 0].get_position()
        fig.text(bb.x0 - 0.4 / width, bb.y1 + 0.06 * bb.height, "ABCDEF"[r], fontsize=10, fontweight="bold")
        fig.text(bb.x0 - 0.17 / width, bb.y1 + 0.06 * bb.height, title, fontsize=6.5, va="bottom")
    for c, (_, head) in enumerate(metrics):
        bb = axs[0, c].get_position()
        fig.text((bb.x0 + bb.x1) / 2, 0.985, head, ha="center", va="top", fontsize=6.5)
    handles = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc="0.4", mec="0.4", label="hierarchy of the method"),
               Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec="0.4", mew=0.9,
                      label="Ward linkage cut at the scDEF layer sizes")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=6.3, bbox_to_anchor=(0.55, 0.0))
    return fig, pd.DataFrame(nums)


# =========================================================================== schematic and analyses
# Colors of the simulated groups that follow the hierarchy: one hue per middle group, a dark and a
# light shade for its two finest groups, and the top-level groups between the hues of their middle groups. Used by the
# schematic (simulation_procedure) and by the program plot of one data set (sim_analyses_figures).
SIM_TOP_COLORS = ["#1f6f78", "#9e3d59"]
SIM_MID_COLORS = ["#3182bd", "#31a354", "#e6550d", "#756bb1"]
SIM_LEAF_COLORS = ["#08519c", "#6baed6", "#006d2c", "#74c476", "#a63603", "#fd8d3c", "#54278f", "#9e9ac8"]


def _dark(c):
    r, g, b = matplotlib.colors.to_rgb(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45


def simulation_procedure(umaps=None):
    """Schematic of the simulated data. Panel C: ``umaps`` = [(title, input.h5ad, PCA latent)], the
    UMAP of the PCA of the benchmark's standard workflow of one data set with one batch per similarity, colored by the
    finest groups numbered as in A (sim_analyses_figures.FINE_NUMBER, checked against the levels above). Panel E: the gene programs added to the data sets with one batch (Figure 2 D), in the groups
    of config analyses_sim programs: one top branch (60% of its cells), one middle group of the other branch (60%),
    one finest group under that middle group (60%) and every group (30%), with activities from Uniform(0.2, 1)."""
    style.apply()
    plt.rcParams.update({"font.size": 7})
    top, mid, low = SIM_TOP_COLORS, SIM_MID_COLORS, SIM_LEAF_COLORS
    grey = "0.55"

    def tree(ax, x0, tp, mids, lows, labels):
        pos_top = (x0 + 1.5, 2.0)
        pos_mid = [(x0 + 0.5, 1.0), (x0 + 2.5, 1.0)]
        pos_low = [(x0 + i, 0.0) for i in range(4)]
        for k, pm in enumerate(pos_mid):
            ax.plot([pos_top[0], pm[0]], [pos_top[1], pm[1]], color="black", lw=1.2, zorder=1)
            for pl in pos_low[2 * k:2 * k + 2]:
                ax.plot([pm[0], pl[0]], [pm[1], pl[1]], color="black", lw=1.2, zorder=1)
        for (x, y), c, t in [(pos_top, tp, labels[0])] + list(zip(pos_mid, mids, labels[1])) + list(
                zip(pos_low, lows, labels[2])):
            ax.scatter([x], [y], s=150, color=c, edgecolor="0.25", lw=0.6, zorder=2)
            ax.text(x, y, t, ha="center", va="center", fontsize=6.5, zorder=3,
                    color="white" if _dark(c) else "black")

    def matrix(ax, keep, title=None, ylabel="", xlabel="1,750 genes"):
        widths = [1000, 500, 250]
        x_edges = [0, 1000, 1500, 1750]
        for g in range(8):
            y = 7 - g
            if not keep[g]:
                ax.add_patch(Rectangle((0, y), 1750, 1, color=grey, lw=0))
                continue
            for b, (x, w) in enumerate(zip(x_edges[:-1], widths)):
                ax.add_patch(Rectangle((x, y), w, 1, color=[top[g // 4], mid[g // 2], low[g]][b], lw=0))
        ax.set_xlim(0, 1750)
        ax.set_ylim(0, 8)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel(xlabel, fontsize=6)
        ax.set_ylabel(ylabel, fontsize=6)
        if title:
            ax.set_title(title, fontsize=8, pad=3)

    H, SHIFT, OLD = 5.7, 1.8, 3.9       # inches; panels A-C keep their size and move up by SHIFT

    def up(y, h=None):
        """A fraction of the old figure as a fraction of the new one: a position moved up by SHIFT, or a height."""
        return (y * OLD + SHIFT) / H if h is None else h * OLD / H

    fig = plt.figure(figsize=(7.2, H))
    axA = fig.add_axes([0.02, up(0.56), 0.40, up(0, 0.38)])
    tree(axA, 0, top[0], mid[:2], low[:4], ("1", ("1", "2"), ("1", "2", "3", "4")))
    tree(axA, 4.6, top[1], mid[2:], low[4:], ("2", ("3", "4"), ("5", "6", "7", "8")))
    axA.text(-0.7, 2.0, "2 groups", ha="right", va="center", fontsize=6)
    axA.text(-0.7, 1.0, "4 groups", ha="right", va="center", fontsize=6)
    axA.text(-0.7, 0.0, "8 groups", ha="right", va="center", fontsize=6)
    axA.set_xlim(-2.2, 8.4)
    axA.set_ylim(-0.4, 2.4)
    axA.axis("off")
    axB = fig.add_axes([0.475, up(0.56), 0.15, up(0, 0.33)])
    matrix(axB, [True] * 8, title="Gene expression matrix", ylabel="4,000 cells")
    nums = [dict(drawn="schematic", data="none")]
    if umaps:
        import os

        import anndata as ad
        import scanpy as sc
        from .sim_analyses_figures import FINE_NUMBER, MID_NUMBER
        side = 0.135 * 7.2                                  # inches, square
        y0 = up(0.56) + (up(0, 0.33) - side / H) / 2
        for k, (title, h5ad, pca) in enumerate(umaps):
            obs = ad.read_h5ad(h5ad, backed="r").obs
            fine = obs["GroupC"].astype(str).map(FINE_NUMBER).astype(int).to_numpy()
            middle = obs["GroupB"].astype(str).str.lstrip("h").map(MID_NUMBER).astype(int).to_numpy()
            assert np.all((fine + 1) // 2 == middle), "group numbering"
            a = ad.AnnData(X=np.asarray(np.load(pca), dtype=np.float32))
            sc.pp.neighbors(a, use_rep="X", random_state=0)
            sc.tl.umap(a, random_state=0)
            U = a.obsm["X_umap"]
            order = np.random.default_rng(0).permutation(len(U))
            ax = fig.add_axes([0.70 + k * 0.155, y0, 0.135, side / H])
            from . import figures_common as fc
            fc.umap(ax, U, [low[g - 1] for g in fine], order=order, title=title, fontsize=7)
            nums.append(dict(drawn="umap", data=os.path.basename(os.path.dirname(h5ad)), cells=int(len(U))))
    fig.text(0.03, up(0.40), "Four distinct batches", fontsize=7, fontweight="bold")
    fig.text(0.03, up(0.32), "Shared groups, kept in every batch:\nthe four under top-level group 1", fontsize=6.3,
             va="top")
    fig.text(0.03, up(0.17), "Each of the other four groups is\nkept in one batch only", fontsize=6.3, va="top")
    specific = [4, 5, 6, 7]
    for b in range(4):
        ax = fig.add_axes([0.31 + b * 0.172, up(0.07), 0.14, up(0, 0.3)])
        keep = [g < 4 or g == specific[b] for g in range(8)]
        matrix(ax, keep, title=f"Batch {b + 1}", ylabel="1,000 cells" if b == 0 else "")
    # D: the gene programs of the data sets with one batch
    fig.text(0.03, 1.52 / H, "Gene programs (one batch)", fontsize=7, fontweight="bold")
    fig.text(0.03, 1.36 / H, "250 genes appended, four programs of\n40 genes, each active in part of the\ncells:"
             " 60% of top-level group 1,\nof middle group 3 and of finest\ngroup 5, and 30% of every group",
             fontsize=6.3, va="top")
    axD = fig.add_axes([0.31, 0.2 / H, 0.62, 1.25 / H])
    sim_w, prog_w, gap = 700.0, 1000.0, 40.0           # drawing widths: simulated genes, appended genes
    for g in range(8):                                  # simulated genes, as in B but narrower
        y = 7 - g
        for b, (x, w) in enumerate(zip((0, 400, 600), (400, 200, 100))):
            axD.add_patch(Rectangle((x, y), w, 1, color=[top[g // 4], mid[g // 2], low[g]][b], lw=0))
    x0 = sim_w + gap
    axD.add_patch(Rectangle((x0, 0), prog_w, 8, color="0.93", lw=0))     # appended genes without a program
    progs = [("Top branch", [0, 1, 2, 3], 0.6), ("Middle group", [4, 5], 0.6), ("Finest group", [4], 0.6),
             ("Shared", list(range(8)), 0.3)]
    bw = prog_w * 40 / 250
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("act", ["#ffffff", "#5e3c99"])
    for k, (name, groups, frac) in enumerate(progs):
        xb = x0 + k * bw
        axD.add_patch(Rectangle((xb, 0), bw, 8, fill=False, lw=0.4, edgecolor="0.6"))
        for g in groups:
            y = 7 - g
            act = np.linspace(1.0, 0.2, 32)[:, None]                     # activity of the active cells, sorted
            axD.imshow(act, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest",
                       extent=(xb, xb + bw, y + 1 - frac, y + 1), zorder=2)
        axD.text(xb + bw / 2, 8.15, name, rotation=40, ha="left", va="bottom", fontsize=5.8)
    for g in range(1, 8):
        axD.plot([x0, x0 + prog_w], [g, g], color="white", lw=0.6, zorder=3)
    axD.set_xlim(0, x0 + prog_w)
    axD.set_ylim(0, 8)
    axD.set_xticks([sim_w / 2, x0 + prog_w / 2], ["1,750 simulated genes", "250 appended genes"], fontsize=6)
    axD.tick_params(length=0)
    axD.set_yticks([])
    axD.set_ylabel("4,000 cells", fontsize=6)
    for s in axD.spines.values():
        s.set_visible(False)
    cax = fig.add_axes([0.945, 0.35 / H, 0.012, 0.9 / H])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=cmap), cax=cax)
    cb.set_ticks([0, 1])
    cb.ax.tick_params(labelsize=5.5, length=2, width=0.4)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Program activity", fontsize=6)
    letters = [(0.01, up(0.95), "A"), (0.43, up(0.95), "B"), (0.01, up(0.42), "D"), (0.01, 1.62 / H, "E")]
    if umaps:
        letters.append((0.665, up(0.95), "C"))
    for x, y, t in letters:
        fig.text(x, y, t, fontsize=10, fontweight="bold", va="bottom")
    return fig, pd.DataFrame(nums)


CELL_WEIGHT_DOTS = 300  # cells drawn as dots under each box of supp_cell_weights


def supp_cell_weights(df):
    """The fraction of the top and second factor and the effective number of factors in the weights of each cell."""
    style.apply()
    colors = style.METHOD_COLORS
    series = [("scDEF", 0, "scDEF L0", colors["scDEF"]), ("scDEF", 1, "scDEF L1", colors["scDEF light"]),
              ("NMF", 0, "NMF", colors["NMF"]), ("scHPF", 0, "scHPF", colors["scHPF"])]
    scen = [("High", "High group similarity"), ("Low", "Low group similarity")]
    quants = [("top", "Fraction on the top factor", (0, 1)), ("second", "Fraction on the second factor", (0, 0.5)),
              ("eff", "Effective number of factors", None)]
    nums = []
    fig, axs = plt.subplots(len(quants), len(scen), figsize=(5.6, 5.0), sharey="row")
    fig.subplots_adjust(left=0.11, right=0.78, top=0.94, bottom=0.06, hspace=0.42, wspace=0.12)
    for c, (sk, title) in enumerate(scen):
        sub = df[df["similarity"] == sk]
        for r, (q, ylab, lim) in enumerate(quants):
            ax = axs[r, c]
            data = [sub[(sub["method"] == m) & (sub["layer"] == lyr)][q].to_numpy() for m, lyr, _, _ in series]
            # Preprint boxes like every other benchmark figure; the boxes are
            # drawn from every cell, the dots are a random sample of the cells.
            for i, (x, (_, _, _, col)) in enumerate(zip(data, series)):
                style.box(ax, np.log2(x) if q == "eff" else x, i, col, max_dots=CELL_WEIGHT_DOTS, seed=1000 * r + 10 * c + i)
            meds = [np.median(x) for x in data]
            for (m, lyr, lab, _), x, med in zip(series, data, meds):
                nums.append(dict(similarity=sk, quantity=q, series=lab, cells=len(x), median=med,
                                 q25=np.quantile(x, 0.25) if len(x) else np.nan,
                                 q75=np.quantile(x, 0.75) if len(x) else np.nan))
            ax.set_xticks(range(len(series)), [lab for _, _, lab, _ in series], fontsize=6)
            if lim is not None:
                ax.set_ylim(*lim)
            if q == "eff":  # boxes of log2 values, such that the whiskers are symmetric on the log axis
                ax.set_yticks([0, 1, 2, 3, 4], ["1", "2", "4", "8", "16"])
                ax.set_ylim(-0.1, None)
            if c == 0:
                ax.set_ylabel(ylab)
            if r == 0:
                ax.set_title(title, pad=4)
    axs[0, -1].legend(handles=[Patch(facecolor=matplotlib.colors.to_rgba(col, 0.45), edgecolor=col, lw=0.7, label=lab)
                               for _, _, lab, col in series],
                      loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=6)
    for r in range(len(quants)):
        fig.text(0.01, axs[r, 0].get_position().y1 + 0.01, "ABC"[r], fontsize=10, fontweight="bold", va="bottom")
    return fig, pd.DataFrame(nums)


def supp_pc_levels(df, scen_label):
    """Fraction of each principal component's variance explained by the levels of the simulated hierarchy and the batch
    (means over the five replicates)."""
    style.apply()
    colors = {"2 groups": "0.1", "4 groups": "0.45", "8 groups": "0.72", "batch": "#d62728"}
    scen = list(scen_label)
    nums = []
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.92, bottom=0.2, hspace=0.3, wspace=0.08)
    for r, sim in enumerate(SIMS):
        for c, sc in enumerate(scen):
            ax = axs[r, c]
            sub = df[(df["scenario"] == sc) & (df["similarity"] == sim)]
            for name, col in colors.items():
                m = sub[sub["labels"] == name].groupby("pc")["share"].mean()
                if len(m):
                    ax.plot(m.index, m.values, color=col, lw=1.0, ls="--" if name == "batch" else "-", label=name)
                    nums += [dict(scenario=sc, similarity=sim, labels=name, pc=int(k), mean_share=float(v))
                             for k, v in m.items()]
            ax.set_xlim(0.5, 20.5)
            ax.set_ylim(-0.02, 1.0)
            ax.set_xticks([1, 5, 10, 15, 20])
            if r == 0:
                ax.set_title(scen_label[sc], pad=4)
            if c == 0:
                ax.set_ylabel(f"{sim} group similarity\nfraction of PC variance")
            if r == 1:
                ax.set_xlabel("Principal component")
    handles, _ = axs[0, 2].get_legend_handles_labels()
    fig.legend(handles, ["2-group labels", "4-group labels beyond the 2 groups", "8-group labels beyond the 4 groups",
                         "batch"], loc="lower center", ncol=4, frameon=False, fontsize=6.3)
    return fig, pd.DataFrame(nums)
