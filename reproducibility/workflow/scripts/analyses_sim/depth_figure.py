"""The figure of the true-depth grid (rule fig_depth_grid): for hierarchies of 2, 3 and 4 nested
levels (columns), against the number of layers asked for, (A) the factors per layer after filtering with the true
numbers of groups, (B) the ARI of each true level at the layer that matches it best, (C) that layer, and (D) the
cell-type ARI at L0. Drawn as the sweep figures of the supplement (_benchmark.sim_analyses_figures)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from _benchmark import sim_analyses_figures as F  # noqa: E402

df = pd.read_csv(sm.input.table)
# The paper counts the layers below the single top factor (layer sizes 100, 10, 1 are 2 layers), so L is the
# package's n_layers minus 1: the grid's 3 to 7 (default 6) are drawn, and stored, as 2 to 6 (default 5).
df["setting"] = df["setting"] - 1
default = int(sm.params.default) - 1
DEPTHS = sorted(df["depth"].unique())
LEVEL_GREY = {16: "0.0", 8: "0.25", 4: "0.5", 2: "0.72"}
ROWS = [("sizes", "Factors per layer"), ("ari", "Best-layer ARI"), ("best", "Best layer"),
        ("ct_ari", "L0 cell-type ARI")]


def level_groups(depth, level):
    """Number of groups of a true level (GroupA has 2, GroupB 4, ...)."""
    return 2 ** (ord(level[-1]) - ord("A") + 1)


F._rc(F.RC_HYPER)
fig = plt.figure(figsize=(7.2, 5.4))
axs = F._grouped_axes(fig, len(ROWS), 1, len(DEPTHS), left=0.1, right=0.86, top=0.94, bottom=0.08, hspace=0.3,
                      wspace=0.12, gap=0.0)
numbers = {}
xs = sorted(df["setting"].unique())
for c, depth in enumerate(DEPTHS):
    sub = df[df["depth"] == depth]
    store = numbers.setdefault(f"depth {depth}", {})
    ax = dict(zip([k for k, _ in ROWS], axs[:, c]))
    sizes = sub.drop_duplicates(["id", "setting"])
    store["layer_sizes"] = {f"{r['id']} {r['setting']}": json.loads(r["layer_sizes"]) for _, r in sizes.iterrows()}
    for _, r in sizes.iterrows():
        for k, n in enumerate(json.loads(r["layer_sizes"])[:-1][:6]):
            ax["sizes"].plot(r["setting"] + 0.12 * (k - 1), n, F.LAYER_MARK[k], ms=2.2, mfc="white",
                             mec=F.LAYER_GREY[k], mew=0.6)
    levels = sorted((lv for lv in sub["level"].unique() if lv.startswith("Group")), reverse=True)   # finest first
    for lv in levels:
        g = level_groups(depth, lv)
        for key, metric in (("ari", "Level recovery"), ("best", "Best layer")):
            d = sub[(sub["level"] == lv) & (sub["metric"] == metric)]
            m = d.groupby("setting")["value"].mean()
            ax[key].plot(m.index, m.values, "-", color=LEVEL_GREY[g], lw=1.0, label=f"{g} groups")
            ax[key].plot(d["setting"], d["value"], "o", ms=2.0, color=LEVEL_GREY[g], mec="none", alpha=0.7)
            store[f"{metric} {g} groups"] = {str(s): float(x) for s, x in m.items()}
    d = sub[(sub["level"] == "layer 0") & (sub["metric"] == "Cell Type ARI")]
    m = d.groupby("setting")["value"].mean()
    ax["ct_ari"].plot(m.index, m.values, "-", color="0.15", lw=1.0)
    ax["ct_ari"].plot(d["setting"], d["value"], "o", ms=2.0, color="0.15", mec="none", alpha=0.7)
    store["Cell Type ARI"] = {str(s): float(x) for s, x in m.items()}
    n_groups = [level_groups(depth, lv) for lv in levels[::-1]]
    span = " and ".join(map(str, n_groups)) if len(n_groups) == 2 else f"{n_groups[0]} to {n_groups[-1]}"
    axs[0, c].set_title(f"{depth} levels ({span} groups)", pad=3)
    # no dashed lines at the true numbers of groups or at the default
    for a in axs[:, c]:
        a.set_xticks(xs, [str(x) for x in xs])
        a.minorticks_off()
    axs[-1, c].set_xlabel("$L$")
axs[0, 0].set_yscale("log", base=2)
axs[0, 0].set_yticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
for r in (1, 3):
    axs[r, 0].set_ylim(-0.03, 1.03)
    axs[r, 0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
axs[2, 0].set_ylim(-0.3, 5.3)
axs[2, 0].set_yticks(range(6), [f"L{k}" for k in range(6)])
for r, (k, label) in enumerate(ROWS):
    axs[r, 0].set_ylabel(label)
    fig.text(0.01, axs[r, 0].get_position().y1 + 0.004, "ABCD"[r], fontsize=10, fontweight="bold", va="bottom")
axs[0, -1].legend(handles=F._layer_legend_handles(), loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False,
                  fontsize=6)
axs[1, -1].legend(handles=[Line2D([], [], color=LEVEL_GREY[g], lw=1.0, label=f"{g} groups") for g in (16, 8, 4, 2)],
                  loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=6)
fig.savefig(sm.output.pdf)
fig.savefig(sm.output.png, dpi=200)
json.dump(numbers, open(sm.output.numbers, "w"), indent=1)
print("wrote", sm.output.pdf)
