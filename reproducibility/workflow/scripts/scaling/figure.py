"""Supplementary Figure scaling: wall time and peak memory against the number of cells (rule fig_supp_scaling)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

style.apply()
df = pd.read_csv(sm.input.csv)
order = [m for m in sm.params.methods if m in set(df.method)]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
fig.subplots_adjust(left=0.08, right=0.8, bottom=0.17, top=0.9, wspace=0.35)
budget_s = float(df["budget_hours"].iloc[0]) * 3600
for m in order:
    d = df[df.method == m].sort_values("n_cells")
    col = style.METHOD_COLORS.get(m, "0.3")
    lab = style.METHOD_LABELS.get(m, m)
    ok = d[d.status == "ok"]
    lw = 1.4 if m == "scDEF" else 0.8
    axes[0].plot(ok.n_cells, ok.runtime_s, "-o", color=col, lw=lw, ms=3, label=lab, zorder=3 if m == "scDEF" else 2)
    over = d[d.status == "timeout"]
    if len(over):
        axes[0].scatter(over.n_cells, [budget_s] * len(over), marker="^", facecolor="none", edgecolor=col, s=18, lw=0.8)
    # a diverged fit has no wall time of a fit (scdef_one.py), so it is marked at the bottom of panel A, not at its
    # time (the top has the budget line)
    div = d[d.status == "diverged"]
    if len(div):
        axes[0].scatter(div.n_cells, [0.04] * len(div), marker="x", color=col, s=14, lw=0.9, clip_on=False,
                        transform=axes[0].get_xaxis_transform(), label=f"{lab}, diverged", zorder=4)
    axes[1].plot(ok.n_cells, ok.peak_rss_mb / 1024, "-o", color=col, lw=lw, ms=3, zorder=3 if m == "scDEF" else 2)
    if m == "scDEF" and ok.gpu_peak_mb.notna().any():
        axes[1].plot(ok.n_cells, ok.gpu_peak_mb / 1024, "--o", color=col, lw=lw, ms=3, mfc="white",
                     label="scDEF (GPU memory)")
axes[0].axhline(budget_s, color="0.6", lw=0.5, ls=":")
sizes = sorted(df.n_cells.unique())
for ax, ylab in zip(axes, ["Wall time (s)", "Peak memory (GiB)"]):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Cells"); ax.set_ylabel(ylab)
handles, labels = axes[0].get_legend_handles_labels()
h2, l2 = axes[1].get_legend_handles_labels()
fig.legend(handles + h2, labels + l2, loc="center left", bbox_to_anchor=(0.81, 0.55), frameon=False, fontsize=6)
for ax, letter in zip(axes, "AB"):
    style.letter(fig, ax, letter)
style.save(fig, os.path.splitext(sm.output.pdf)[0])
df.to_csv(sm.output.numbers, index=False)
