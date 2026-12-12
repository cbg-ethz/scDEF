"""Supplementary figure supp_shared_specific: the mixing of the patients in the colorectal data (rule
analysis_crc_patients).

A: per method, the ARI between the patients and the Leiden clusters within the shared cell types (x, 0 to 1 with the
start at full scale) against within the tumor cells (y). B: the patient purity of the groups of tumor cells at the
finest level (open) and at the level closest to layer 1 of the decomposition (filled), per method.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

from _benchmark import style  # noqa: E402

A_ORDER = ["scDEF", "scDEF_decomposed", "PCA", "NMF", "scHPF", "fscLVM", "nSBM", "scVI", "Harmony", "Scanorama"]
A_WINDOW, A_STUB = 0.07, 0.16      # x from 0 to A_WINDOW at full scale, A_WINDOW to 1 in the last A_STUB of the width
SCDEF_EDGE = "#2b6e2b"


def broken_x(ax, window, stub):
    """x on 0 to 1, with 0 to ``window`` at full scale and the rest compressed into the last ``stub`` of the width,
    marked by a break on the bottom spine."""
    xp, fp = np.array([0.0, window, 1.0]), np.array([0.0, 1.0 - stub, 1.0])

    def fwd(x):
        x = np.asarray(x, dtype=float)
        return np.where(x < 0, x * (fp[1] / xp[1]), np.where(x > 1, 1 + (x - 1), np.interp(x, xp, fp)))

    def inv(u):
        u = np.asarray(u, dtype=float)
        return np.where(u < 0, u / (fp[1] / xp[1]), np.where(u > 1, 1 + (u - 1), np.interp(u, fp, xp)))

    ax.set_xscale("function", functions=(fwd, inv))
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 1.0], ["0", "0.02", "0.04", "0.06", "1"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    u, d = 1.0 - stub, 0.03
    ax.plot([u, u], [-0.02, 0.02], transform=ax.transAxes, color="white", lw=2.2, clip_on=False, zorder=4)
    for off in (-0.012, 0.012):
        ax.plot([u + off - d * 0.4, u + off + d * 0.4], [-d, d], transform=ax.transAxes, color="0.2", lw=0.6,
                clip_on=False, zorder=5)


def panel_two_views(ax, res):
    drawn = {}
    for k, r in res.items():
        x, y = r["shared_ari"], r["tumour_ari"]
        sc = k.startswith("scDEF")
        ax.scatter([x], [y], s=14 if sc else 9, color=style.METHOD_COLORS[k], lw=0.4 if sc else 0,
                   edgecolor=SCDEF_EDGE if sc else None, zorder=3)
        drawn[k] = dict(shared_ari=x, tumour_ari=y)
    broken_x(ax, A_WINDOW, A_STUB)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("patient ARI in shared cell types", fontsize=6, labelpad=2)
    ax.set_ylabel("patient ARI in tumor epithelium", fontsize=6, labelpad=2)
    ax.set_title("Colorectal: Leiden clusters", fontsize=6.5, pad=3, loc="left")
    keys = [k for k in A_ORDER if k in res]
    h = [plt.Line2D([], [], marker="o", ls="", ms=3.6 if k.startswith("scDEF") else 3.0, mfc=style.METHOD_COLORS[k],
                    mec=SCDEF_EDGE if k.startswith("scDEF") else "none", mew=0.4) for k in keys]
    labels = [style.METHOD_LABELS.get(k, k) for k in keys]
    ncol = 5                         # matplotlib fills the legend by columns: reorder such that each row reads in order
    nrow = -(-len(keys) // ncol)
    idx = [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < len(keys)]
    ax.legend([h[i] for i in idx], [labels[i] for i in idx], loc="upper center", bbox_to_anchor=(0.6, -0.27),
              ncol=ncol, frameon=False, fontsize=5.6, handletextpad=0.1, columnspacing=0.7, borderaxespad=0)
    return drawn


def panel_purity(ax, levels, methods):
    """One row per method: the finest level (open) and the level closest to layer 1 (filled), joined."""
    rows = [("scDEF_decomposed", levels["scDEF_decomposed"])] + [(k, levels[k]) for k in methods]
    for i, (k, r) in enumerate(rows):
        v, col = r["patient_purity"], style.METHOD_COLORS[k]
        ax.plot(v, [i, i], color=col, lw=1.0, zorder=2, solid_capstyle="butt")
        ax.scatter([v[0]], [i], s=16, facecolor="white", edgecolor=col, lw=0.8, zorder=3)
        ax.scatter([v[1]], [i], s=16, color=col, lw=0, zorder=4)
    ax.set_yticks(range(len(rows)), [style.METHOD_LABELS.get(k, k) for k, _ in rows], fontsize=5.8)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0, 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.spines["bottom"].set_bounds(0, 1.0)
    ax.set_xlabel("patient purity", fontsize=6, labelpad=2)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Colorectal: tumor cells", fontsize=6.5, pad=3, loc="left")
    return {k: dict(patient_purity=r["patient_purity"], n_groups=r["n_groups"]) for k, r in rows}


res = json.load(open(sm.input.measures))
style.apply()
Wf, Hf = 7.2, 2.75
fig = plt.figure(figsize=(Wf, Hf))


def frac(x0, y0, w, h):              # inches from the bottom left -> figure fractions
    return [x0 / Wf, y0 / Hf, w / Wf, h / Hf]


axA = fig.add_axes(frac(0.42, 1.02, 2.2, 1.38))
axB = fig.add_axes(frac(3.85, 1.02, 2.2, 1.38))
numbers = dict(A=panel_two_views(axA, res["two_views"]),
               B=panel_purity(axB, res["levels"], sm.params.purity_methods))
h = [plt.Line2D([], [], marker="o", ls="", ms=3.6, mfc="white", mec="0.35", mew=0.8),
     plt.Line2D([], [], marker="o", ls="", ms=3.6, mfc="0.35", mec="none")]
fig.legend(h, ["finest level", "level closest to layer 1 of scDEF"], loc="lower center", ncol=2, frameon=False,
           fontsize=5.6, bbox_to_anchor=(4.95 / Wf, 0.45 / Hf), handletextpad=0.2, columnspacing=1.2)
for ax, s, dx in ((axA, "A", 0.055), (axB, "B", 0.11)):
    style.letter(fig, ax, s, dx=dx)
fc.save(fig, sm.output.pdf, sm.output.png, dpi=400)
fc.write_json(numbers, sm.output.numbers)
print("wrote", sm.output.pdf)
