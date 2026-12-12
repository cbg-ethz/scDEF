"""Supplementary figure seeds (supp_seeds): how much the PBMC results depend on the initialisation. Every fit is made from several seeds and the lowest final loss is kept; this
shows all of them, from the fit logs:

A: agreement (ARI) of the layer-0 factors with the annotated cell types, per seed, for each fit; the kept seed marked.
B: number of layer-0 factors left after filtering, per seed.
C: for one fit, where every seed's assignments were saved: agreement between pairs of seeds, and of each seed with the
   cell types, at each layer every seed has with more than one factor.
D: the same seeds for the other methods of the 3k PBMC benchmark (rule seed_robustness_score): each seed's
   cell-type ARI as the benchmark computes it, and the agreement between pairs of seeds at the finest level and at the
   level matched to scDEF's layer 2.
The figure shows A, then C as B, and the between-seed panels of D as C, with the fits and methods as boxes on the x
axis and A on the full ARI range; the numbers of L0 factors per seed (B) and each seed's cell-type ARI of the other
methods (the left of D, where scDEF has two readouts) stay in the numbers file only.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import itertools  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

FITS = [tuple(f) for f in sm.params.cfg["fits"]]
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
KEPT, OTHER = "#2f6f9e", "#9a9a9a"
fc.apply_batch_style()


def strip(ax, values, kept, x):
    """A box over the seeds of one fit at position x, with every seed as a dot and the kept seed in blue."""
    v = np.asarray(values, float)
    ax.boxplot(v, positions=[x], widths=0.55, patch_artist=True, manage_ticks=False, showfliers=False,
               boxprops=dict(facecolor=(0.6, 0.6, 0.6, 0.25), edgecolor=OTHER, lw=0.7),
               medianprops=dict(color=OTHER, lw=0.8), whiskerprops=dict(color=OTHER, lw=0.7),
               capprops=dict(color=OTHER, lw=0.7), zorder=1)
    jit = np.linspace(-0.12, 0.12, len(v))
    for j, (y, k) in zip(jit, zip(v, kept)):
        ax.scatter(x + j, y, s=14 if k else 9, color=KEPT if k else OTHER, lw=0, zorder=3 if k else 2)


logs = {f"{d}/{k}": json.load(open(p)) for (d, k, _), p in zip(FITS, sm.input.logs)}
ROB = sm.input.get("robustness")
H_ABC, H_D = 2.7, (2.4 if ROB else 0.0)            # panels A-C in one compact row; D below them
H = H_ABC + H_D
fig = plt.figure(figsize=(7.2, H))
G = GridSpec(2, 2, figure=fig, height_ratios=[1, 1], width_ratios=[1.15, 1.0],
             hspace=0.55, wspace=0.3, left=0.08, right=0.98, top=1 - 0.4 / H,
             bottom=(H_D + 0.62) / H)
ax_a = fig.add_subplot(G[:, 0])
numbers = {}
for i, (d, kind, label) in enumerate(FITS):
    log = logs[f"{d}/{kind}"]
    rows, chosen = log["seeds"], log["chosen_seed"]
    kept = [r["seed"] == chosen for r in rows]
    strip(ax_a, [r["ARI_L0"] for r in rows], kept, i)
    numbers[f"{d}/{kind}"] = dict(
        chosen_seed=chosen, ARI_L0={r["seed"]: round(r["ARI_L0"], 3) for r in rows},
        n_L0={r["seed"]: r["layer_sizes"][0] for r in rows},
        loss_spread_pct=round(100 * (max(r["final_loss"] for r in rows) / min(r["final_loss"] for r in rows) - 1), 2))
ax_a.set_xticks(range(len(FITS)), [lab for _, _, lab in FITS], fontsize=5.6)
ax_a.set_xlim(-0.6, len(FITS) - 0.4)
for side in ("top", "right"):
    ax_a.spines[side].set_visible(False)
ax_a.set_ylim(0, 1)
ax_a.set_ylabel("L0 cell-type ARI", labelpad=1)
ax_a.scatter([], [], color=KEPT, s=14, label="kept (lowest loss)")
ax_a.scatter([], [], color=OTHER, s=9, label="other seeds")
ax_a.legend(frameon=False, fontsize=5.6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
            handletextpad=0.1, columnspacing=0.6)

# C: one fit, per layer. Columns are seed<s>_<layer> (rule select_seed) or nobatch_seed<s>_<layer> (the paper's log).
A = pd.read_csv(sm.input.assignments, index_col=0).astype(str)
A.columns = [re.sub(r"^.*?(seed\d+_)", r"\1", c) for c in A.columns]
ann = pd.read_csv(sm.input.annotations, index_col=0)
ct = ann["seurat_annotations"].reindex(A.index).astype(str).to_numpy()
seeds = sorted({int(c.split("seed")[1].split("_")[0]) for c in A.columns})
layers = sorted({c.rsplit("_", 1)[1] for c in A.columns}, key=lambda s: int(s[1:]))
# seeds end with different depths: compare the layers every seed has with more than one factor
layers = [ln for ln in layers if all(f"seed{s}_{ln}" in A and A[f"seed{s}_{ln}"].nunique() > 1 for s in seeds)]
ax_c = fig.add_subplot(G[:, 1])
pair, vs_type = {}, {}
for j, ln in enumerate(layers):
    p = [adjusted_rand_score(A[f"seed{s}_{ln}"], A[f"seed{t}_{ln}"]) for s, t in itertools.combinations(seeds, 2)]
    pair[ln] = p
    ax_c.scatter(np.full(len(p), j) - 0.12, p, s=8, color=OTHER, lw=0)
    v = [adjusted_rand_score(ct, A[f"seed{s}_{ln}"]) for s in seeds]
    vs_type[ln] = v
    ax_c.scatter(np.full(len(v), j) + 0.12, v, s=8, color=KEPT, lw=0, marker="D")
ax_c.set_xticks(range(len(layers)), [f"layer {ln[1:]}" for ln in layers])
ax_c.set_ylim(0, 1)
ax_c.set_ylabel("ARI", labelpad=1)
ax_c.set_title(f"3k PBMCs with {WORDS.get(len(seeds), len(seeds))} seeds", fontsize=6.5, pad=2)
ax_c.scatter([], [], s=8, color=OTHER, label="between pairs of seeds")
ax_c.scatter([], [], s=8, color=KEPT, marker="D", label="each seed vs cell types")
ax_c.legend(frameon=False, fontsize=5.6, loc="lower left", handletextpad=0.1)
for side in ("top", "right"):
    ax_c.spines[side].set_visible(False)
numbers["pbmcs3k_between_seeds"] = {ln: [round(x, 3) for x in v] for ln, v in pair.items()}
numbers["pbmcs3k_vs_cell_types"] = {ln: [round(x, 3) for x in v] for ln, v in vs_type.items()}
for a, letter in ((ax_a, "A"), (ax_c, "B")):
    bb = a.get_position()
    fig.text(bb.x0 - 0.06, bb.y1 + 0.17 / H, letter, fontsize=10, fontweight="bold")


# D: the other methods of the benchmark with the same five seeds, scDEF's from panel C's fit
def panel_d(rob):
    from _benchmark import style
    match = f"L{int(sm.params.robustness_layer)}"
    others = list(rob["methods"])
    rows = ["scDEF"] + others
    label = {m: style.METHOD_LABELS.get(m, m) for m in rows}
    color = {m: style.METHOD_COLORS[m] for m in rows}
    top, bottom = (H_D - 0.3) / H, 0.5 / H
    GD = GridSpec(1, 2, figure=fig, left=0.08, right=0.98, top=top, bottom=bottom, wspace=0.12)
    axes = [None] + [fig.add_subplot(GD[0, j]) for j in range(2)]   # axes[0] is not drawn
    sizes = {m: rob["methods"][m]["levels"][0]["n_clusters"] for m in others}
    msize = {m: rob["methods"][m]["matched"][match]["n_clusters"] for m in others}

    def strip(ax, i, values, m):
        """A box over the pairs of seeds in the colour of the method, as the boxes of Figure 2."""
        style.box(ax, np.asarray(values, float), i, color[m], width=0.6)

    def n_text(ax, i, n):
        n = sorted(set(int(x) for x in n.values())) if isinstance(n, dict) else [int(n)]
        txt = str(n[0]) if len(n) == 1 else f"{n[0]}-{n[-1]}"
        ax.text(1.02, i, txt, fontsize=5.6, color=fc.MUTED, va="center", ha="left", transform=ax.get_yaxis_transform(),
                clip_on=False)

    # D2, D3: between pairs of seeds, at the finest level and at the level matched to scDEF's layer
    for ax, key, title in ((axes[1], "finest", "finest level"),
                           (axes[2], match, f"level closest in size\nto scDEF's layer {match[1:]}")):
        for i, m in enumerate(rows):
            if m == "scDEF":
                v, n = pair["L0" if key == "finest" else match], (n_l0 if key == "finest" else n_match)
            else:
                rec = rob["methods"][m]
                v = rec["finest"]["pairs"] if key == "finest" else rec["matched"][match]["pairs"]
                n = sizes[m] if key == "finest" else msize[m]
            strip(ax, i, v, m)
        ax.set_title(title, fontsize=6.5, pad=2)
    for j, ax in enumerate(axes[1:]):
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_xticks(range(len(rows)), [label[m] for m in rows], rotation=45, ha="right", rotation_mode="anchor")
        if j == 0:
            ax.set_ylabel("ARI between pairs of seeds", labelpad=1)
        else:
            ax.set_yticklabels([])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # no numbers of clusters on the right and no note on the seeds of PCA; the numbers file keeps them
    bb = axes[1].get_position()
    fig.text(bb.x0 - 0.06, bb.y1 + 0.17 / H, "C", fontsize=10, fontweight="bold")
    numbers["pbmcs3k_other_methods"] = dict(
        seeds=rob["seeds"], matched_layer=match, summary=rob["summary"],
        cell_type_ari={m: rob["methods"][m]["cell_type_ari"] for m in others},
        between_seeds_finest={m: [round(x, 3) for x in rob["methods"][m]["finest"]["pairs"]] for m in others},
        between_seeds_matched={m: [round(x, 3) for x in rob["methods"][m]["matched"][match]["pairs"]]
                               for m in others},
        finest_level={m: rob["methods"][m]["finest"]["level"] for m in others},
        matched_level={m: rob["methods"][m]["matched"][match]["level"] for m in others})


if ROB:
    if sm.params.robustness_fit != sm.params.cfg["between_seeds"]:
        raise ValueError("panel D compares the other methods with panel C's fit: "
                         f"{sm.params.robustness_fit} is not {sm.params.cfg['between_seeds']}")
    rob = json.load(open(ROB))
    l0 = {r["seed"]: r["ARI_L0"] for r in logs[sm.params.robustness_fit]["seeds"]}
    vs_l0 = list(l0.values())
    n_l0 = {s: A[f"seed{s}_L0"].nunique() for s in seeds}
    n_match = {s: A[f"seed{s}_L{int(sm.params.robustness_layer)}"].nunique() for s in seeds}
    panel_d(rob)
fc.save(fig, sm.output.pdf, sm.output.png, dpi=400)
fc.write_json(numbers, sm.output.numbers)
print("wrote", sm.output.pdf)
