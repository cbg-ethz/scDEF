"""Supplementary figure healthy_tumour (supp_healthy_tumour): healthy and tumor colon epithelium integrated across
patients (the measures of rule healthy_tumour_measure).

A per layer, the AUC of the single factor that best separates tumor from normal; B the number of genes that make up
half of that factor's gene weight; C the tumor epithelium of one patient and the normal epithelium of another as two
batches (rule analysis_healthy_tumour_pair): per layer, the AUC of A for the models without and with the tissue as
the batch annotation. The fraction of genes differentially expressed between tumor and normal, a
single number, is given in the caption (it stays in the numbers file); the AUCs
are points on the full range 0 to 1.
Text in the figure is in US spelling, as the paper."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _benchmark import style  # noqa: E402

fc.apply_evals_style()
GREEN = style.METHOD_COLORS["scDEF"]
res = json.load(open(sm.input.measures))
# layers with more than one factor: the root's single factor has no AUC
L = sorted(int(k) for k in res["best_factor"] if res["best_factor"][k]["n_factors"] > 1)
lab = [f"Layer {i}" for i in L]
pair = json.load(open(sm.input.pair))
de = res["de"]                      # the fraction of genes differentially expressed is given in the caption (no panel)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.35]))
fig.subplots_adjust(left=0.08, right=0.99, bottom=0.27, top=0.88, wspace=0.45)


def auc_axis(ax, n):
    """AUC on its full range, chance as a dashed line (bounded measures on their full range)."""
    ax.axhline(0.5, color="0.7", lw=0.5, ls="--", zorder=0)
    ax.set_ylim(0, 1.05); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylabel("Tumor against normal AUC\nof the best single factor")


ax = axs[0]
bf = [res["best_factor"][str(i)]["auc"] for i in L]
ax.plot(range(len(L)), bf, "o-", color=GREEN, ms=3.5, lw=0.8)
auc_axis(ax, len(L))
ax.set_xticks(range(len(L))); ax.set_xticklabels(lab, rotation=45, ha="right")
ax = axs[1]
ng = [res["best_factor"][str(i)]["n_genes_half"] for i in L]
ax.bar(range(len(L)), ng, color=GREEN, width=0.6)
ax.set_xticks(range(len(L))); ax.set_xticklabels(lab, rotation=45, ha="right")
ax.set_ylabel("Genes with half of\nthe gene scores")   # Psi, the gene scores (healthy_tumour_measure.py)
ax.set_ylim(0, max(ng) * 1.05)
ax = axs[2]
LP = sorted(int(k) for k in pair["nobatch"]["best_factor"]
            if pair["nobatch"]["best_factor"][k]["n_factors"] > 1 and pair["batch"]["best_factor"][k]["n_factors"] > 1)
pd_ = {}
for j, (kind, col, name) in enumerate([("nobatch", "0.55", "Without batch annotations"),
                                       ("batch", GREEN, "Tissue as batch annotation")]):
    v = [pair[kind]["best_factor"][str(i)]["auc"] for i in LP]
    pd_[kind] = v
    ax.plot(range(len(LP)), v, "o-", color=col, ms=3.5, lw=0.8, label=name)
auc_axis(ax, len(LP))
ax.set_xticks(range(len(LP))); ax.set_xticklabels([f"Layer {i}" for i in LP], rotation=45, ha="right")
ax.set_title("Tumor and normal\nfrom different patients", fontsize=6.5)
ax.legend(fontsize=5.5, frameon=False, loc="lower left", ncol=1, handlelength=1.5)
for ax_, s_ in zip(axs, "ABC"):
    style.letter(fig, ax_, s_, dx=0.05)
fc.save(fig, sm.output.pdf, sm.output.png, dpi=300)
fc.write_json(dict(de=de, best_factor={str(i): dict(factor=res["best_factor"][str(i)]["factor"], auc=bf[j],
                                                    n_genes_half=ng[j]) for j, i in enumerate(L)},
                  pair=dict(cells=pair["cells"], patients=pair["patients"], de=pair["de"],
                            layers=LP, auc_without_batch=pd_["nobatch"], auc_with_tissue_batch=pd_["batch"],
                            layer_sizes=dict(nobatch=pair["nobatch"]["layer_sizes"], batch=pair["batch"]["layer_sizes"]),
                            gene_scale=pair["gene_scale"])),
              sm.output.numbers)
print("wrote", sm.output.pdf)
