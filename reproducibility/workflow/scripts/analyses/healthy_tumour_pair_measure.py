"""Tumour epithelium of one patient against normal epithelium of another, as two batches that coincide with the tissue,
fitted with and without batch annotations (rule analysis_healthy_tumour_pair):

(1) share of the genes differentially expressed between tumour and normal (Wilcoxon on log-normalised counts, BH
    q < q and |log2FC| > log2fc), as in healthy_tumour_measure.py;
(2) for each model and layer, the factor whose normalised cell weight has the largest AUC for tumour against normal,
    that AUC, the largest AUC in either direction, and the number of factors whose assigned cells are at least 90%
    from one tissue;
(3) for the model with batch annotations, the log2 ratio of the per-batch gene scaling, tumour to normal, and its
    Spearman correlation with the log2 fold change of tumour against normal, over all genes and over the DE genes.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import scdef as scd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from _benchmark import analyses_factors as af  # noqa: E402
from _benchmark import models  # noqa: E402

cfg = sm.params.cfg
a = sc.read_h5ad(sm.input.data)
y = (a.obs["class"].to_numpy() == "tumour").astype(int)
res = dict(cells={k: int(v) for k, v in a.obs["class"].value_counts().items()},
           patients={c: sorted(map(str, a.obs.loc[a.obs["class"] == c, "patient"].unique()))
                     for c in ("tumour", "normal")})
# 1. density of the difference
a.obs["class"] = a.obs["class"].astype("category")
sc.tl.rank_genes_groups(a, "class", groups=["tumour"], reference="normal", method="wilcoxon", n_genes=a.n_vars)
r = sc.get.rank_genes_groups_df(a, "tumour").set_index("names")
sig = (r.pvals_adj < float(cfg["q"])) & (r.logfoldchanges.abs() > float(cfg["log2fc"]))
res["de"] = dict(n_genes=int(len(r)), n_de=int(sig.sum()), share=float(sig.mean()),
                 n_de_up_in_tumour=int((sig & (r.logfoldchanges > 0)).sum()),
                 n_de_up_in_normal=int((sig & (r.logfoldchanges < 0)).sum()))
genes = pd.DataFrame(dict(log2fc=r.logfoldchanges, pvals_adj=r.pvals_adj, de=sig))

rows = []
for kind in ("nobatch", "batch"):
    m = models.load(fc.model_dir(getattr(sm.input, kind)), sm.input.data, kind)
    if list(m.adata.obs_names) != list(a.obs_names):
        raise RuntimeError("cell order")
    layers = {}
    for i, ln in enumerate(m.layer_names):
        keep = np.asarray(m.factor_lists[i], dtype=int)
        z = np.asarray(m.pmeans[f"{ln}z"])[:, keep]
        z = z / np.maximum(z.sum(1, keepdims=True), 1e-12)
        # a layer with one factor has a constant normalised weight: AUC undefined (reported as NaN)
        aucs = np.array([roc_auc_score(y, z[:, k]) if z.shape[1] > 1 else np.nan for k in range(z.shape[1])])
        P = af.psi(m, i)
        names = list(m.factor_names[i])
        assigned = z.argmax(1)
        n_pure = 0
        for k in range(z.shape[1]):
            p = np.sort(P[k])[::-1]
            n_half = int(np.searchsorted(np.cumsum(p), 0.5 * p.sum()) + 1)
            cells = assigned == k
            frac_tumour = float(y[cells].mean()) if cells.any() else np.nan
            n_pure += int(cells.any() and max(frac_tumour, 1 - frac_tumour) >= 0.9)
            rows.append(dict(kind=kind, layer=i, factor=names[k], auc_tumour=float(aucs[k]), n_genes_half=n_half,
                             n_cells_assigned=int(cells.sum()), frac_tumour=frac_tumour))
        if z.shape[1] > 1:
            k, kd = int(np.nanargmax(aucs)), int(np.nanargmax(np.abs(aucs - 0.5)))
            layers[i] = dict(n_factors=int(z.shape[1]), n_factors_one_tissue=n_pure, factor=names[k],
                             auc=float(aucs[k]), best_either_direction=dict(factor=names[kd], auc=float(aucs[kd])))
        else:
            layers[i] = dict(n_factors=1, n_factors_one_tissue=n_pure, factor=names[0], auc=float("nan"))
    res[kind] = dict(layer_sizes=[len(f) for f in m.factor_lists], best_factor=layers)
    if kind == "batch":
        lr = scd.tl.get_batch_specific_genes_from_gene_scale(m)["tumour"]
        genes["gene_scale_log2_ratio"] = lr.reindex(genes.index)
        ok = genes["gene_scale_log2_ratio"].notna()
        rho_all = spearmanr(genes.loc[ok, "log2fc"], genes.loc[ok, "gene_scale_log2_ratio"])[0]
        d = ok & genes["de"]
        rho_de = spearmanr(genes.loc[d, "log2fc"], genes.loc[d, "gene_scale_log2_ratio"])[0]
        same_sign = float((np.sign(genes.loc[d, "log2fc"]) == np.sign(genes.loc[d, "gene_scale_log2_ratio"])).mean())
        res["gene_scale"] = dict(spearman_all_genes=float(rho_all), spearman_de_genes=float(rho_de),
                                 de_same_sign=same_sign,
                                 median_abs_log2_ratio_de=float(genes.loc[d, "gene_scale_log2_ratio"].abs().median()),
                                 median_abs_log2fc_de=float(genes.loc[d, "log2fc"].abs().median()))
res["definitions"] = dict(best_factor="largest AUC of the normalised cell weight for tumour (higher in tumour)",
                          n_factors_one_tissue="factors whose assigned cells (largest normalised weight) are at least "
                                               "90% tumour or 90% normal",
                          gene_scale_log2_ratio="log2 of the per-batch gene scaling, tumour batch to normal batch")
json.dump(res, open(sm.output.measures, "w"), indent=1)
pd.DataFrame(rows).to_csv(sm.output.factors, index=False)
genes.to_csv(sm.output.genes)
print(json.dumps(res, indent=1))
