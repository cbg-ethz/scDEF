"""Measures of healthy and tumor colon epithelium integrated across patients:

(1) fraction of the genes differentially expressed between tumor and normal (Wilcoxon on log-normalized counts, BH
    q < q and |log2FC| > log2fc, pooled);
(3) per scDEF layer, the factor whose normalized cell weight has the largest AUC for tumor against normal, and that AUC;
(4) for that factor, the number of genes that make up half of its gene weight (Psi of the layer).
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
from sklearn.metrics import roc_auc_score  # noqa: E402

from _benchmark import analyses_factors as af  # noqa: E402
from _benchmark import models  # noqa: E402

cfg = sm.params.cfg
a = sc.read_h5ad(sm.input.data)
y = (a.obs["class"].to_numpy() == "tumour").astype(int)
res = {}
# 1. density of the difference
a.obs["class"] = a.obs["class"].astype("category")
sc.tl.rank_genes_groups(a, "class", groups=["tumour"], reference="normal", method="wilcoxon", n_genes=a.n_vars)
r = sc.get.rank_genes_groups_df(a, "tumour")
sig = (r.pvals_adj < float(cfg["q"])) & (r.logfoldchanges.abs() > float(cfg["log2fc"]))
res["de"] = dict(n_genes=int(len(r)), n_de=int(sig.sum()), share=float(sig.mean()),
                 n_de_up_in_tumour=int((sig & (r.logfoldchanges > 0)).sum()),
                 n_de_up_in_normal=int((sig & (r.logfoldchanges < 0)).sum()),
                 n_q05=int((r.pvals_adj < 0.05).sum()))
r.to_csv(sm.output.de_genes, index=False)
# 3 and 4: the best single factor of each layer
m = models.load(fc.model_dir(sm.input.fitted), sm.input.data, "batch")
if list(m.adata.obs_names) != list(a.obs_names):
    raise RuntimeError("cell order")
rows, layers = [], {}
for i, ln in enumerate(m.layer_names):
    keep = np.asarray(m.factor_lists[i], dtype=int)
    z = np.asarray(m.pmeans[f"{ln}z"])[:, keep]
    z = z / np.maximum(z.sum(1, keepdims=True), 1e-12)
    # a layer with one factor has a constant normalized weight: AUC undefined (reported as NaN)
    aucs = np.array([roc_auc_score(y, z[:, k]) if z.shape[1] > 1 else np.nan for k in range(z.shape[1])])
    P = af.psi(m, i)
    names = list(m.factor_names[i])
    for k in range(z.shape[1]):
        p = np.sort(P[k])[::-1]
        n_half = int(np.searchsorted(np.cumsum(p), 0.5 * p.sum()) + 1)
        rows.append(dict(layer=i, factor=names[k], auc_tumour=float(aucs[k]), n_genes_half=n_half,
                         n_cells_assigned=int((z.argmax(1) == k).sum())))
    k = int(np.nanargmax(aucs)) if z.shape[1] > 1 else 0
    kd = int(np.nanargmax(np.abs(aucs - 0.5))) if z.shape[1] > 1 else 0
    layers[i] = dict(n_factors=int(z.shape[1]), factor=names[k], auc=float(aucs[k]),
                     n_genes_half=[r_["n_genes_half"] for r_ in rows if r_["layer"] == i][k],
                     n_genes=int(P.shape[1]), best_either_direction=dict(factor=names[kd], auc=float(aucs[kd])))
res["best_factor"] = layers
res["definitions"] = dict(best_factor="largest AUC of the normalised cell weight for tumour (higher in tumour)",
                          n_genes_half="smallest number of genes whose Psi sums to >= half of the factor's total Psi")
json.dump(res, open(sm.output.measures, "w"), indent=1)
pd.DataFrame(rows).to_csv(sm.output.factors, index=False)
print(json.dumps(res, indent=1))
