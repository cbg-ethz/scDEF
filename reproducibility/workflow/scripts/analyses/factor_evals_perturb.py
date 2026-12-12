"""Perturbation readout of the programmes (Spectra, Kunes et al. 2024, Fig. 1d): on the interferon data, which component separates stimulated from control cells in each coarse cell type,
and the best single component across all of them.

Components: scDEF factors of every layer of the three fits (cell scores = posterior mean weights, genes by the readout);
NMF, scHPF and f-scLVM factors; PCA components (either sign); Leiden clusters on PCA or Harmony with their Wilcoxon
scores (cell score = membership). The annotation (condition, coarse cell types) is the benchmark input's.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json  # noqa: E402

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from _benchmark import analyses_factors as af  # noqa: E402
from _benchmark import models  # noqa: E402

cfg = sm.params.cfg
readout = sm.wildcards.readout
isg = set(sm.params.isg)
inp = ad.read_h5ad(sm.input.benchmark_input, backed="r")
obs = list(inp.obs_names)
stim = (inp.obs["Batch"].astype(str) == cfg["stimulated"]).to_numpy()
ctype = inp.obs["Coarse cell types"].astype(str).to_numpy()
types = [t for t in sorted(set(ctype))
         if min(((ctype == t) & stim).sum(), ((ctype == t) & ~stim).sum()) >= int(cfg["min_cells"])]
a = models.read_prepared(sm.input.data)
if list(a.obs_names) != obs:
    raise RuntimeError("the prepared cells are not the benchmark input's, in order")

sets = {}
for (label, kind), token in zip(cfg["kinds"].items(), sm.input.models):
    m = models.load(fc.model_dir(token), a, kind)
    layers, _ = af.scdef_components(m, readout, n_rank=int(sm.params.n_rank))
    sets[label] = [c for v in layers.values() for c in v]
    for ln, v in layers.items():
        sets[f"{label} | {ln}"] = v
for meth, d in zip(cfg["methods"], sm.params.method_dirs):
    sets[af.CLUSTER_METHODS.get(meth, meth)] = af.method_components(d, meth, obs)
pca_dir = sm.params.method_dirs[list(cfg["methods"]).index("PCA")]
pca = np.load(os.path.join(pca_dir, "latent0.npy"))
o = json.load(open(os.path.join(pca_dir, "outputs.json")))
pca = pca[pd.Index(o["obs_names"]).get_indexer(obs)]
sets["PCA components"] = [(f"PC{k + 1}", None, pca[:, k]) for k in range(pca.shape[1])]

rows, best = [], []
for setname, comps in sets.items():
    signless = setname == "PCA components"
    for label, genes, s in comps:
        auc = {}
        for t in types:
            sel = ctype == t
            v = roc_auc_score(stim[sel], s[sel])
            auc[t] = max(v, 1 - v) if signless else v
        top = genes[:50] if genes else []
        rows.append(dict(set=setname, component=label, **{f"AUC {t}": auc[t] for t in types},
                         min_auc=min(auc.values()), mean_auc=float(np.mean(list(auc.values()))),
                         isg_in_top50=len(set(top) & isg), top10=" ".join(top[:10])))
df = pd.DataFrame(rows)
df.to_csv(sm.output.components, index=False)
for setname, g in df.groupby("set", sort=False):
    b = g.loc[g.min_auc.idxmax()]
    best.append(dict(set=setname, n_components=len(g),
                     **{f"best per type {t}": round(g[f'AUC {t}'].max(), 3) for t in types},
                     best_single=b.component, single_min=round(b.min_auc, 3), single_mean=round(b.mean_auc, 3),
                     single_isg=b.isg_in_top50, single_top10=b.top10))
s = pd.DataFrame(best)
s.to_csv(sm.output.summary, index=False)
pd.set_option("display.width", 250)
print("types (>= min_cells per condition):", types)
print(s.drop(columns=["single_top10"]).to_string(index=False))
