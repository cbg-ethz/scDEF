"""Which groups each simulated programme reaches through the edges of scDEF's graph (rule analysis_programme_edges;
Supplementary Figure sims_programme_example).

For each programme, the factor (any layer) whose top genes, ranked by the factor's share of their gene scores as in
Figure 2 C, best match the programme's genes; its edges are its weights W from the parents in the layer above,
normalised to sum to one (what scd.pl.programmes draws). Each parent is described by the middle groups of the cells
assigned to it at its layer (by the mean normalised cell weight of each group when no cell is assigned to it). The
edge profile of the programme is the edge-weighted sum of its parents' profiles, and its reach is the number of middle
groups with at least half of the largest value, the rule of panel C; the tree reach is the same for the parent with
the largest edge alone (the tree); the true reach is the number of middle groups in which the programme is active.

Not the mean normalised cell weight of each parent per group with at least 10% of the profile (scd.pl.programmes'
edge threshold): by that, every programme reaches all four middle groups, because every factor keeps some weight in
every group.
"""
import json
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _benchmark import analyses_factors as af  # noqa: E402
from _benchmark import models  # noqa: E402

REACH_MIN = 0.5       # a middle group is reached with at least half of the largest value of the profile


def reach(profile):
    return int((profile >= REACH_MIN * profile.max()).sum()) if profile.max() > 0 else 0


cfg = sm.params.cfg
ng = int(cfg["genes_per_programme"])
rows = []
for ds in sm.params.ids:
    d = sm.params.dirs[ds]
    truth = json.load(open(os.path.join(d, "truth.json")))
    act = np.load(os.path.join(d, "activity.npy"))
    m = models.load(os.path.join(sm.params.edge_dir, ds, "model"), os.path.join(d, "scdef_input.h5ad"))
    obs = m.adata.obs
    mid = obs["GroupB"].astype(str).to_numpy()
    groups = sorted(np.unique(mid))
    var = np.asarray(m.adata.var_names).astype(str)
    comps = []                                      # (layer, column, name, top genes)
    for i in range(m.n_layers):
        names = list(m.factor_names[i])
        P = af.psi(m, i)
        sh = P / np.maximum(P.sum(0, keepdims=True), 1e-12)
        for j, name in enumerate(names):
            comps.append((i, j, name, list(var[np.argsort(sh[j])[::-1][:ng]])))
    profiles = {}
    for i in range(m.n_layers):
        keep = np.asarray(m.factor_lists[i], dtype=int)
        z = np.asarray(m.pmeans[f"{m.layer_names[i]}z"])[:, keep]
        z = z / np.maximum(z.sum(1, keepdims=True), 1e-12)
        soft = np.array([z[mid == g].mean(0) for g in groups])           # groups x factors
        soft = soft / np.maximum(soft.sum(0, keepdims=True), 1e-12)
        lab = obs[m.layer_names[i]].astype(str).to_numpy() if m.layer_names[i] in obs else np.array([""] * len(obs))
        hard = soft.copy()
        for k, fname in enumerate(m.factor_names[i]):
            cells = lab == str(fname)
            if cells.any():
                hard[:, k] = [(mid[cells] == g).mean() for g in groups]
        profiles[i] = hard
    sim = sm.params.similarity[ds]
    for p, name in enumerate(truth["programs"]):
        G = {g for g, q in truth["gene_program"].items() if q == name}
        prec = [len(set(c[3]) & G) / ng for c in comps]
        b = int(np.argmax(prec))
        i, j, fac, _ = comps[b]
        a_mid = pd.Series(act[:, p]).groupby(mid).mean().reindex(groups).to_numpy()
        row = dict(id=ds, similarity=sim, program=name, factor=fac, layer=i, gene_precision=prec[b],
                   true_reach=int((a_mid > 0).sum()))
        if i + 1 < m.n_layers:
            w = np.asarray(af.kept_layer_w(m, i + 1))[:, j]
            w = w / max(w.sum(), 1e-12)
            edge_profile = profiles[i + 1] @ w
            parents = list(m.factor_names[i + 1])
            k = int(np.argmax(w))
            row.update(reach=reach(edge_profile), tree_reach=reach(profiles[i + 1][:, k]),
                       n_parents=int((w >= 0.1).sum()), tree_parent=parents[k],
                       edges=json.dumps({parents[k]: round(float(w[k]), 4) for k in np.argsort(w)[::-1] if w[k] >= 0.01}),
                       edge_profile=json.dumps(dict(zip(groups, np.round(edge_profile, 4).tolist()))))
        rows.append(row)
    print(ds, "done", flush=True)
pd.DataFrame(rows).to_csv(sm.output.csv, index=False)
