"""The colorectal case study: 1,000 cells from each of 23 patients, the scDEF model with the patients as batch
annotations, its decomposition with layer 2 fixed, and the other methods of the real-data benchmark.

Tumor cells are those annotated with a consensus molecular subtype; the shared cell types are the T, B, myeloid and
stromal cells. The group of a cell at a layer of scDEF is the factor it is assigned to (the model's obs columns).
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

PATIENT = "Batch"                 # the columns of the benchmark input
CELL_TYPE = "Cell types"
COARSE_TYPE = "Coarse cell types"


def load_data(benchmark_input, prepared):
    """The prepared data with the patient and cell-type columns of the benchmark input."""
    import anndata as ad

    from . import models
    inp = ad.read_h5ad(benchmark_input)
    a = models.read_prepared(prepared)
    if list(a.obs_names.astype(str)) != list(inp.obs_names.astype(str)):
        raise ValueError(f"{prepared} and {benchmark_input} have different cells")
    for k in (CELL_TYPE, COARSE_TYPE, PATIENT):
        a.obs[k] = inp.obs[k].to_numpy()
    return a


def tumour_mask(obs, tumour_types):
    return obs[CELL_TYPE].astype(str).isin(list(tumour_types)).to_numpy()


def shared_type(obs, shared_types):
    """The short name of the shared cell type of each cell ({coarse type: short name}), None for the other cells."""
    return np.array([shared_types.get(c) for c in obs[COARSE_TYPE].astype(str)], dtype=object)


def patients(obs):
    return np.asarray(obs[PATIENT]).astype(str)


def patient_colors(names):
    """One color per patient: tab20, then five of tab20b."""
    import matplotlib
    import matplotlib.pyplot as plt
    cols = list(plt.get_cmap("tab20").colors) + [plt.get_cmap("tab20b").colors[i] for i in (0, 4, 8, 12, 16)]
    return {p: matplotlib.colors.to_hex(cols[i]) for i, p in enumerate(names)}


# ----------------------------------------------------------------------------- measures


def purity(groups, labels):
    """Cell-weighted mean over groups of the fraction of a group's cells with its most common label."""
    t = pd.crosstab(np.asarray(groups).astype(str), np.asarray(labels).astype(str)).to_numpy()
    return float(t.max(1).sum() / t.sum())


def patient_ari(clusters, patient, tumour, cell_type, types):
    """The adjusted Rand index between clusters and patients within the tumor cells, and within each shared cell
    type (``types``, in order) with its mean."""
    c = np.asarray(clusters).astype(str)
    by_type = {t: float(adjusted_rand_score(patient[cell_type == t], c[cell_type == t])) for t in types}
    return dict(n_clusters=int(len(np.unique(c))), tumour_ari=float(adjusted_rand_score(patient[tumour], c[tumour])),
                shared_ari=float(np.mean(list(by_type.values()))), shared_ari_by_type=by_type)


def leiden(method, latent, scoring, resolution):
    """Leiden clusters of a representation, as the batch ARI of the real-data benchmark."""
    from . import evaluation
    X = evaluation.protocol_representation(method, latent, set(scoring["proportion_methods"]))
    return evaluation._leiden(X, [resolution], scoring)[0][1]


def method_levels(method_dir, obs_names):
    """The saved level assignments of another method, finest first as saved."""
    raw = json.load(open(os.path.join(method_dir, "outputs.json")))
    if list(raw["obs_names"]) != list(obs_names):
        raise ValueError(f"{method_dir}: the cells differ from the prepared data")
    return [np.asarray(a).astype(str) for a in raw["assignments"]]


def fine_coarse(sizes, target):
    """The finest level and the level whose number of groups is closest to ``target``."""
    return int(np.argmax(sizes)), int(np.argmin([abs(s - target) for s in sizes]))


# ----------------------------------------------------------------------------- the hierarchy of scDEF


def layer_groups(m, k):
    return m.adata.obs[m.layer_names[k]].astype(str).to_numpy()


def tree_parent(m, k):
    """{layer-(k-1) factor: its layer-k parent by largest W}, the tree that make_graph draws."""
    from scdef.tools.factor import _kept_layer_w
    w = _kept_layer_w(m, k)
    return {f: m.factor_names[k][int(i)] for f, i in zip(m.factor_names[k - 1], np.argmax(w, axis=0))}


def tumour_branch(m, tumour):
    """{layer: factors} of the branch under the L2 factor of most tumor cells, layers 2, 1 and 0."""
    l2 = str(pd.Series(layer_groups(m, 2)[tumour]).value_counts().index[0])
    par1, par2 = tree_parent(m, 1), tree_parent(m, 2)
    b1 = [f for f in m.factor_names[1] if par2.get(f) == l2]
    b0 = [f for f in m.factor_names[0] if par1.get(f) in b1]
    return {2: [l2], 1: b1, 0: b0}


def patient_specific(m, mask, factors, rule, k):
    """The layer-``k`` factors in ``factors``, counted over the cells of ``mask``, by the patient-specific rule of the
    HGSOC data (figures_hgsoc.batch_specific_by_rate; ``rule``: use_share, min_ratio, min_patient_cells, min_cells)."""
    from . import figures_hgsoc
    df = figures_hgsoc.batch_specific_by_rate(m, PATIENT, float(rule["use_share"]), float(rule["min_ratio"]),
                                              int(rule["min_patient_cells"]), int(rule["min_cells"]), k=k, mask=mask)
    rows = [dict(factor=r["factor"], n=int(r["n"]), patient=r["batch"], rate=round(float(r["rate"]), 3),
                 rate_second=round(float(r["rate_second"]), 3), ratio=round(float(r["ratio"]), 2),
                 specific=bool(r["specific"]))
            for r in df[df["factor"].isin(set(factors))].to_dict("records")]
    return dict(rows=rows, n_specific=sum(r["specific"] for r in rows), n_factors=len(rows))
