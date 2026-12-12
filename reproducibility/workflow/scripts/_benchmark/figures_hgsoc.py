"""The HGSOC data and models as the HGSOC figures and analyses read them:
patients ordered by their number of cells, the two treatment phases, and the colours of both."""
import matplotlib.pyplot as plt
import pandas as pd

from .figures_common import BATCH_COLORS


def treatment_colors(phases):
    return dict(zip(phases, BATCH_COLORS))


def data(prepared, phases):
    """The prepared HGSOC cells with patients ordered by size and the treatment phases in the given order."""
    from . import models
    a = models.read_prepared(prepared)
    order = a.obs["patient_id"].value_counts().index.tolist()
    a.obs["patient_id"] = pd.Categorical(a.obs["patient_id"].astype(str), categories=order)
    a.obs["treatment_phase"] = pd.Categorical(a.obs["treatment_phase"].astype(str), categories=list(phases))
    return a


def patient_colors(patients):
    cmap = plt.get_cmap("tab20")
    return {p: plt.matplotlib.colors.to_hex(cmap((2 * i) % 20 + (i // 10))) for i, p in enumerate(patients)}


def load(model_dir, a, kind, pcol, phases):
    """A HGSOC model with the patient and phase annotations, their colours and the confident signatures."""
    import scdef as scd
    from . import models
    m = models.load(model_dir, a, kind)
    obs = m.adata.obs
    for k in ("patient_id", "treatment_phase"):
        obs[k] = pd.Categorical(a.obs.loc[obs.index, k].astype(str), categories=a.obs[k].cat.categories)
    tcol = treatment_colors(phases)
    m.adata.uns["patient_id_colors"] = [pcol[p] for p in obs["patient_id"].cat.categories]
    m.adata.uns["treatment_phase_colors"] = [tcol[t] for t in phases]
    scd.tl.set_confident_signatures(m)
    return m


def within_patient_enrichment(m, k, phases, min_phase, min_cells, log2_fc, use_share=None):
    """The Methods rule for treatment enrichment at layer ``k``: per patient with at least ``min_phase`` cells of each
    phase, log2 of the post-NACT over the treatment-naive fraction of the patient's cells that use each factor
    (0.5-cell pseudocount), for factors used by at least ``min_cells`` of the patient's cells. A cell uses every factor
    with more than ``use_share`` of its normalized layer-``k`` weight, so that it can count towards several; without
    ``use_share``, it counts towards the factor it is assigned to (hard labels). Returns the log2 ratios
    (factors x patients) and, per factor, the patients tested and those at least ``log2_fc`` up or down. ``phases``
    is (naive, post). Used by scripts/analyses/hgsoc_treatment.py (the Results on Figure 6) and by the programmes plot
    of the decomposition (scripts/figures/hgsoc.py, Supplementary Figure S33), so that both use one rule."""
    import numpy as np
    naive, post = phases
    obs = m.adata.obs
    names = [str(f) for f in m.factor_names[k]]
    if use_share is None:
        col = obs[m.layer_names[k]].astype(str).to_numpy()
        use = np.stack([col == f for f in names], axis=1)
    else:
        z = np.asarray(m.pmeans[f"{m.layer_names[k]}z"])[:, m.factor_lists[k]]
        use = z / z.sum(1, keepdims=True) > use_share
    use = pd.DataFrame(use, index=obs.index, columns=names)
    ph = obs["treatment_phase"].astype(str)
    rows = {}
    for p, o in obs.groupby("patient_id", observed=True):
        n = o["treatment_phase"].value_counts()
        if n.min() < min_phase or len(n) < 2:
            continue
        ct = pd.DataFrame({t: use.loc[o.index[(ph[o.index] == t).to_numpy()]].sum() for t in phases})
        share = (ct + 0.5) / (n[list(phases)].to_numpy() + 0.5)
        lfc = np.log2(share[post] / share[naive])
        rows[p] = lfc.where(ct.sum(axis=1) >= min_cells)
    used = use.sum()
    lfc = pd.DataFrame(rows).reindex([f for f in names if used[f] > 0])
    summary = pd.DataFrame({"tested": lfc.notna().sum(axis=1), "up": (lfc >= log2_fc).sum(axis=1),
                            "down": (lfc <= -log2_fc).sum(axis=1),
                            "post_share": use[(ph == post).to_numpy()].sum() / used.where(used > 0),
                            "n_cells": used}).reindex(lfc.index)
    return lfc, summary


def batch_specific_by_rate(m, key, use_share, min_ratio, min_batch_cells, min_cells, k=0, mask=None):
    """Batch-specific layer-``k`` factors by the rate of use in each batch. A cell uses
    every factor with more than ``use_share`` of its normalized layer-``k`` weight; for each factor with at least
    ``min_cells`` assigned cells, the fraction of the cells of each batch (``obs[key]``, batches with at least
    ``min_batch_cells`` cells) that use it; the factor is specific to the batch with the highest fraction if that is at
    least ``min_ratio`` times the second highest. Rates compare batches of different sizes on one scale, and comparing
    the top batch with the next one does not penalize data with many batches, as the composition of the using cells
    does. Returns one row per factor with at least ``min_cells`` cells: factor, n (assigned cells), batch (highest
    rate), rate, rate_second, ratio, specific. With ``mask`` (boolean over cells), only those cells are counted, in the
    batch sizes, the rates and the assigned cells (the colorectal tumour cells or shared cell types, so
    that patients with different fractions of a cell type compare on one scale)."""
    import numpy as np
    obs = m.adata.obs
    names = [str(f) for f in m.factor_names[k]]
    z = np.asarray(m.pmeans[f"{m.layer_names[k]}z"])[:, m.factor_lists[k]]
    use = z / z.sum(1, keepdims=True) > use_share
    b = obs[key].astype(str).to_numpy()
    lab = obs[m.layer_names[k]].astype(str).to_numpy()
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        use, b, lab = use[mask], b[mask], lab[mask]
    sizes = pd.Series(b).value_counts()
    batches = [x for x in sizes.index if sizes[x] >= min_batch_cells]
    rows = []
    for j, f in enumerate(names):
        n = int((lab == f).sum())
        if n < min_cells:
            continue
        rate = pd.Series({x: float(use[b == x, j].mean()) for x in batches}).sort_values(ascending=False)
        ratio = rate.iloc[0] / max(rate.iloc[1], 1e-3)
        rows.append(dict(factor=f, n=n, batch=rate.index[0], rate=rate.iloc[0], rate_second=rate.iloc[1],
                         ratio=float(ratio), specific=bool(ratio >= min_ratio)))
    return pd.DataFrame(rows)


def recurrent(summary, direction):
    """Factors enriched overall in ``direction`` ("up": post-NACT, "down": treatment-naive): tested in at least three
    patients, enriched in at least three, and in at least twice as many patients as the opposite direction."""
    s = summary[(summary["tested"] >= 3)]
    other = "down" if direction == "up" else "up"
    return s[(s[direction] >= 3) & (s[direction] >= 2 * s[other])].index.tolist()
