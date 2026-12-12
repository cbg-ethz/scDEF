"""Treatment analysis behind the HGSOC text.

- Layer 2, the shared view the decomposition keeps fixed: per patient, how the layer-2 weights of the cells differ after
  NACT, without hard labels, against labels shuffled within patients; the same under three ways of labeling cells at
  layer 2, and with the mitochondrial read fraction held fixed.
- Layer 0: factors enriched in post-NACT or naive cells within patients, counting the cells that use each factor
  (more than use_share of their normalized layer-0 weight).
- Transition paths between a naive- and a post-enriched factor under a shared ancestor.

Treatment is confounded with patient, so every comparison is made within a patient and counted across patients. The
technical layer-2 factors (config/picks.yaml) are left out only for the kept batch-annotated fit; in other fits the
same names are other factors.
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

import scdef as scd  # noqa: E402
from _benchmark import figures_hgsoc  # noqa: E402

cfg, hcfg = sm.params.cfg, sm.params.hgsoc
TREAT = list(hcfg["phases"])
LAYERS = [int(k) for k in hcfg["layers"]]
MIN_PHASE = int(hcfg["min_phase"])
MIN_CELLS = int(cfg["min_cells"])
LOG2_FC = float(cfg["log2_fc"])
USE_SHARE = float(cfg["use_share"])
POST, NAIVE = TREAT[1], TREAT[0]


def within_patient_enrichment(m, k, by_assignment=False):
    """log2(fraction of post-NACT cells using factor / fraction of naive cells using factor), per factor and patient
    (figures_hgsoc.within_patient_enrichment, shared with the programs plot of the decomposition; by usage).
    ``by_assignment``: the cells assigned to each factor instead, for the label rules."""
    return figures_hgsoc.within_patient_enrichment(m, k, (NAIVE, POST), MIN_PHASE, MIN_CELLS, LOG2_FC,
                                                   None if by_assignment else USE_SHARE)


recurrent = figures_hgsoc.recurrent


def null_recurrent(m, k, n_perm):
    """Recurrent factors found when treatment labels are shuffled within each patient."""
    obs = m.adata.obs
    phase = obs["treatment_phase"].copy()
    rng = np.random.default_rng(0)
    counts = []
    for _ in range(n_perm):
        shuffled = phase.copy()
        for _, idx in obs.groupby("patient_id", observed=True).indices.items():
            shuffled.iloc[idx] = rng.permutation(phase.iloc[idx].to_numpy())
        obs["treatment_phase"] = shuffled
        _, s = within_patient_enrichment(m, k)
        counts.append((len(recurrent(s, "up")), len(recurrent(s, "down"))))
    obs["treatment_phase"] = phase
    c = np.asarray(counts)
    return dict(post_mean=float(c[:, 0].mean()), post_max=int(c[:, 0].max()),
                naive_mean=float(c[:, 1].mean()), naive_max=int(c[:, 1].max()), n_perm=n_perm)


def layer_share(m, k, exclude):
    names = list(m.factor_names[k])
    z = np.asarray(m.pmeans[f"{m.layer_names[k]}z"])[:, m.factor_lists[k]]
    share = z / z.sum(1, keepdims=True)
    keep = [i for i, f in enumerate(names) if f not in exclude]        # technical factors are left out
    return [names[i] for i in keep], share[:, keep]


def upper_layer_shift(m, k, n_perm, min_consistent, exclude=(), same_site=()):
    """Treatment on the shared layer ``k`` without hard labels: per patient (at least MIN_PHASE cells per phase),
    log2 of the mean fraction of each factor in the layer-``k`` weights of the cells, post-NACT over naive."""
    obs = m.adata.obs
    names, share = layer_share(m, k, exclude)
    pat = obs["patient_id"].astype(str).to_numpy()
    ph = obs["treatment_phase"].astype(str).to_numpy()

    def lfc(ph):
        rows = {}
        for p in np.unique(pat):
            mk = pat == p
            if (ph[mk] == POST).sum() >= MIN_PHASE and (ph[mk] == NAIVE).sum() >= MIN_PHASE:
                rows[p] = np.log2(share[mk & (ph == POST)].mean(0) / share[mk & (ph == NAIVE)].mean(0))
        return pd.DataFrame(rows, index=names)

    obs_l = lfc(ph)
    best = np.maximum((obs_l > 0).sum(1), (obs_l < 0).sum(1))
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n_perm):
        sh = ph.copy()
        for p in np.unique(pat):
            mk = np.flatnonzero(pat == p)
            sh[mk] = rng.permutation(ph[mk])
        l = lfc(sh)
        null.append(int((np.maximum((l > 0).sum(1), (l < 0).sum(1)) >= min_consistent).sum()))
    n_obs = int((best >= min_consistent).sum())
    ss = [p for p in obs_l.columns if p in set(same_site)]
    return dict(excluded=list(exclude), same_site_patients=ss,
                higher_after_same_site=(obs_l[ss] > 0).sum(1).to_dict(),
                lower_after_same_site=(obs_l[ss] < 0).sum(1).to_dict(),
                patients=obs_l.columns.tolist(), log2_by_patient=obs_l.round(3).to_dict(),
                higher_after=(obs_l > 0).sum(1).to_dict(), lower_after=(obs_l < 0).sum(1).to_dict(),
                median_log2=obs_l.median(1).round(3).to_dict(), min_consistent=min_consistent,
                n_consistent=n_obs, null_mean=float(np.mean(null)), null_p=float(np.mean(np.array(null) >= n_obs)),
                n_perm=n_perm)


def mito_share(a, cells):
    """The fraction of counts in mitochondrial genes (MT-) of each cell, from the counts of the fitted genes."""
    b = a[cells]
    X = b.layers["counts"] if "counts" in b.layers else b.X
    mt = np.asarray(b.var_names.str.startswith("MT-"))
    tot = np.asarray(X.sum(1)).ravel()
    return np.asarray(X[:, mt].sum(1)).ravel() / np.maximum(tot, 1)


def upper_layer_shift_stratified(m, qc, k, n_bins, min_bin, exclude=()):
    """The layer-``k`` comparison with a per-cell QC covariate held fixed: within each patient, cells are split into
    ``n_bins`` quantile bins of ``qc``, the post-NACT minus naive mean weight fraction is taken in each bin with at least
    ``min_bin`` cells of each phase, and the bins are averaged (weighted by the smaller phase count)."""
    obs = m.adata.obs
    names, share = layer_share(m, k, exclude)
    pat = obs["patient_id"].astype(str).to_numpy()
    ph = obs["treatment_phase"].astype(str).to_numpy()
    rows = {}
    for p in np.unique(pat):
        mk = pat == p
        if min((mk & (ph == t)).sum() for t in TREAT) < MIN_PHASE:
            continue
        edges = np.quantile(qc[mk], np.linspace(0, 1, n_bins + 1)[1:-1])
        b = np.digitize(qc, edges)
        diffs, wts = [], []
        for j in range(n_bins):
            post, naive = mk & (b == j) & (ph == POST), mk & (b == j) & (ph == NAIVE)
            if min(post.sum(), naive.sum()) >= min_bin:
                diffs.append(share[post].mean(0) - share[naive].mean(0)); wts.append(min(post.sum(), naive.sum()))
        if diffs:
            rows[p] = np.average(np.stack(diffs), axis=0, weights=wts)
    d = pd.DataFrame(rows, index=names)
    return dict(n_bins=n_bins, min_bin=min_bin, patients=d.columns.tolist(),
                higher_after=(d > 0).sum(1).to_dict(), lower_after=(d < 0).sum(1).to_dict())


def upper_layer_label_rules(m, k):
    """Within-patient enrichment at layer ``k`` under three ways of labeling cells there.

    Package functions not exported in scd.tl: scdef.tools.factor.{hard,tree}_assignment_name_indices."""
    from scdef.tools.factor import hard_assignment_name_indices, tree_assignment_name_indices
    obs = m.adata.obs
    names = list(m.factor_names[k])
    z = np.asarray(m.pmeans[f"{m.layer_names[k]}z"])[:, m.factor_lists[k]]
    rules = {"tree": tree_assignment_name_indices(m, k), "argmax": hard_assignment_name_indices(m, k),
             "scale-adjusted argmax": np.argmax(z / np.median(z, 0), 1)}
    keep = obs[m.layer_names[k]].copy()
    out = {}
    for rule, idx in rules.items():
        obs[m.layer_names[k]] = pd.Categorical([names[i] for i in idx])
        _, s = within_patient_enrichment(m, k, by_assignment=True)
        out[rule] = dict(post=recurrent(s, "up"), naive=recurrent(s, "down"))
    obs[m.layer_names[k]] = keep
    return out


def transitions(m, sources, targets):
    """Pairs of a naive- and a post-enriched factor under a shared ancestor: among the ancestor's cells, are a
    patient's post-NACT cells closer to the post-enriched factor than its naive cells?"""
    if not sources or not targets:
        return []
    scd.tl.build_transition_paths(m, sources=sources, targets=targets, max_path_len=int(cfg["max_path_len"]),
                                  max_paths_per_pair=int(cfg["max_paths_per_pair"]))
    layer_of = {f: k for k, names in enumerate(m.factor_names) for f in names}

    def rises_then_falls(nodes):
        ls = [layer_of[f] for f in nodes]
        top = int(np.argmax(ls))
        return all(np.diff(ls[:top + 1]) == 1) and all(np.diff(ls[top:]) == -1)

    best = {}
    for p in m.adata.uns["transition_paths"]["paths"]:
        pair = (p["nodes"][0], p["nodes"][-1])
        if pair not in best and rises_then_falls(p["nodes"]):
            best[pair] = p
    m.adata.uns["transition_paths"]["paths"] = list(best.values())
    scd.tl.score_paths(m, paths_key="transition_paths")
    obs = m.adata.obs
    pos = m.adata.obsm["transition_paths_positions"]
    out = []
    for i, p in enumerate(m.adata.uns["transition_paths"]["paths"]):
        ancestor = max(p["nodes"], key=lambda f: layer_of[f])
        on = (obs[m.layer_names[layer_of[ancestor]]].astype(str) == ancestor).to_numpy()
        per = {}
        for pt, o in obs[on].groupby("patient_id", observed=True):
            idx = obs.index.get_indexer(o.index)
            ph = o["treatment_phase"].astype(str).to_numpy()
            if (ph == POST).sum() >= MIN_CELLS and (ph == NAIVE).sum() >= MIN_CELLS:
                per[pt] = {t: round(float(np.median(pos[idx][ph == t, i])), 4) for t in TREAT}
        shift = {k: v[POST] - v[NAIVE] for k, v in per.items()}
        out.append(dict(path_id=int(p.get("path_id", i)), nodes=list(p["nodes"]), ancestor=ancestor,
                        ancestor_layer=m.layer_names[layer_of[ancestor]],
                        n_cells_on_path=int(on.sum()), patients_tested=len(per),
                        patients_post_further=int(sum(v > 0 for v in shift.values())),
                        median_shift_by_patient={k: round(v, 3) for k, v in shift.items()},
                        median_position_by_patient=per))
    return out


a = figures_hgsoc.data(sm.input.data, TREAT)
pcol = figures_hgsoc.patient_colors(list(a.obs["patient_id"].cat.categories))
m = figures_hgsoc.load(sm.params.model_dir, a, sm.params.kind, pcol, TREAT)
label = os.path.basename(os.path.realpath(sm.params.model_dir))
technical = list(sm.params.technical)
fc.check_factors(m, technical, "hgsoc/batch technical")
null = bool(sm.params.null)
res = dict(model=label, thresholds=dict(min_phase=MIN_PHASE, min_cells=MIN_CELLS, log2_fc=LOG2_FC))
patients = a.obs.groupby("patient_id", observed=True)["treatment_phase"].value_counts().unstack()
res["cells_by_patient"] = patients.astype(int).to_dict("index")
for k in LAYERS:
    lfc, s = within_patient_enrichment(m, k)
    res[f"L{k}"] = dict(summary=s.round(3).to_dict("index"), post=recurrent(s, "up"), naive=recurrent(s, "down"),
                        null=null_recurrent(m, k, int(cfg["n_perm_labels"])) if null else None)
site = a.obs.groupby("patient_id", observed=True)["anatomical_location"].nunique()
res["site_by_patient_phase"] = a.obs.groupby(["patient_id", "treatment_phase"], observed=True)[
    "anatomical_location"].agg(lambda x: x.astype(str).mode().iloc[0]).unstack().to_dict("index")
res["technical_excluded"] = technical
res["L2_shift"] = upper_layer_shift(m, 2, int(cfg["n_perm_shift"]), int(cfg["min_consistent"]), exclude=technical,
                                    same_site=site[site == 1].index.tolist())
qc = mito_share(a, m.adata.obs.index)
ph_ = m.adata.obs["treatment_phase"].astype(str).to_numpy()
pat_ = m.adata.obs["patient_id"].astype(str).to_numpy()
res["mito_share_by_patient_phase"] = {
    p: {t: float(np.median(qc[(pat_ == p) & (ph_ == t)])) for t in TREAT if ((pat_ == p) & (ph_ == t)).sum() >= MIN_PHASE}
    for p in np.unique(pat_)}
res["L2_shift_mito_stratified"] = upper_layer_shift_stratified(m, qc, 2, int(cfg["mito_bins"]),
                                                               int(cfg["mito_min_bin"]), exclude=technical)
# Layer 1 as well, for the proliferative factor of Figure 6 A (L1_4); the fractions are over all layer-1 factors.
res["L1_shift_mito_stratified"] = upper_layer_shift_stratified(m, qc, 1, int(cfg["mito_bins"]),
                                                               int(cfg["mito_min_bin"]))
res["L2_label_rules"] = upper_layer_label_rules(m, 2)
sigs = m.get_signatures_dict(top_genes=10)
res["top_genes"] = {f: list(sigs[f]) for k in LAYERS for f in m.factor_names[k]}
res["transitions"] = transitions(m, res["L0"]["naive"], res["L0"]["post"])
rec = [t for t in res["transitions"] if t["patients_tested"] >= 3
       and t["patients_post_further"] >= max(3, 0.75 * t["patients_tested"])]
res["recurrent_transitions"] = [t["nodes"] for t in rec]
with open(sm.output[0], "w") as f:
    json.dump(res, f, indent=1, default=float)
for k in LAYERS:
    print(f"L{k} post-enriched:", res[f"L{k}"]["post"], " naive-enriched:", res[f"L{k}"]["naive"],
          " shuffled:", res[f"L{k}"]["null"])
