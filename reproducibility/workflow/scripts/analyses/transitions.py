"""Transition paths across the hierarchy on the PBMC fits.

For each case (config/picks.yaml, transitions): the layer-0 factor with the most cells of the source (target) label,
the shortest transition path between them that goes up from the source to a shared ancestor and down to the target
(never through another layer-0 factor, as scd.tl.build_transition_paths enforces), score_paths, and the cells at affinity >= min_affinity. Pass criteria: at least min_cells cells of each
label; source median position below source_max_position and target above target_min_position; Spearman of position
with diffusion pseudotime on the same cells at least min_spearman; cases with extra "auc" also need an AUC of position
between the two labels of at least min_auc.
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import scdef as scd  # noqa: E402
from _benchmark import analyses_paths, figures_pbmc, models  # noqa: E402

cfg = sm.params.cfg
CASES = sm.params.cases
MIN_AFF, MIN_CELLS = float(cfg["min_affinity"]), int(cfg["min_cells"])
tokens = dict(zip(sm.params.model_keys, sm.input.models))
datas = dict(zip(sm.params.data_keys, sm.input.data))
_MODELS = {}


def model(dataset, kind):
    key = f"{dataset}/{kind}"
    if key not in _MODELS:
        m = models.load(fc.model_dir(tokens[key]), datas[dataset], kind)
        if dataset == "pbmcs3k":
            figures_pbmc.annotate_3k(m, list(sm.params.types))
        obs = m.adata.obs
        obs["label"] = obs["cell_type"].astype(str)
        if "batch" in obs:
            mono = obs["cell_type"].astype(str) == "CD14 Mono"
            obs["label_resp"] = np.where(mono, "CD14 Mono | " + obs["batch"].astype(str), "other")
        _MODELS[key] = m
    return _MODELS[key]


def labels_of(m, src):
    return m.adata.obs["label_resp" if "|" in src else "label"].astype(str).to_numpy()


def factor_of(m, lab, label):
    l0 = m.adata.obs["L0"].astype(str).to_numpy()
    counts = pd.Series(l0[lab == label]).value_counts()
    return (counts.index[0], int(counts.iloc[0]), int(counts.sum())) if len(counts) else (None, 0, 0)


def rises_then_falls(layers):
    """Layers of the path nodes go up one layer at a time to the apex, then down one at a time."""
    top = int(np.argmax(layers))
    return bool(np.all(np.diff(layers[:top + 1]) == 1) and np.all(np.diff(layers[top:]) == -1))


def run_case(name, case):
    src, tgt, extra = case["source"], case["target"], case.get("extra")
    m = model(case["dataset"], case["kind"])
    lab = labels_of(m, src)
    res = dict(case=name, model=f"{case['dataset']}/{case['kind']}", source_label=src, target_label=tgt,
               n_source_label=int((lab == src).sum()), n_target_label=int((lab == tgt).sum()))
    if res["n_source_label"] == 0 or res["n_target_label"] == 0:
        return dict(res, status="not evaluable", reason="label missing from the data set")
    fs, ns, _ = factor_of(m, lab, src)
    ft, nt, _ = factor_of(m, lab, tgt)
    res.update(source_factor=fs, source_factor_cells=ns, target_factor=ft, target_factor_cells=nt)
    if fs == ft:
        return dict(res, status="not evaluable", reason=f"both labels map to {fs}")
    key = f"tp_{name}"
    paths = scd.tl.build_transition_paths(m, sources=[fs], targets=[ft], max_path_len=int(cfg["max_path_len"]),
                                          key_added=key)
    if not paths:
        return dict(res, status="not evaluable", reason=f"no path within {cfg['max_path_len']} nodes")
    path = paths[0]
    layer_of = {f: k for k in range(m.n_layers) for f in m.factor_names[k]}
    if not rises_then_falls([layer_of[f] for f in path]):
        raise RuntimeError(f"transitions {name}: path {path} does not rise to a shared ancestor and fall to the target")
    apex = max(path, key=lambda f: layer_of[f])
    covers, n_below = analyses_paths.ancestor_covers_all(m, apex)
    res.update(path=path, apex=apex, l0_factors_below_apex=n_below, n_l0_factors=len(m.factor_names[0]))
    if covers:
        return dict(res, status="not evaluable", reason=f"apex {apex} is an ancestor of every layer-0 factor")
    scd.tl.score_paths(m, paths_key=key)
    aff = m.adata.obsm[f"{key}_affinities"][:, 0]
    pos = m.adata.obsm[f"{key}_positions"][:, 0]
    on = aff >= MIN_AFF
    s_on, t_on = on & (lab == src), on & (lab == tgt)
    res.update(cells_on_path=int(on.sum()), n_source_on=int(s_on.sum()), n_target_on=int(t_on.sum()),
               median_pos_source=float(np.median(pos[s_on])) if s_on.any() else None,
               median_pos_target=float(np.median(pos[t_on])) if t_on.any() else None)
    res["on_path_labels"] = pd.Series(m.adata.obs["label"].astype(str).to_numpy()[on]).value_counts().head(8).to_dict()
    c1 = res["n_source_on"] >= MIN_CELLS and res["n_target_on"] >= MIN_CELLS
    c2 = c1 and res["median_pos_source"] < float(cfg["source_max_position"]) and \
        res["median_pos_target"] > float(cfg["target_min_position"])
    both = s_on | t_on
    rho = None
    if c1:
        pt = analyses_paths.dpt(m, both, lab == src)
        rho = float(spearmanr(pos[both], pt).correlation)
    c3 = rho is not None and rho >= float(cfg["min_spearman"])
    res.update(spearman_dpt=rho, crit1=c1, crit2=c2, crit3=c3)
    ok = c1 and c2 and c3
    if extra == "auc":
        auc = float(roc_auc_score((lab[both] == tgt).astype(int), pos[both])) if c1 else None
        c4 = auc is not None and auc >= float(cfg["min_auc"])
        res.update(auc=auc, crit4=c4)
        ok = ok and c4
    res["status"] = "pass" if ok else "fail"
    return res


results = []
for name, case in CASES.items():
    m = model(case["dataset"], case["kind"])
    fc.check_labels(labels_of(m, case["source"]), [case["source"], case["target"]], f"transitions {name}")
    r = run_case(name, case)
    print(json.dumps(r, indent=1, default=str), flush=True)
    results.append(r)
with open(sm.output[0], "w") as f:
    json.dump(results, f, indent=1, default=str)
