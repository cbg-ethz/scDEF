"""scDEF fits: one seed with the recommended workflow, the informed models, the decomposition, and their records.

Every real data set is fitted from several seeds with ``scDEF.learn()`` (fit, filter, fit again, filter again; Methods,
"Filtering factors"), and the seed with the lowest ``final_loss()`` is kept. The choice never looks at annotations.
"""
import json
import os
import shutil
import time

import numpy as np


def clear_caches(m):
    """Drop the jitted training steps before pickling (they contain closures that cannot be pickled)."""
    for attr in ("_learn_step_cache", "_learn_jit_cache"):
        if hasattr(m, attr):
            setattr(m, attr, None)


def save(m, path):
    clear_caches(m)
    m.save(path, overwrite=True)


def describe(m, seed, minutes, label=None):
    """The record of one fit: final loss, layer sizes and, where there is an annotation, the agreement of the
    layer assignments with it (reported, never used to choose)."""
    d = dict(seed=int(seed), final_loss=float(m.final_loss()), minutes=round(float(minutes), 1),
             layer_sizes=[len(f) for f in m.factor_lists])
    if label is not None and label in m.adata.obs:
        from sklearn.metrics import adjusted_rand_score
        lab = m.adata.obs[label].astype(str)
        for k, ln in enumerate(m.layer_names):
            if ln in m.adata.obs and m.adata.obs[ln].nunique() > 1 and k < 3:
                d[f"ARI_{ln}"] = float(adjusted_rand_score(lab, m.adata.obs[ln].astype(str)))
    return d


def assignments(m):
    """The factor of each cell at every layer, for comparing seeds (Supplementary Figure seeds)."""
    return {ln: m.adata.obs[ln].astype(str).to_numpy() for ln in m.layer_names if ln in m.adata.obs}


def fit_learn(scd, a, seed, batch_key=None):
    m = scd.scDEF(a.copy(), counts_layer="counts", batch_key=batch_key, seed=seed)
    return m.learn()


def fit_iscdef(scd, a, seed, spec, markers):
    m = scd.iscDEF(a.copy(), counts_layer="counts", markers_dict=markers, seed=seed, **spec["model"])
    m.fit(**spec["fit"])
    m.filter_factors(**spec["filter"])
    return m


def timed(fn, *args, **kwargs):
    t0 = time.time()
    m = fn(*args, **kwargs)
    return m, (time.time() - t0) / 60


def choose(records):
    """The seed with the lowest final loss."""
    return min(records, key=lambda r: r["final_loss"])["seed"]


def copy_model(src, dst):
    if os.path.lexists(dst):
        shutil.rmtree(dst) if os.path.isdir(dst) and not os.path.islink(dst) else os.remove(dst)
    shutil.copytree(src, dst)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_default)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def records_from_log(log, kind):
    """The seed records of a fit log of the paper's scripts, in the schema of this workflow."""
    if "seed_results" in log:                                  # healthy_tumour.py
        recs, chosen = log["seed_results"], log["chosen_seed"]
    elif kind == "decomposed":
        d = log["decomposed"]
        return dict(seeds=[], chosen_seed=d.get("from_seed"), decomposed=d)
    else:
        recs, chosen = log[kind], log.get(f"{kind}_chosen_seed")
    return dict(seeds=recs, chosen_seed=chosen)
