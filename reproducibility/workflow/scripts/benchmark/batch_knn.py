"""Shared and batch-specific groups from the nearest neighbours of each method's representation, on the data sets with
four distinct batches (rules bench_sim_batch_knn and analysis_extra_batch_knn; evaluation.knn_batch_groups): the
representation is the one the scoring clusters (evaluation.protocol_representation: the proportions of the cell
weights for the proportion methods, the embedding otherwise; the layer-0 cell weights for scDEF). nSBM has no
representation of its own and is not scored. The columns shared and specific are the standard scib-metrics scores of
evaluation.scib_batch_groups (BRAS, isolated labels); the nearest-neighbour measures of evaluation.knn_batch_groups are
kept as knn_shared and knn_specific."""
import json
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import logging  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _benchmark import evaluation as E, models  # noqa: E402

p = sm.params
prop = set(p.proportion_methods)
rows = []


def score(obs, X, groups, s, label):
    r = E.knn_batch_groups(obs, X, groups, k=p.k)
    sc = E.scib_batch_groups(obs, X, groups)
    return dict(id=s, method=label, shared=sc["shared"], specific=sc["specific"], knn_shared=r["shared"],
                knn_specific=r["specific"], k=r["k"], per_shared=json.dumps(r["per_shared"]),
                per_specific=json.dumps(r["per_specific"]))


for s, d in p.datasets.items():
    obs = ad.read_h5ad(d["h5ad"], backed="r").obs
    groups = pd.read_csv(d["groups"])
    prepared = models.read_prepared(d["scdef_input"]) if d.get("scdef") else None
    for label, spec in d.get("scdef", {}).items():
        m = models.load(spec["model"], prepared.copy(), kind="decomposed" if spec["top_layer"] else None,
                        top_layer=spec["top_layer"] or 2)
        if list(m.adata.obs_names.astype(str)) != list(obs.index.astype(str)):
            raise ValueError(f"{s} {label}: cells differ from the benchmark input")
        X = E.protocol_representation(label, np.asarray(m.adata.obsm["X_L0"]), prop)
        rows.append(score(obs, X, groups, s, label))
    for label, latent in d.get("methods", {}).items():
        X = E.protocol_representation(label, np.load(latent), prop)
        if X.shape[0] != len(obs):
            raise ValueError(f"{s} {label}: {X.shape[0]} cells against {len(obs)}")
        rows.append(score(obs, X, groups, s, label))
    print(s, "done", flush=True)
pd.DataFrame(rows).to_csv(sm.output.csv, index=False)
