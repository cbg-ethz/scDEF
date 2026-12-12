"""Batches layer by layer on the four-batch data sets with distinct batches (rule bench_sim_layer_batches): the upper
layers should contain what the batches share and the lower layers the batch-specific groups under each parent. For each layer of scDEF without batch annotations, with them, and of its decomposition, and for each
Leiden level of PCA and Harmony (resolutions of the scoring protocol, finest first):

- shared_batch_ari: the batch ARI of the layer's assignments within each finest group present in several batches,
  averaged over those groups (0 where the batches are mixed);
- pair_ari: within each middle group whose two finest groups each occur in one batch only, the ARI between those two
  groups and the layer's assignments, averaged over such groups (high where the two are kept apart, 0 where they are
  joined under their parent).

A layer or level with a single factor or cluster mixes every group and scores 0.
"""
import json
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from _benchmark import models  # noqa: E402

N_LEVELS = int(sm.params.levels)


def scores(obs, labels):
    fine, mid, batch = (obs[c].astype(str).to_numpy() for c in ("GroupC", "GroupB", "Batch"))
    n_batches = pd.Series(batch).groupby(fine).nunique()
    shared = [g for g, n in n_batches.items() if n > 1]
    pairs = [g for g in np.unique(mid) if all(n_batches[f] == 1 for f in np.unique(fine[mid == g]))
             and len(np.unique(fine[mid == g])) == 2]
    sh = [adjusted_rand_score(batch[fine == g], labels[fine == g]) for g in shared]
    pr = [adjusted_rand_score(fine[mid == g], labels[mid == g]) for g in pairs]
    return dict(shared_batch_ari=float(np.mean(sh)), pair_ari=float(np.mean(pr)), n_shared=len(shared),
                n_pairs=len(pairs))


rows = []
for base in sm.params.bases:
    s = base["id"]
    d = os.path.join(sm.params.bs, s)
    prepared = models.read_prepared(os.path.join(d, "scdef_input.h5ad"))
    for label, kind in sm.params.models.items():
        m = models.load(os.path.join(d, "scdef", label, "best", "model"), prepared, kind)
        obs = m.adata.obs
        for k in range(N_LEVELS):
            if k >= len(m.layer_names):
                break
            ln = m.layer_names[k]
            lab = obs[ln].astype(str).to_numpy() if ln in obs else np.zeros(len(obs), dtype=str)
            rows.append(dict(base, method=label, level=k, n_groups=len(m.factor_names[k]), **scores(obs, lab)))
    obs = ad.read_h5ad(os.path.join(d, "input.h5ad"), backed="r").obs
    for meth in sm.params.methods:
        out = json.load(open(os.path.join(d, "methods", meth, "outputs.json")))
        assert list(out["obs_names"]) == list(map(str, obs.index)), (s, meth)
        for k, lab in enumerate(out["assignments"][:N_LEVELS]):
            lab = np.asarray(lab).astype(str)
            rows.append(dict(base, method=meth, level=k, n_groups=int(len(np.unique(lab))), **scores(obs, lab)))
    print(s, "done", flush=True)
pd.DataFrame(rows).to_csv(sm.output.csv, index=False)
