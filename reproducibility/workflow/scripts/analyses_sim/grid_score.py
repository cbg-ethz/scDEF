"""The scores of one fit of the kappa or hyperparameter grid (rules analysis_kappa_score, analysis_hyper_score),
the saved model loaded on the CPU."""
import os
import sys

sm = snakemake  # noqa: F821
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = str(sm.threads)
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
import json  # noqa: E402
import logging  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

p = sm.params
log = json.load(open(sm.input.fit))
if log.get("status") != "ok":
    raise SystemExit(f"fit not ok: {log}")
inp = ad.read_h5ad(sm.input.h5ad)
groups = pd.read_csv(sm.input.groups)
m = SA.load_sim_model(os.path.join(os.path.dirname(sm.input.fit), "model"), sm.input.scdef_input)
hobs = list(p.sim["hierarchy_obs"])
if p.mode == "kappa":
    gp = SA.parse_grid_id(sm.wildcards.sim, p.sim)
    base = dict(id=sm.wildcards.sim, similarity=gp["similarity"], rep=gp["rep"], hierarchy_weight=float(p.weight),
                alpha=log["alpha"], layer_sizes=json.dumps(log["layer_sizes"]))
    truth = json.load(open(sm.input.truth))["up"] if "truth" in sm.input.keys() else None
    rows = SA.kappa_rows(m, inp.obs, groups, base, hobs, p.scoring, truth=truth)
else:
    truth = json.load(open(sm.input.truth))["up"]
    rows = SA.hyper_records(m, inp.obs, groups, truth, hobs, p.scoring)
    rows = [dict(r, layer_sizes=json.dumps(log["layer_sizes"])) for r in rows]
pd.DataFrame(rows).to_csv(sm.output[0], index=False)
print("scored", sm.input.fit, len(rows), "rows")
