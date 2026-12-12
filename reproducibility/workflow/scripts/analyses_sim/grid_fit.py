"""One fit of the kappa or hyperparameter grid (rules analysis_kappa_fit, analysis_hyper_fit; GPU):
scDEF.learn() with the batch annotations from one seed, with one
argument changed from its default; the model and its record."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import time  # noqa: E402

import jax  # noqa: E402

from _benchmark import fitting, models, sim_analyses as SA  # noqa: E402

p = sm.params
kw = dict(p.kwargs)
log = dict(id=next((sm.wildcards.get(k) for k in ("sim", "gsim", "hsim") if sm.wildcards.get(k)), None), **p.record, kwargs=kw, seed=int(p.seed),
           batch_key=p.batch_key, workflow="scDEF.learn()", device=str(jax.devices()[0]))
a = models.read_prepared(sm.input.h5ad)
t = time.time()
m = SA.fit_scdef(a, p.seed, model_kwargs=kw, batch_key=p.batch_key)
log.update(status="ok", minutes=round((time.time() - t) / 60, 2), layer_sizes=[len(f) for f in m.factor_lists],
           final_loss=float(m.final_loss()))
if "hierarchy_weight" in kw:
    log["alpha"] = float(m.alpha)
fitting.save(m, sm.output.model)
fitting.write_json(log, sm.output.log)
print(log, flush=True)
