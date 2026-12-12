"""scDEF on one simulated data set from one seed with the recommended workflow, learn() (rule bench_sim_fit_seed).
scDEF_1L: the same workflow with one layer of factors and no hierarchy above it (layer sizes [100])."""
import os
import sys

sm = snakemake  # noqa: F821
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, fitting, models  # noqa: E402

io.to_log(sm)
import time  # noqa: E402

import jax  # noqa: E402
import scdef as scd  # noqa: E402

p = sm.params
a = models.read_prepared(sm.input.h5ad)
kw = dict(layer_sizes=list(p.layer_sizes)) if p.layer_sizes else {}
print("device", jax.devices()[0], "cells", a.n_obs, "genes", a.n_vars, "fit", p.label, "seed", p.seed, kw, flush=True)
t0 = time.time()
m = scd.scDEF(a.copy(), counts_layer="counts", batch_key=p.batch_key, seed=int(p.seed), **kw).learn()
rec = fitting.describe(m, p.seed, (time.time() - t0) / 60, label=p.label_key)
rec.update(layer_names=list(m.layer_names), device=str(jax.devices()[0]))
print(rec, flush=True)
fitting.save(m, sm.output.model)
io.write_json(rec, sm.output.record)
