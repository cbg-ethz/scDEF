"""scDEF with the default layers on one programme simulation, saved as a full model so that its edges (W) can be read
(rule analysis_programme_edges_fit; GPU; Supplementary Figure sims_programme_example). The same call as
analysis_programmes_scdef, whose programme files keep only the cell weights and the tree parents; GPU refits are not
exactly reproducible, so this model is used for that figure only and its programmes are matched again."""
import json
import os
import sys
import time

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import anndata as ad  # noqa: E402
import jax  # noqa: E402

from _benchmark import fitting  # noqa: E402
from _benchmark import sim_analyses as SA  # noqa: E402

cfg = sm.params.cfg["scdef"]
a = ad.read_h5ad(sm.input.h5ad)
print("device", jax.devices()[0], a.shape, flush=True)
t0 = time.time()
m = SA.fit_scdef(a, cfg["seed"])
fitting.save(m, sm.output.model)
json.dump(dict(id=sm.wildcards.sim, seed=int(cfg["seed"]), device=str(jax.devices()[0]),
               minutes=round((time.time() - t0) / 60, 1), layer_sizes=[len(f) for f in m.factor_lists]),
          open(sm.output.json, "w"), indent=1)
print(sm.wildcards.sim, [len(f) for f in m.factor_lists], flush=True)
