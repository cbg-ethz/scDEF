"""One ablation fit on one programme simulation (rule analysis_ablation_sim; GPU): scDEF.learn() from one seed with one part of the model removed (config analyses_sim.ablation.variants), saved as
the programme files with its record ("diag") in the .json."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import time  # noqa: E402

import anndata as ad  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

cfg, v = sm.params.cfg, sm.wildcards.variant
spec = cfg["variants"][v]
a = ad.read_h5ad(sm.input.h5ad)  # scdef_input.h5ad (rule analysis_programmes_scdef_input)
t = time.time()
m = SA.fit_scdef(a, cfg["seed"], spec["model"], spec["filter"])
diag = SA.ablation_diag(m, a, v, spec, (time.time() - t) / 60, int(cfg["top_weight_genes"]))
print(v, diag["layer_sizes"], f"{diag['minutes']} min", diag["device"], flush=True)
SA.save_fit(m, sm.output.npz, sm.output.json, int(sm.params.n_rank), extra=dict(diag=diag))
