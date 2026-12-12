"""scDEF on one programme simulation (rule analysis_programmes_scdef; GPU): scDEF.learn() from one seed with the
default layer sizes and with one layer of 100 factors under a root, each saved as the programme files (cell weights
and assignments per layer, the gene rankings of every readout, the tree parents)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import anndata as ad  # noqa: E402
import jax  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

cfg = sm.params.cfg["scdef"]
a = ad.read_h5ad(sm.input.h5ad)  # scdef_input.h5ad (rule analysis_programmes_scdef_input)
print("device", jax.devices()[0], a.shape, flush=True)
for label, sizes in cfg["fits"].items():
    m = SA.fit_scdef(a, cfg["seed"], model_kwargs={} if sizes is None else dict(layer_sizes=list(sizes)))
    SA.save_fit(m, sm.output[f"{label}_npz"], sm.output[f"{label}_json"], int(cfg["n_rank"]))
    print(sm.wildcards.sim, label, [len(fl) for fl in m.factor_lists], flush=True)
