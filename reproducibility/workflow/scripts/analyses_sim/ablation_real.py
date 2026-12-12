"""One ablation fit on the training cells of split 0 of a PBMC data set's coherence benchmark (rule
analysis_ablation_real; GPU): scDEF.learn() from one seed with one part of
the model removed; the programs of the `share` readout of every layer and the fit's record."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import json  # noqa: E402
import time  # noqa: E402

from _benchmark import models, sim_analyses as SA  # noqa: E402

cfg, v = sm.params.cfg, sm.wildcards.variant
spec = cfg["variants"][v]
split = json.load(open(sm.input.split))
a = models.read_prepared(sm.input.data)
if cfg["real"].get("cells", "train") == "train":   # `all`: every cell of the data set
    a = a[a.obs_names.isin(split["train"])].copy()
t = time.time()
m = SA.fit_scdef(a, cfg["seed"], spec["model"], spec["filter"])
diag = SA.ablation_diag(m, a, v, spec, (time.time() - t) / 60, int(cfg["top_weight_genes"]))
print(sm.wildcards.data, v, diag["layer_sizes"], f"{diag['minutes']} min", diag["device"], flush=True)
progs = SA.share_programmes(m, int(cfg["real"]["n_rank"]))
with open(sm.output[0], "w") as f:
    json.dump(dict(programs=progs, diag=diag), f)
