"""One programme simulation (rule analysis_programmes_make): the benchmark input of a one-batch simulated data set with
250 new genes, 160 of them in four programmes active in a share of the cells of a group."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import json  # noqa: E402

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

a = ad.read_h5ad(sm.input.h5ad)
meta = pd.read_csv(sm.input.meta, index_col=0)
out, act, truth = SA.make_programmes(a, meta, int(sm.params.rep), sm.params.cfg)
out.write_h5ad(sm.output.h5ad, compression="gzip")
np.save(sm.output.activity, act)
with open(sm.output.truth, "w") as f:
    json.dump(truth, f, indent=1)
print(sm.wildcards.sim, out.shape, truth["n_active"])
