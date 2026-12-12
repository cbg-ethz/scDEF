"""One split of a data set's cells into training and held-out cells for the coherence evaluation: one in ``test_fraction`` cells held out, numpy default_rng(seed)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import json  # noqa: E402

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

a = ad.read_h5ad(sm.input.data, backed="r")
obs = np.asarray(a.obs_names)
rng = np.random.default_rng(int(sm.wildcards.seed))
test = np.zeros(len(obs), bool)
test[rng.choice(len(obs), len(obs) // int(sm.params.test_fraction), replace=False)] = True
json.dump(dict(train=list(obs[~test]), test=list(obs[test])), open(sm.output[0], "w"))
print(sm.wildcards.data, sm.wildcards.seed, "train", int((~test).sum()), "test", int(test.sum()))
