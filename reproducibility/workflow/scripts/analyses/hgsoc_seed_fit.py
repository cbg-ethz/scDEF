"""One HGSOC fit with patients as batch, from one seed, kept for the check across seeds (GPU). The same workflow as the kept fit (scDEF.learn(), _benchmark.fitting)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import json  # noqa: E402

import jax  # noqa: E402
import scdef as scd  # noqa: E402

from _benchmark import fitting, models  # noqa: E402

seed = int(sm.wildcards.seed)
a = models.read_prepared(sm.input.data)
print("device", jax.devices()[0], "cells", a.n_obs, "seed", seed, flush=True)
m, minutes = fitting.timed(fitting.fit_learn, scd, a, seed, sm.params.batch_key)
rec = fitting.describe(m, seed, minutes, label=sm.params.label)
rec["device"] = str(jax.devices()[0])
print(json.dumps(rec), flush=True)
fitting.save(m, sm.output.model)
fitting.write_json(rec, sm.output.record)
