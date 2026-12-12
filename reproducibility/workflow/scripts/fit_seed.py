"""Fit scDEF from one seed (rule fit_seed)."""
import json
import os
import sys

sys.path.insert(0, snakemake.scriptdir)  # noqa: F821
from _benchmark import data, fitting  # noqa: E402

sm = snakemake  # noqa: F821
sys.stderr = sys.stdout = open(sm.log[0], "w")

import anndata as ad  # noqa: E402
import jax  # noqa: E402
import pandas as pd  # noqa: E402
import scdef as scd  # noqa: E402

p = sm.params.fit
a = data.dense_counts(ad.read_h5ad(sm.input.data))
print("device", jax.devices()[0], "cells", a.n_obs, "genes", a.n_vars, "fit", p["kind"], "seed", p["seed"], flush=True)
if p["kind"].startswith("iscdef"):
    m, minutes = fitting.timed(fitting.fit_iscdef, scd, a, p["seed"], p["iscdef"], p["markers"])
else:
    m, minutes = fitting.timed(fitting.fit_learn, scd, a, p["seed"], p.get("batch_key"))
rec = fitting.describe(m, p["seed"], minutes, label=p.get("label"))
rec["device"] = str(jax.devices()[0])
print(json.dumps(rec), flush=True)
fitting.save(m, sm.output.model)
fitting.write_json(rec, sm.output.record)
pd.DataFrame(fitting.assignments(m), index=a.obs_names).to_csv(sm.output.assignments)
