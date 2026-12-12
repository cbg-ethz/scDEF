"""The tables of the extra baselines over the 30 simulated data sets (rule analysis_extra_gather):
scores, level scores and batch groups of every data set (the
benchmark's per-data-set tables of the extra methods), and the sparsity of every sparse NMF level."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
import pandas as pd  # noqa: E402


def read(path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:        # a table without rows (batch groups of one batch)
        return None


out = {}
for key in ("scores", "levels", "batch_groups"):
    frames = [f for f in (read(p) for p in sm.input[key]) if f is not None and len(f.columns)]
    out[key] = pd.concat(frames)
out["scores"].to_csv(sm.output.scores, index=False)
out["levels"].to_csv(sm.output.levels, index=False)
out["batch_groups"].to_csv(sm.output.batch_groups, index=False)
sp = []
for (ds, m), path in zip(sm.params.runs, sm.input.runs):
    for s in io.read_json(path, {}).get("sparsity", []):
        sp.append(dict(id=ds, method=m, **s))
pd.DataFrame(sp).to_csv(sm.output.sparsity, index=False)
print({k: len(v) for k, v in out.items()}, len(sp))
