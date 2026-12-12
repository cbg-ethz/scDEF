"""The check of the true-depth generator (rule analysis_depth_check): simulate_depth.R with depth 3
makes the benchmark's data set (counts, cell labels and batches, DE factors, shared and batch-specific groups).
Stops the grid if any of them differs."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

res = {}
for k in ("counts", "meta", "defacs", "groups"):
    a = pd.read_csv(getattr(sm.input, f"new_{k}"), index_col=0 if k in ("counts", "meta") else None)
    b = pd.read_csv(getattr(sm.input, f"bench_{k}"), index_col=0 if k in ("counts", "meta") else None)
    if k == "meta":
        b = b[a.columns] if set(a.columns) <= set(b.columns) else b
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns) and list(a.index) == list(b.index)
    if same_shape:
        num = a.select_dtypes("number")
        same = bool(num.equals(b[num.columns])) and bool(
            (a.drop(columns=num.columns).astype(str) == b.drop(columns=num.columns).astype(str)).all().all())
    else:
        same = False
    res[k] = dict(identical=same, shape_new=list(a.shape), shape_benchmark=list(b.shape))
    print(k, res[k])
res["ok"] = all(v["identical"] for v in res.values())
io.write_json(res, sm.output[0])
if not res["ok"]:
    raise SystemExit("simulate_depth.R with depth 3 does not reproduce the benchmark's data set")
