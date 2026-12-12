"""The table of the true-depth grid (rule analysis_depth_grid): the scores of the fits at depth 2
and 4, and those of the layers grid at low similarity (the benchmark's data sets, depth 3), one row per fit, level and
measure, with the depth, the replicate and the number of layers asked for."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import benchmark_io as io, sim_analyses_ids as ids  # noqa: E402

io.to_log(sm)
import json  # noqa: E402

import pandas as pd  # noqa: E402

if not json.load(open(sm.input.check))["ok"]:
    raise SystemExit("the depth-3 check failed")
rows = []
for f in sm.input.scores:
    ds, setting = f.split(os.sep)[-3], f.split(os.sep)[-2]
    base, depth = ids.parse_depth_id(ds)
    d = pd.read_csv(f)
    d.insert(0, "depth", depth)
    d.insert(1, "id", ds)
    d.insert(2, "rep", int(base.split("_r")[-1].split("_")[0]))
    d.insert(3, "setting", int(setting.replace("n_layers", "")))
    rows.append(d)
h = pd.read_csv(sm.input.hyper)
h = h[(h["grid"] == "layers") & (h["similarity"] == "Low")]
h = h[[c for c in ("id", "rep", "setting", "level", "metric", "value", "layer_sizes") if c in h.columns]].copy()
h.insert(0, "depth", 3)
h["setting"] = h["setting"].astype(int)
out = pd.concat(rows + [h], ignore_index=True)
out = out[["depth", "id", "rep", "setting", "level", "metric", "value", "layer_sizes"]]
out.to_csv(sm.output[0], index=False)
print(out.groupby(["depth", "setting"]).size().to_string())
