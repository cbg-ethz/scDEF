"""The score tables of one real data set from its per-method records (rule bench_real_gather): scores.csv (long),
scores_wide.csv, scores_2024_verbatim.csv, signature_accuracy_per_type.json, runtimes.csv, settings.json."""
import os
import sys
import time

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, benchmark_scoring as S  # noqa: E402

io.to_log(sm)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

data = sm.wildcards.dataset
rows, verb, per_type, runtimes = [], [], {}, []
for path, label, kind in zip(sm.input.records, sm.params.labels, sm.params.kinds):
    rec = io.read_json(path)
    runtimes.append(rec["runtime_record"])
    if rec["status"] != "ok":
        continue
    r, v = S.real_rows(label, rec, kind)
    rows += [dict(data=data, **x) for x in r]
    verb += [dict(data=data, **x) for x in v]
    per_type[label] = rec["result"]["fixed"]["per_type"]

long = pd.DataFrame(rows)
long["group"] = np.where(long["method"] == "scDEF_decomposed", "decomposed (reported separately)", "main")
long.to_csv(sm.output.scores, index=False)
pd.DataFrame(verb).to_csv(sm.output.verbatim, index=False)
wide = long.pivot_table(index="metric", columns="method", values="value", aggfunc="first")
order = [m for m in sm.params.wide_order if m in wide.columns]
wide[order].to_csv(sm.output.wide)
io.write_json(per_type, sm.output.per_type)
pd.DataFrame(runtimes).to_csv(sm.output.runtimes, index=False)
mk = io.read_json(sm.input.markers)
io.write_json(dict(data=data, input=io.read_json(sm.input.info),
                   markers=dict(source=mk["source"], missing_from_genes=mk["missing_from_genes"],
                                types_without_markers=mk["types_without_markers"]),
                   metrics=sm.params.metrics, scoring=sm.params.scoring, methods=sm.params.methods_cfg,
                   scdef=sm.params.scdef, scored=time.strftime("%Y-%m-%d %H:%M:%S")), sm.output.settings)
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print(wide[order].round(3))
