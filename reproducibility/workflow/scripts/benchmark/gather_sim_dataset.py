"""The score tables of one simulated data set from its per-method records (rule bench_sim_gather_dataset):
scores.csv, scores_2024_verbatim.csv, level_scores.csv, layer_sizes.csv, batch_groups.csv, runtimes.csv,
level_details.json, signature_accuracy_per_type.json, settings.json."""
import os
import sys
import time

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, benchmark_scoring as S  # noqa: E402

io.to_log(sm)
import pandas as pd  # noqa: E402

base = sm.params.base
rows, verb, lrows, srows, brows, runtimes, per_type, details = [], [], [], [], [], [], {}, {}
for path, label in zip(sm.input.records, sm.params.labels):
    rec = io.read_json(path)
    runtimes.append(rec["runtime_record"])
    if rec["status"] != "ok":
        continue
    r, v, lr, sr, br = S.sim_tables(label, rec, base)
    rows += r
    verb += v
    lrows += lr
    srows += sr
    brows += br
    per_type[label] = rec["result"]["fixed"]["per_type"]
    details[label] = rec["result"]["levels"]
pd.DataFrame(rows).to_csv(sm.output.scores, index=False)
pd.DataFrame(verb).to_csv(sm.output.verbatim, index=False)
pd.DataFrame(lrows).to_csv(sm.output.levels, index=False)
pd.DataFrame(srows).to_csv(sm.output.sizes, index=False)
pd.DataFrame(brows).to_csv(sm.output.batch_groups, index=False)
pd.DataFrame(runtimes).to_csv(sm.output.runtimes, index=False)
io.write_json(details, sm.output.details)
io.write_json(per_type, sm.output.per_type)
io.write_json(dict(id=base["id"], design=sm.params.design, metrics=sm.params.metrics, scoring=sm.params.scoring,
                   methods=sm.params.labels, scored=time.strftime("%Y-%m-%d %H:%M:%S")), sm.output.settings)
if rows:
    wide = pd.DataFrame(rows).pivot_table(index="metric", columns="method", values="value", aggfunc="first")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(wide.drop([i for i in wide.index if i.startswith("Learned")], errors="ignore").round(3))
