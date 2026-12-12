"""Wall time and peak memory of every method at every size (rule scaling_gather)."""
import json
import math
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
import pandas as pd  # noqa: E402

rows = []
for size, info_path in zip(sm.params.sizes, sm.input.infos):
    info = json.load(open(info_path))
    for method in sm.params.methods:
        if method == "scDEF":
            rec = json.load(open(os.path.join(sm.params.root, f"n{size}", "scdef", "record.json")))
        else:
            rec = json.load(open(os.path.join(sm.params.root, f"n{size}", "methods", method, "run.json")))
        if method == "scDEF" and not math.isfinite(float(rec.get("final_loss", "nan"))):
            rec["status"] = "diverged"   # records written before scdef_one.py set it
        bench = pd.read_csv(os.path.join(sm.params.root, f"n{size}", "benchmarks", f"{method}.tsv"), sep="\t")
        rows.append(dict(size=size, n_cells=info["cells"], n_genes=info["genes"], method=method,
                         status=rec.get("status"), runtime_s=rec.get("runtime_s"),
                         job_wall_s=float(bench["s"].iloc[0]), peak_rss_mb=float(bench["max_rss"].iloc[0]),
                         gpu_peak_mb=(rec["gpu_peak_bytes"] / 2 ** 20) if rec.get("gpu_peak_bytes") else None,
                         budget_hours=sm.params.budget_hours))
pd.DataFrame(rows).to_csv(sm.output.csv, index=False)
print(pd.DataFrame(rows).to_string())
