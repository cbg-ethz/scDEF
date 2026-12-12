"""The simulation benchmark's tables over the 30 data sets (rule bench_sim_gather): scores_all.csv,
scores_all_2024_verbatim.csv, level_scores_all.csv, layer_sizes_all.csv, batch_groups_all.csv, status_all.csv and
summary_medians.csv (median over replicates, for reading)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
import pandas as pd  # noqa: E402


def concat(paths):
    out = []
    for f in paths:
        if os.path.getsize(f) > 1:
            try:
                out.append(pd.read_csv(f))
            except pd.errors.EmptyDataError:
                pass
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


tables = {}
for key in ("scores", "verbatim", "levels", "sizes", "batch_groups"):
    tables[key] = concat(sm.input[key])
    tables[key].to_csv(sm.output[key], index=False)
status = []
for path, (sim, base) in zip(sm.input.fit_tokens, sm.params.fit_status):
    r = io.read_json(path, {})
    status.append(dict(base, method=sim, status=r.get("status", "not run"),
                       runtime_s=60 * r["kept_seed_minutes"] if "kept_seed_minutes" in r else None,
                       device=r.get("device"), seeds_done=len(r.get("seeds", []))))
for path, (m, base) in zip(sm.input.runs, sm.params.run_status):
    r = io.read_json(path, {})
    status.append(dict(base, method=m, status=r.get("status", "not run"), runtime_s=r.get("runtime_s"),
                       device="gpu" if r.get("cuda_visible_devices") not in (None, "") else "cpu",
                       error=(r.get("error") or "")[:300]))
st = pd.DataFrame(status)
st.to_csv(sm.output.status, index=False)
sc = pd.concat([tables["scores"], tables["levels"]], ignore_index=True)
sc["metric"] = sc.apply(lambda r: f"{r['metric']} ({r['true_level']})" if isinstance(r.get("true_level"), str)
                        else r["metric"], axis=1)
sc = sc[~sc["metric"].str.startswith("Learned")]
sc.groupby(["scenario", "similarity", "metric", "method"])["value"].median().unstack("method").to_csv(
    sm.output.medians)
print(st.groupby(["status"]).size().to_string())
