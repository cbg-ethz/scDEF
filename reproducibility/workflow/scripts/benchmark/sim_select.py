"""Keep the seed with the lowest final loss (rule bench_sim_select): the kept model and its fit record, in the schema
of the paper's fit.json (seeds, chosen_seed, kept_seed_minutes, five_seed_minutes)."""
import os
import sys
import time

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, fitting  # noqa: E402

records = [io.read_json(p) for p in sm.input.records]
chosen = fitting.choose(records)
i = [r["seed"] for r in records].index(chosen)
fitting.copy_model(sm.input.models[i], sm.output.model)
io.write_json(dict(id=sm.wildcards.sim, label=sm.wildcards.label, batch_key=sm.params.batch_key,
                   rule="lowest final loss", workflow="scDEF.learn()", seeds=records, status="ok",
                   chosen_seed=chosen, device=records[i].get("device"),
                   kept_seed_minutes=records[i]["minutes"], five_seed_minutes=round(sum(r["minutes"] for r in records), 2),
                   finished=time.strftime("%Y-%m-%d %H:%M:%S")), sm.output.log)
