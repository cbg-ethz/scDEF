"""Keep the seed with the lowest final loss (rule select_seed)."""
import json
import os
import sys

sys.path.insert(0, snakemake.scriptdir)  # noqa: F821
from _benchmark import fitting  # noqa: E402

import pandas as pd  # noqa: E402

sm = snakemake  # noqa: F821
records = [json.load(open(p)) for p in sm.input.records]
chosen = fitting.choose(records)
i = [r["seed"] for r in records].index(chosen)
fitting.copy_model(sm.input.models[i], sm.output.model)
fitting.write_json(dict(rule="lowest final loss", seeds=records, chosen_seed=chosen, source="fitted"), sm.output.log)
cols = {}
for seed, path in zip(sm.params.seeds, sm.input.assignments):
    for c, v in pd.read_csv(path, index_col=0).astype(str).items():
        cols[f"seed{seed}_{c}"] = v
pd.DataFrame(cols).to_csv(sm.output.assignments)
