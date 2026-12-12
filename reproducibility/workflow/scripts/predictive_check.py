"""The posterior predictive check of each layer-0 factor of a kept model, and the model without the factors that fail
it (rule predictive_check): scd.tl.factor_predictive_check, then scd.tl.drop_factors, without training again."""
import json
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, snakemake.scriptdir)  # noqa: F821
from _benchmark import fitting, models  # noqa: E402

sm = snakemake  # noqa: F821
sys.stderr = sys.stdout = open(sm.log[0], "w")

import scdef as scd  # noqa: E402

p = dict(sm.params.check)
src = os.path.join(os.path.dirname(sm.input.fitted), "model")
m = models.load(src, sm.input.data)
t0 = time.time()
table = scd.tl.factor_predictive_check(m, n_replicates=int(p["n_replicates"]), top_genes=int(p["top_genes"]),
                                       min_ratio=float(p["min_ratio"]), seed=int(p["seed"]))
table.to_csv(sm.output.table)
failing = [str(f) for f in table.index[~table["passes"]]]
before = [len(f) for f in m.factor_lists]
scd.tl.drop_factors(m, failing)
rec = dict(source=f"{p['kind']}/best", check=p, minutes=round((time.time() - t0) / 60, 2),
           layer_sizes_before=before, layer_sizes=[len(f) for f in m.factor_lists],
           dropped=failing, dropped_cells=int(table.loc[failing, "n_cells"].sum()),
           ratio_kept=[float(table["ratio"][table["passes"]].min()), float(table["ratio"][table["passes"]].max())],
           ratio_dropped=[float(table.loc[failing, "ratio"].min()), float(table.loc[failing, "ratio"].max())]
           if failing else None)
log = json.load(open(sm.input.fitted))
log["predictive_check"] = rec
fitting.save(m, sm.output.model)
fitting.write_json(log, sm.output.log)
print(json.dumps(rec, indent=1))
