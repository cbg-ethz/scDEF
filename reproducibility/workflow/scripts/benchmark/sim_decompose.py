"""Decompose the kept scDEF model with batch annotations of one four-batch data set at the given top layer and filter
it (rule bench_sim_decompose)."""
import os
import sys

sm = snakemake  # noqa: F821
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, fitting, models  # noqa: E402

io.to_log(sm)
import time  # noqa: E402

import jax  # noqa: E402
import scdef as scd  # noqa: E402

top = int(sm.params.top_layer)
src = io.read_json(sm.input.fitted)
m = models.load(os.path.join(os.path.dirname(sm.input.fitted), "model"), models.read_prepared(sm.input.h5ad))
t0 = time.time()
dec = scd.scDEF.decompose_batch_effects(m, top_layer=top)
scd.tl.filter(dec, batch_key="Batch", **sm.params.filter)
minutes = (time.time() - t0) / 60
fitting.save(dec, sm.output.model)
io.write_json(dict(id=sm.wildcards.sim, label=sm.wildcards.label, status="ok", source_seed=src["chosen_seed"],
                   method=f"decompose_batch_effects(top_layer={top}), then filter(batch_key='Batch')",
                   filter=sm.params.filter, device=str(jax.devices()[0]), decomposition_minutes=round(minutes, 2),
                   layer_sizes=[len(f) for f in dec.factor_lists], layer_names=list(dec.layer_names),
                   decomposition_top_layer=dec.decomposition_top_layer, chosen_seed=src["chosen_seed"],
                   kept_seed_minutes=round(src["kept_seed_minutes"] + minutes, 2),
                   five_seed_minutes=round(src["five_seed_minutes"] + minutes, 2),
                   runtime_note="kept_seed_minutes and five_seed_minutes include the decomposition",
                   finished=time.strftime("%Y-%m-%d %H:%M:%S")), sm.output.log)
print(f"decomposed at top layer {top}: {minutes:.1f} min, layer sizes {[len(f) for f in dec.factor_lists]}")
