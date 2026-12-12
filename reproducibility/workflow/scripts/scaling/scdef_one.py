"""One initialization of scDEF.learn() with the patient as batch annotation, timed (rule scaling_scdef), with the
stopping rule of the scaling config (``scdef_stopping``)."""
import json
import math
import os
import sys
import time

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import data  # noqa: E402

sys.stderr = sys.stdout = open(sm.log[0], "w")
import anndata as ad  # noqa: E402
import jax  # noqa: E402
import scdef as scd  # noqa: E402

a = data.dense_counts(ad.read_h5ad(sm.input.prepared))
dev = jax.devices()[0]
print("device", dev, "cells", a.n_obs, "genes", a.n_vars, flush=True)
t0 = time.time()
m = scd.scDEF(a, counts_layer="counts", batch_key="Batch", seed=int(sm.params.seed))
m.learn(stopping=sm.params.stopping)
seconds = time.time() - t0
try:
    stats = dev.memory_stats() or {}
except Exception:  # some backends have no memory statistics
    stats = {}
final_loss = float(m.final_loss())
# A fit whose loss becomes non-finite is recorded as diverged: its wall time is not that of a fit. scDEF stops such a
# fit, and its default minibatch keeps an epoch at 90 steps or fewer, which avoids the divergence of 40,000 cells and
# more.
status = "ok" if math.isfinite(final_loss) else "diverged"
rec = dict(method="scDEF", size=sm.wildcards.size, n_cells=int(a.n_obs), n_genes=int(a.n_vars), status=status,
           batch_size=int(m.auto_batch_size()),
           runtime_s=round(seconds, 2), final_loss=final_loss, layer_sizes=[len(f) for f in m.factor_lists],
           stopping=str(sm.params.stopping), epochs=[len(e) for e in m.elbos],
           gpu_peak_bytes=stats.get("peak_bytes_in_use"), device=str(dev), seed=int(sm.params.seed))
json.dump(rec, open(sm.output.json, "w"), indent=1)
print(json.dumps(rec))
