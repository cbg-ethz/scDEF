"""Decompose the kept batch-annotated model (rule decompose)."""
import json
import os
import sys
import time

sys.path.insert(0, snakemake.scriptdir)  # noqa: F821
from _benchmark import data, fitting  # noqa: E402

sm = snakemake  # noqa: F821
sys.stderr = sys.stdout = open(sm.log[0], "w")

import anndata as ad  # noqa: E402
import scdef as scd  # noqa: E402

dec_cfg = sm.params.decomposition
a = data.dense_counts(ad.read_h5ad(sm.input.data))
ref = scd.scDEF.load(os.path.join(os.path.dirname(sm.input.fitted), "model"), adata=a)
t0 = time.time()
dec = scd.scDEF.decompose_batch_effects(ref, top_layer=int(dec_cfg["top_layer"]))
scd.tl.filter(dec, batch_key=sm.params.batch_key, **dec_cfg["filter"])
rec = dict(top_layer=int(dec_cfg["top_layer"]), minutes=round((time.time() - t0) / 60, 1),
           layer_sizes=[len(f) for f in dec.factor_lists])
fitting.save(dec, sm.output.model)
fitting.write_json(dict(source="decomposed from batch/best", decomposed=rec), sm.output.log)
print(json.dumps(rec))
