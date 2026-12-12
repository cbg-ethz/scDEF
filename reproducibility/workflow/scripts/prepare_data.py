"""Prepare one data set (rule prepare_data)."""
import json
import os
import sys
import time

sys.path.insert(0, snakemake.scriptdir)  # noqa: F821  (_benchmark)
from _benchmark import data  # noqa: E402

sm = snakemake  # noqa: F821
sys.stderr = sys.stdout = open(sm.log[0], "w")

t0 = time.time()
spec = sm.params.spec
cfg = dict(sm.params.preparation, visium_count_file=sm.params.visium_count_file)
raw = {k: v for k, v in sm.input.items()}
log = {}
a = data.prepare(spec["prepare"], raw, cfg, markers=sm.params.markers, log=log)
if a.raw is not None and "_index" in a.raw.var.columns:
    # Seurat conversions leave a reserved "_index" column in raw.var, which anndata cannot write back
    r = a.raw.to_adata()
    r.var = r.var.drop(columns="_index")
    a.raw = r
a.write_h5ad(sm.output.h5ad, compression="gzip")
info = dict(dataset=sm.wildcards.dataset, preparation=spec["prepare"], cells=int(a.n_obs), genes=int(a.n_vars),
            obs=list(map(str, a.obs.columns)), layers=list(a.layers), obsm=list(a.obsm),
            seconds=round(time.time() - t0, 1), **log)
json.dump(info, open(sm.output.info, "w"), indent=1)
print(json.dumps(info, indent=1))
