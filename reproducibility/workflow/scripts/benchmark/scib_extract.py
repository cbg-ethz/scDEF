"""The kept scDEF model's layer-0 weights of one integration data set, in input cell order (rule
bench_real_scib_extract)."""
import os
import sys

sm = snakemake  # noqa: F821
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, models  # noqa: E402

io.to_log(sm)
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

inp = ad.read_h5ad(sm.input.h5ad)
a = models.read_prepared(sm.input.data)
for k in list(sm.params.spec["hierarchy_obs"]) + ["Batch"]:
    a.obs[k] = inp.obs[k].to_numpy()
m = models.load(os.path.join(os.path.dirname(sm.input.fit), "model"), a)
assert list(m.adata.obs_names) == list(inp.obs_names)
X = np.asarray(m.adata.obsm["X_L0"], dtype=np.float64)
np.save(sm.output.npy, X)
print(X.shape)
