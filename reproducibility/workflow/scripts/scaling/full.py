"""Every cell of the colorectal data (rule scaling_full)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, scaling  # noqa: E402

io.to_log(sm)
a = scaling.full_colorectal({k: v for k, v in sm.input.items()})
a.write_h5ad(sm.output.h5ad, compression="gzip")
io.write_json(dict(cells=int(a.n_obs), genes=int(a.n_vars), patients=int(a.obs["Batch"].nunique())), sm.output.info)
print(a)
