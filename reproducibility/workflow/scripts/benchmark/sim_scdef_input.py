"""The AnnData every scDEF fit of one simulated data set reads (rule bench_sim_scdef_input)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, simulation as S  # noqa: E402

io.to_log(sm)
import anndata as ad  # noqa: E402

a = S.scdef_input(ad.read_h5ad(sm.input.h5ad), sm.params.sim)
a.write_h5ad(sm.output.h5ad, compression="gzip")
print(a)
