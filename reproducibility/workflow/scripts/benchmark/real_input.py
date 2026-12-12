"""The benchmark input of one real data set, from its prepared AnnData (rule bench_real_input)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, benchmark_real as br  # noqa: E402

io.to_log(sm)
import anndata as ad  # noqa: E402

spec = sm.params.spec
prepared = ad.read_h5ad(sm.input.prepared)
a = br.build_input(prepared, spec)
a.write_h5ad(sm.output.h5ad, compression="gzip")
info = br.input_info(a, spec, sm.wildcards.dataset, source=os.path.relpath(sm.input.prepared))
io.write_json(info, sm.output.info)
print(f"{sm.wildcards.dataset}: {a.n_obs} cells x {a.n_vars} genes; obs {list(a.obs.columns)}")
