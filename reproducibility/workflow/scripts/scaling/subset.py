"""One nested subset, prepared as the colorectal benchmark input (rule scaling_subset)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, benchmark_real as br, scaling  # noqa: E402

io.to_log(sm)
import anndata as ad  # noqa: E402

full = ad.read_h5ad(sm.input.h5ad)
sub = scaling.nested_subset(full, sm.wildcards.size, int(sm.params.order_seed))
prepared = scaling.prepare(sub, sm.params.preparation)
prepared.write_h5ad(sm.output.prepared, compression="gzip")
inp = br.build_input(prepared, sm.params.spec)
inp.write_h5ad(sm.output.h5ad, compression="gzip")
io.write_json(dict(size=sm.wildcards.size, cells=int(prepared.n_obs), genes=int(prepared.n_vars),
                   patients=int(prepared.obs["Batch"].nunique()), order_seed=int(sm.params.order_seed)), sm.output.info)
print(f"{sm.wildcards.size}: {prepared.n_obs} cells x {prepared.n_vars} genes")
