"""The pbmc3k reference counts that splatEstimate reads (rule bench_sim_reference): genes x cells MatrixMarket of
integer counts, with the gene and cell names."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, simulation as S  # noqa: E402

io.to_log(sm)
import scipy.io  # noqa: E402

c = sm.params.reference
x, genes, cells = S.reference_counts(sm.input.h5ad, c["min_cells"], c["min_genes"], c["shape"])
tmp = sm.output.mtx + ".tmp.mtx"
scipy.io.mmwrite(tmp, x.T.tocoo(), field="integer")
os.replace(tmp, sm.output.mtx)
open(sm.output.genes, "w").write("\n".join(genes) + "\n")
open(sm.output.cells, "w").write("\n".join(cells) + "\n")
print("reference", x.shape, int(x.sum()))
