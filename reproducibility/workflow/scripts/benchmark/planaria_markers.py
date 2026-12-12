"""Planaria marker genes derived from the annotation of the benchmark input (rule bench_real_planaria_markers)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, benchmark_real as br  # noqa: E402

io.to_log(sm)
import anndata as ad  # noqa: E402

a = ad.read_h5ad(sm.input.h5ad)
p = sm.params.settings
full, kept = br.derive_markers(a, sm.params.fine_key, p["logfc_min"], p["pct_min"], p["top"], p["padj_max"])
full.to_csv(sm.output.full, index=False)
kept.to_csv(sm.output.markers)
per = kept.groupby("clusters_neoblasts").size()
print(f"{len(kept)} markers; per type {per.min()}-{per.max()} (median {int(per.median())}); types without markers: "
      f"{sorted(set(a.obs[sm.params.fine_key].astype(str)) - set(per.index))}")
