"""The marker lists of one real data set, matched to its labels (rule bench_real_markers)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, benchmark_real as br  # noqa: E402

io.to_log(sm)
import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402

spec = sm.params.spec
a = ad.read_h5ad(sm.input.h5ad)
fine_key = spec["hierarchy_obs"][0]
if sm.input.get("derived"):
    markers = br.planaria_markers(a, pd.read_csv(sm.input.derived, index_col=0), fine_key)
    source = f"derived from the annotation ({os.path.relpath(sm.input.derived)})"
else:
    markers = sm.params.markers or {}
    source = spec["markers"]["source"]
rec = br.markers_record(a, spec, markers, source)
io.write_json(rec, sm.output.json)
print(f"{len(rec['markers'])} types with markers; missing from the genes: {rec['missing_from_genes']}; "
      f"keys matching no label: {rec['marker_keys_matching_no_label']}")
