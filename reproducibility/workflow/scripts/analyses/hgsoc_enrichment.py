"""Enrichr over-representation of each HGSOC factor's top genes (MSigDB Hallmark 2020, GO Biological Process 2023),
layers 0-2, for the factor names of the HGSOC figures and Table S1.
Needs network access: gseapy fetches the libraries from Enrichr."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import scdef as scd  # noqa: E402

from _benchmark import figures_hgsoc  # noqa: E402

cfg = sm.params.cfg
e = cfg["enrichment"]
a = figures_hgsoc.data(sm.input.data, cfg["phases"])
pcol = figures_hgsoc.patient_colors(list(a.obs["patient_id"].cat.categories))
m = figures_hgsoc.load(fc.model_dir(sm.input.fitted), a, sm.params.kind, pcol, cfg["phases"])
enr = scd.tl.gsea(m, libs=tuple(e["libraries"]), layers=[int(k) for k in e["layers"]], top_genes=int(e["top_genes"]),
                  cutoff=float(e["cutoff"]))
enr.to_csv(sm.output[0])
print(enr.groupby("Gene_set").size())
