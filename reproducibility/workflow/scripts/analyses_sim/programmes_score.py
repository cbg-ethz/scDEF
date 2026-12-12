"""Scores of the simulated programs (rule analysis_programmes_score):
per data set, readout and program, the precision of the top 40 genes of the best-matching component, the Spearman
correlation of its cell scores with the true activity, and for scDEF the placement of the matched factor's tree parent.
Also programs_scores_extra.csv, the sparse NMF runs."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import json  # noqa: E402

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

cfg = sm.params.cfg
fits = sm.params.fits                     # the saved fits of each data set: name -> (npz, json)
extra = sm.params.extra_methods
rows, xrows = [], []
for ds in cfg["ids"]:
    d = os.path.dirname(sm.params.inputs[ds])
    truth = json.load(open(os.path.join(d, "truth.json")))
    act = np.load(os.path.join(d, "activity.npy"))
    obs = ad.read_h5ad(sm.params.inputs[ds], backed="r").obs
    files = {k: tuple(v) for k, v in fits[ds].items()}
    rows += SA.programme_rows(ds, obs, truth, act, {k: v for k, v in files.items() if k not in extra}, cfg)
    xrows += SA.extra_programme_rows(ds, truth, files, extra, cfg)
df = pd.DataFrame(rows)
df.to_csv(sm.output.scores, index=False)
pd.DataFrame(xrows).to_csv(sm.output.extra, index=False)
with pd.option_context("display.width", 220):
    for v in ("gene_precision", "cell_spearman"):
        print(f"\n{v} (best component by genes; mean over replicates)")
        print(df.pivot_table(index="method", columns=["similarity", "program"], values=v, aggfunc="mean").round(2))
print(len(df), "rows;", len(xrows), "rows of the sparse NMF runs")
