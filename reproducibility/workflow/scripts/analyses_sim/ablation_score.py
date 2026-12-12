"""Scores of the ablation (rule analysis_ablation_score): on the program
simulations, per fit the layer sizes, log-likelihood, weight concentration and best ARI with each true level, and per
program the gene precision of the `share` readout and the parent's placement, and per fit the layer-0 factors that match a
simulated group or program and those that match nothing (SA.matched_layer0); on the PBMCs, Spectra's coherence of every
program on the held-out cells of split 0, and per fit its record."""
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
import scipy.sparse as sps  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

cfg, pcfg = sm.params.cfg, sm.params.programmes
rows, fits = [], []
for ds in pcfg["ids"]:
    inp = sm.params.sim_inputs[ds]
    truth = json.load(open(os.path.join(os.path.dirname(inp), "truth.json")))
    obs = ad.read_h5ad(inp, backed="r").obs
    for v in cfg["variants"]:
        npz, js = sm.params.sim_fits[ds][v]
        fr, rs = SA.ablation_sim_rows(ds, obs, truth, v, npz, js, pcfg, defacs=sm.params.defacs[ds])
        fits.append(fr)
        rows += rs
progs, fits = pd.DataFrame(rows), pd.DataFrame(fits)
progs.to_csv(sm.output.sim_programmes, index=False)
fits.to_csv(sm.output.sim_fits, index=False)

rrows, rfits = [], []
for data in cfg["real"]["datasets"]:
    split = json.load(open(sm.params.splits[data]))
    a = ad.read_h5ad(sm.params.benchmark_inputs[data])
    if cfg["real"].get("cells", "train") == "train":   # with `all`, the coherence is in-sample and not reported
        a = a[a.obs_names.isin(split["test"])]
    D = (a.layers["counts"] > 0).astype(np.float32)
    D = D.toarray() if sps.issparse(D) else np.asarray(D)
    gi = {g: i for i, g in enumerate(map(str, a.var_names))}
    for v in cfg["real"].get("variants", cfg["variants"]):
        res = json.load(open(sm.params.real_fits[data][v]))
        fr, rs = SA.ablation_real_rows(data, v, res, D, gi, int(cfg["real"]["top"]))
        rfits.append(fr)
        rrows += rs
pd.DataFrame(rrows).to_csv(sm.output.real_coherence, index=False)
pd.DataFrame(rfits).to_csv(sm.output.real_fits, index=False)
with pd.option_context("display.width", 220, "display.max_columns", 30):
    print(progs.pivot_table(index="variant", columns="similarity", values=["gene_precision", "parent_cells_in_branch"],
                            aggfunc="median").round(2))
    print(pd.DataFrame(rfits).to_string(index=False))
