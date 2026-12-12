"""One figure of the simulation-side analyses (rules fig_<name> of rules/analyses_sim.smk): drawn by
_benchmark.sim_analyses_figures, written to the paper's file name (PDF and PNG), with the numbers behind it."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from _benchmark import sim_analyses_figures as F  # noqa: E402

name, p, i = sm.params.figure, sm.params, sm.input
if name == "supp_sims_programme_example":
    fig, numbers = F.supp_sims_programme_example(pd.read_csv(i.edges), p.dataset, p.model, i.data, i.h5ad, i.activity,
                                                 i.truth, i.defacs, programmes=pd.read_csv(i.programmes),
                                                 scatter=False)
elif name == "supp_readouts":
    fig, numbers = F.supp_readouts(pd.read_csv(i.programmes))
elif name == "supp_ablation":
    fig, numbers = F.supp_ablation(pd.read_csv(i.sim_programmes), pd.read_csv(i.sim_fits))
    numbers["tests"] = json.load(open(i.tests))["simulations"]
elif name == "supp_ablation_real":
    fig, numbers = F.supp_ablation_real(pd.read_csv(i.real_fits))
elif name == "supp_extra_baselines":
    fig, numbers = F.supp_extra_baselines(pd.read_csv(i.knn_all), pd.read_csv(i.knn_extra),
                                          pd.read_csv(i.programmes_extra), pd.read_csv(i.programmes))
elif name == "kappa_grid":
    fig, numbers = F.kappa_grid(pd.read_csv(i.table), list(p.weights))
elif name == "brd_grid":
    fig, numbers = F.brd_grid(pd.read_csv(i.table), p.grids, list(p.de_probs))
elif name == "structure_grid":
    fig, numbers = F.structure_grid(pd.read_csv(i.table), p.grids)
elif name == "supp_prior_shape":
    fig, numbers = F.shape_grid(pd.read_csv(i.table), p.grids)
else:
    raise ValueError(name)
fc.save(fig, sm.output.pdf, sm.output.png, dpi=int(p.cfg["dpi"].get(name, 300)))
plt.close(fig)
fc.write_json(numbers, sm.output.numbers)
print("wrote", sm.output.pdf)
