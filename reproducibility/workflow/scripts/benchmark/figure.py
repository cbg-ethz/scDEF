"""Draw one benchmark figure under the name the paper uses, with the numbers behind it (rules fig_*)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_figures as BF, benchmark_io as io, style  # noqa: E402

io.to_log(sm)
import pandas as pd  # noqa: E402

name = sm.params.figure
cfg = sm.params.cfg
inp = sm.input


def sim():
    return BF.Sim(cfg["sim"], cfg["figures"], cfg["ward"])


if name == "fig2_simulations":
    fig, nums = BF.fig2_simulations(sim(), pd.read_csv(inp.scores), pd.read_csv(inp.programs), pd.read_csv(inp.levels))
elif name == "supp_sims_all_metrics":
    fig, nums = BF.supp_sims_all_metrics(sim(), pd.read_csv(inp.scores))
elif name == "supp_sims_batch_groups":
    fig, nums = BF.supp_sims_batch_groups(sim(), pd.read_csv(inp.scores), pd.read_csv(inp.layers),
                                          pd.read_csv(inp.knn))
elif name == "supp_sims_celltypes":
    fig, nums = BF.supp_sims_celltypes(sim(), pd.read_csv(inp.scores))
elif name == "supp_sims_ward":
    fig, nums = BF.supp_sims_ward(sim(), pd.read_csv(inp.levels), pd.read_csv(inp.scores))
elif name == "realdata_benchmarks":
    sets = [tuple(s) for s in cfg["real"]["figure_sets"]]
    scores = {d: pd.read_csv(p) for (d, _), p in zip(sets, inp.scores)}
    fig, nums = BF.realdata_benchmarks(sets, scores, {d: bool(cfg["real"]["datasets"][d].get("batch")) for d, _ in sets})
elif name == "supp_realdata_ward":
    sets = [tuple(s) for s in cfg["real"]["ward_sets"]]
    fig, nums = BF.supp_realdata_ward(sets, {d: pd.read_csv(p) for (d, _), p in zip(sets, inp.scores)})
elif name == "simulation_procedure":
    fig, nums = BF.simulation_procedure(umaps=[("Low similarity", inp.low_h5ad, inp.low_pca),
                                               ("High similarity", inp.high_h5ad, inp.high_pca)])
elif name == "supp_cell_weights":
    fig, nums = BF.supp_cell_weights(pd.read_csv(inp.csv))
elif name == "supp_pc_levels":
    fig, nums = BF.supp_pc_levels(pd.read_csv(inp.csv), {s: v["label"] for s, v in cfg["sim"]["scenarios"].items()})
else:
    raise ValueError(name)
style.save(fig, os.path.splitext(sm.output.pdf)[0], dpi=sm.params.dpi)
nums.to_csv(sm.output.numbers, index=False)
print("wrote", sm.output.pdf, len(nums), "numbers")
