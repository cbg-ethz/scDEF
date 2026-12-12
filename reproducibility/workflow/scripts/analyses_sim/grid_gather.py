"""kappa_grid.csv or hyper_grid.csv from the scores of each fit, in the order of the paper's tables (rules
analysis_kappa_grid, analysis_hyper_grid). The hyperparameter grid's default fit of a data set is scored once and
reported in every grid of that data set."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
import pandas as pd  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

p = sm.params


def read(f):
    return pd.read_csv(f, float_precision="round_trip")      # every digit, so the table is the paper's to the bit


if p.mode == "kappa":
    df = pd.concat([read(f) for f in sm.input.scores], ignore_index=True)
else:
    frames = []
    for (g, ds, arg, v, default), f in zip(p.jobs, p.score_files):
        recs = read(f)
        gp = SA.parse_grid_id(ds, p.sim)
        base = pd.DataFrame(dict(grid=g, id=ds, similarity=gp["similarity"], de_prob=gp["de_prob"], rep=gp["rep"],
                                 arg=arg, setting=v, default=v == default, layer_sizes=recs["layer_sizes"]))
        frames.append(pd.concat([base, recs.drop(columns=["layer_sizes"])], axis=1))
    df = pd.concat(frames, ignore_index=True)
    # the paper's column order: its records carried the grid value as `value` (then overwritten by the metric's value)
    df = df[["grid", "id", "similarity", "de_prob", "rep", "arg", "value", "setting", "default", "layer_sizes", "level",
             "metric"]]
df.to_csv(sm.output[0], index=False)
print("wrote", sm.output[0], len(df), "rows")
