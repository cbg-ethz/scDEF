"""The inputs of one data set of the true-depth grid (rule analysis_depth_prepare): the benchmark's
preparation (_benchmark.simulation: filters, level labels, ground truth, scDEF input) with the levels of the data set's
depth, after checking that every group is nested in one group of the level above (as the benchmark's nesting check)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import benchmark_io as io, sim_analyses_ids as ids, simulation as S  # noqa: E402

io.to_log(sm)
import pandas as pd  # noqa: E402

cfg = ids.depth_cfg(sm.params.sim, int(sm.params.depth))
meta = pd.read_csv(sm.input.meta, index_col=0)
coarse_first = list(reversed(cfg["hierarchy_obs"]))
nest, n_out = {}, 0
for parent, child in zip(coarse_first[:-1], coarse_first[1:]):
    tab = pd.crosstab(meta[child].astype(str), meta[parent].astype(str))
    out = int((tab.sum(1) - tab.max(1)).sum())
    nest[f"{child}->{parent}"] = dict(boundary_cells=out, parents={g: str(r.idxmax()) for g, r in tab.iterrows()})
    n_out += out
io.write_json(dict(ok=n_out <= cfg["max_boundary_cells"], boundary_cells=n_out, cells=int(len(meta)), **nest),
              sm.output.nesting)
print({k: v["boundary_cells"] for k, v in nest.items()}, "over", len(meta), "cells")
if n_out > cfg["max_boundary_cells"]:
    raise SystemExit(f"NESTING FAILED: {n_out} cells outside their parent group")

counts = pd.read_csv(sm.input.counts, index_col=0)
n0 = (counts.shape[1], counts.shape[0])
a = S.prepare(counts, meta, cfg)
a.write_h5ad(sm.output.h5ad, compression="gzip")
tr, tr_counts = S.truth(pd.read_csv(sm.input.defacs), a.var_names, cfg)
io.write_json(dict(up=tr, counts=tr_counts, rule="genes of the level's block with splatter DE factor > 1 for the "
                   "group, among the genes kept by the 2024 filter, ordered by DE factor"), sm.output.truth)
S.scdef_input(a, cfg).write_h5ad(sm.output.scdef_input, compression="gzip")
fine = cfg["hierarchy_obs"][0]
io.write_json(dict(id=sm.wildcards.dsim, depth=int(sm.params.depth), hierarchy_obs=cfg["hierarchy_obs"],
                   level_block=cfg["level_block"], cells_genes_simulated=list(n0), n_cells=int(a.n_obs),
                   n_genes=int(a.n_vars),
                   label_counts={k: a.obs[k].value_counts().to_dict() for k in cfg["hierarchy_obs"]},
                   groups_per_batch={b: sorted(set(a.obs.loc[a.obs["Batch"] == b, fine].astype(str)))
                                     for b in a.obs["Batch"].cat.categories},
                   up_genes_per_level={lv: {g: c["up_kept"] for g, c in v.items()} for lv, v in tr_counts.items()}),
              sm.output.info)
print(f"{sm.wildcards.dsim}: {a.n_obs} cells x {a.n_vars} genes")
