"""The benchmark input of one extra simulation of the hyperparameter grid (rule analysis_grid_sim_prepare): the
benchmark's preparation (_benchmark.simulation: nesting check, filters, labels, markers, ground truth) of a data set whose
id contains its de_prob."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import benchmark_io as io, sim_analyses as SA, simulation as S  # noqa: E402

io.to_log(sm)
import pandas as pd  # noqa: E402

cfg = sm.params.sim
ds = sm.wildcards.gsim
meta = pd.read_csv(sm.input.meta, index_col=0)
nest, n_boundary = S.nesting(meta)
ok = n_boundary <= cfg["max_boundary_cells"]
io.write_json(dict(ok=ok, boundary_cells=n_boundary, max_boundary=cfg["max_boundary_cells"], cells=int(len(meta)),
                   **nest), sm.output.nesting)
summary = {k: v["boundary_cells"] for k, v in nest.items()}
print(f"{ds} nesting: {summary} over {len(meta)} cells")
if not ok:
    raise SystemExit(f"NESTING FAILED for {ds}: {n_boundary} cells outside their parent group")
counts = pd.read_csv(sm.input.counts, index_col=0)
n0 = (counts.shape[1], counts.shape[0])
a = S.prepare(counts, meta, cfg)
a.write_h5ad(sm.output.h5ad, compression="gzip")
fine = cfg["hierarchy_obs"][0]
io.write_json(S.markers_record(pd.read_csv(sm.input.markers), a, fine), sm.output.markers)
tr, tr_counts = S.truth(pd.read_csv(sm.input.defacs), a.var_names, cfg)
io.write_json(dict(up=tr, counts=tr_counts, rule="genes of the level's block with splatter DE factor > 1 for the "
                   "group, among the genes kept by the 2024 filter, ordered by DE factor"), sm.output.truth)
p = SA.parse_grid_id(ds, cfg)
io.write_json(dict(id=ds, design={k: v for k, v in p.items() if k != "id"}, cells_genes_simulated=list(n0),
                   n_cells=int(a.n_obs), n_genes=int(a.n_vars), cells_removed=int(n0[0] - a.n_obs),
                   genes_removed=int(n0[1] - a.n_vars),
                   label_counts={k: a.obs[k].value_counts().to_dict() for k in cfg["hierarchy_obs"]},
                   batch_counts=a.obs["Batch"].value_counts().to_dict(),
                   groups_per_batch={b: sorted(set(a.obs.loc[a.obs["Batch"] == b, fine].astype(str)))
                                     for b in a.obs["Batch"].cat.categories},
                   nesting_boundary_cells=summary,
                   up_genes_per_level={lv: {g: c["up_kept"] for g, c in v.items()} for lv, v in tr_counts.items()}),
              sm.output.info)
print(f"{ds}: {a.n_obs} cells x {a.n_vars} genes")
