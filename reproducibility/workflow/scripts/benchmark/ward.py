"""A hierarchical-clustering baseline from saved outputs, no refit (rules bench_real_ward, bench_sim_ward).

- <M>_Ward: Ward linkage on the coordinates of the cells in method M's finest latent space, cut at the layer sizes of the
  kept scDEF model at every level.
- Leiden_Ward: the Leiden clusters at resolution 1.0 of the PCA run and its PCA coordinates; Ward on the cells placed
  at their cluster's mean; level 0 the Leiden clusters, the levels above cut at the upper layer sizes of scDEF (capped).
- scDEF_1L_Ward (simulations): the kept one-layer scDEF; cells assigned to their largest layer-0 weight; Ward on the
  cells placed at their factor's mean weights; level-0 signatures the factors' gene rankings, Wilcoxon above.
Signatures: Wilcoxon on log-normalized counts of every gene of the input. Runtime: the upstream step (the method's
whole run, or the one-layer fit's kept seed) plus the tree step.
"""
import os
import sys

sm = snakemake  # noqa: F821
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = str(int(sm.params.threads))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, methods as M  # noqa: E402

io.to_log(sm)
import platform  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import scanpy as sc  # noqa: E402

variant = sm.params.variant
ts = sm.params.target_sum
ref = io.read_json(sm.input.reference_fit)
rec = [r for r in ref["seeds"] if r["seed"] == ref["chosen_seed"]][0]
sizes = [int(x) for x in rec["layer_sizes"]]
info = dict(method=variant, data=sm.wildcards.get("dataset", sm.wildcards.get("sim")), status="running",
            started=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(), threads=int(sm.params.threads),
            reference_scdef=f"kept scDEF model (seed {ref['chosen_seed']})", reference_layer_sizes=sizes,
            settings=dict(linkage="scipy.cluster.hierarchy.ward", cut="cut_tree at the kept scDEF layer sizes",
                          signatures="Wilcoxon (scanpy rank_genes_groups) on log-normalised counts"
                          + ("; level 0: the factors' gene rankings" if variant == "scDEF_1L_Ward" else "")),
            versions=dict(scanpy=sc.__version__, numpy=np.__version__))

a = sc.read_h5ad(sm.input.h5ad)
c = a.layers["counts"]
a.X = (c.toarray() if hasattr(c, "toarray") else np.asarray(c)).astype(np.float64)
sc.pp.normalize_total(a, target_sum=ts)
sc.pp.log1p(a)

if variant == "scDEF_1L_Ward":
    from _benchmark import models
    fit = io.read_json(sm.input.fit)
    m = models.load(os.path.join(os.path.dirname(sm.input.fit), "model"), models.read_prepared(sm.input.scdef_input))
    if m.n_layers != len(sm.params.one_layer_sizes):
        raise RuntimeError(f"the one-layer model has layers of sizes {[len(f) for f in m.factor_names]}")
    upstream = 60 * float(fit["kept_seed_minutes"])
    info["five_seed_upstream_s"] = 60 * float(fit["five_seed_minutes"])
    t = time.time()
    latent = np.asarray(m.adata.obsm["X_L0"], dtype=np.float64)
    factor = m.adata.obs["L0"].astype(str).to_numpy()
    k = int(len(np.unique(factor)))
    req = [k] + [min(int(s), k) for s in sizes[1:]]
    from scipy.cluster import hierarchy as sch
    tree, got = M.ward_cut(sch.ward(M.mean_per_cell(latent, factor)), req)
    levels = [tree[:, j] for j in range(tree.shape[1])]
    sigs, fscores = m.get_signatures_dict(scores=True)
    var = np.asarray(m.adata.var_names)
    if list(a.var_names) != list(var):
        raise RuntimeError("genes differ between the model and the input")
    l0_sigs, l0_scores, l0_factor = [], [], []
    for cl in range(int(levels[0].max()) + 1):
        fs = np.unique(factor[levels[0] == cl])
        if len(fs) != 1:
            raise RuntimeError(f"level-0 cluster {cl} holds factors {fs}")
        l0_factor.append(str(fs[0]))
        l0_scores.append(np.asarray(fscores[fs[0]], dtype=np.float64))
        l0_sigs.append(np.asarray(sigs[fs[0]]))
    up = [M.ward_wilcoxon(a, lab, sm.params.testable_only) for lab in levels[1:]]
    outs = M.ward_assemble(levels, [np.array(l0_scores)] + [u[0] for u in up], [l0_sigs] + [u[1] for u in up], latent)
    info.update(upstream=f"one-layer scDEF (kept seed {fit['chosen_seed']}: fit minutes)",
                one_layer_factors=[len(f) for f in m.factor_names], factors_with_cells=k,
                level0_factor_of_cluster=l0_factor)
else:
    run = io.read_json(sm.input.run)
    if run.get("status") != "ok":
        raise RuntimeError(f"{sm.input.run}: the upstream method did not finish")
    latent = np.load(sm.input.latent).astype(np.float64)
    upstream = float(run["runtime_s"])
    t = time.time()
    groups = None
    if variant == "Leiden_Ward":
        raw = io.read_json(sm.input.outputs)
        if raw["obs_names"] != list(a.obs_names):
            raise RuntimeError("PCA cells differ from the input")
        groups = np.asarray(raw["assignments"][0]).astype(str)
        info.update(upstream="PCA run: Leiden resolution 1.0 and its PCA coordinates",
                    leiden_clusters=int(len(np.unique(groups))))
    else:
        info.update(upstream=f"{variant[:-5]} (runtime of its whole run)")
    outs, req, got, levels = M.ward(a, latent, sizes, sm.params.testable_only, groups=groups)
tree_s = time.time() - t
info.update(requested_sizes=req, cut_sizes=got, cut_mismatch=got != req)
M.save(outs, a.var_names, a.obs_names, os.path.dirname(sm.output.run), info, sm.params.signature_genes_saved)
info.update(status="ok", tree_s=round(tree_s, 2), upstream_s=round(upstream, 2), runtime_s=round(upstream + tree_s, 2),
            finished=time.strftime("%Y-%m-%d %H:%M:%S"))
io.write_json(info, sm.output.run)
print(f"done {variant}: tree {tree_s:.1f} s, levels {info['levels']}")
