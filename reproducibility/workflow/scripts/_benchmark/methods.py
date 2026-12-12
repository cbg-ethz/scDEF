"""The other methods of the benchmarks and the hierarchical-clustering (Ward) baselines.

Each method returns the output of the 2024 benchmark code (``workflow/scripts/_benchmark/other_methods.py`` of scDEF 0.8.0,
``run_multiple_resolutions``): per level of its resolution sweep the cell assignments (labels prefixed "h" per level),
the signature (ranked genes) and gene scores of every cluster or factor, and the latent space of the finest level.
Fixes to that code are part of the implementations here: Harmony through
harmonypy, scVI/Harmony/Scanorama embedded once and clustered at every resolution, schist's defaults for nSBM.

Settings come from config ``benchmarks.methods`` (passed as ``cfg``). This module runs in the environment of the other
methods (no scDEF); the Ward baselines of scDEF's one-layer model are in ``scripts/benchmark/ward.py``.
"""
import json
import os
import random
import time

import numpy as np
import pandas as pd


def threads_env(n):
    """Thread counts of the numerical libraries, set before they are imported (nSBM depends on them)."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = str(int(n))


# --------------------------------------------------------------------------- inputs
def load_input(path):
    import scanpy as sc
    a = sc.read_h5ad(path)
    counts = a.layers["counts"]
    counts = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    a.layers["counts"] = counts.astype(np.float64)       # the 2024 inputs contained dense counts
    a.X = a.layers["counts"].copy()
    return a


def select_genes(a, n_top, batch_key):
    """Seurat v3 on counts, batch-aware with a batch key (the 2024 run_*.py); all genes when n_top >= genes."""
    import scanpy as sc
    if n_top >= a.n_vars:
        return a, "all %d shared genes (n_top_genes %d >= genes)" % (a.n_vars, n_top)
    try:
        sc.pp.highly_variable_genes(a, n_top_genes=n_top, subset=True, layer="counts", flavor="seurat_v3",
                                    batch_key=batch_key)
        how = "seurat_v3 top %d" % n_top + (" (batch_key)" if batch_key else "")
    except ValueError as e:
        sc.pp.highly_variable_genes(a, n_top_genes=n_top, subset=True, layer="counts", flavor="seurat_v3")
        how = "seurat_v3 top %d without batch_key (%s)" % (n_top, e)
    return a, how


def lognorm(a, target_sum):
    import scanpy as sc
    a.X = a.layers["counts"].copy()
    sc.pp.normalize_total(a, target_sum=target_sum)
    sc.pp.log1p(a)


def scaled(a, target_sum, max_value):
    """f-scLVM's input on the real data (the X of the 2024 prepared inputs): log-normalized, depth and mitochondrial
    fraction regressed out (n_counts for planaria), scaled."""
    import scanpy as sc
    lognorm(a, target_sum)
    if "pct_counts_mt" in a.obs:
        covs = ["total_counts", "pct_counts_mt"]
    elif "n_counts" in a.obs:
        covs = ["n_counts"]
    else:
        covs = ["total_counts"]
    sc.pp.regress_out(a, covs)
    sc.pp.scale(a, max_value=max_value)
    return covs


# --------------------------------------------------------------------------- the 2024 output format
def _wilcoxon_scores(a, key):
    """Wilcoxon scores of every gene for clusters 0 .. max (scanpy rank_genes_groups against the rest)."""
    import scanpy as sc
    sc.tl.rank_genes_groups(a, key, method="wilcoxon")
    out = []
    for k in range(np.max(a.obs[key].unique().astype(int)) + 1):
        out.append(sc.get.rank_genes_groups_df(a, str(k)).set_index("names").loc[a.var_names]["scores"].values)
    return np.array(out)


def _ranked(var_names, scores):
    return [var_names[np.argsort(scores[k])[::-1]] for k in range(len(scores))]


def assemble(level_outputs, prefix="h"):
    """run_multiple_resolutions' dictionary from [(latent, gene scores, signatures, assignments)] per level."""
    assignments, signatures, scores, sizes, latents = [], {}, {}, {}, []
    for i, (latent, sc_, sg, asg) in enumerate(level_outputs):
        p = prefix * i
        asg = [f"{p}{x}" for x in asg]
        assignments.append(asg)
        latents.append(latent)
        uq, cts = np.unique(asg, return_counts=True)
        cnt = dict(zip(uq, cts))
        for k in range(len(sg)):
            name = f"{p}{k}"
            signatures[name] = list(sg[k])
            scores[name] = list(np.asarray(sc_[k]))
            sizes[name] = int(cnt.get(name, 0))
    return dict(latents=latents, signatures=signatures, assignments=assignments, scores=scores, sizes=sizes)


# --------------------------------------------------------------------------- one level of each method
def leiden_level(a, resolution):
    """PCA: the 2024 run_unintegrated (PCA, neighbors, Leiden, Wilcoxon on X), recomputed at every resolution."""
    import scanpy as sc
    sc.tl.pca(a)
    latent = a.obsm["X_pca"]
    sc.pp.neighbors(a)
    sc.tl.leiden(a, resolution=resolution)
    gs = _wilcoxon_scores(a, "leiden")
    return latent, gs, _ranked(a.var_names, gs), a.obs["leiden"].values.tolist()


def embedded_level(a, latent, rep, resolution):
    """scVI, Harmony, Scanorama: neighbors on a fixed embedding (once), Leiden, Wilcoxon on X."""
    import scanpy as sc
    a.obsm[rep] = latent
    if "neighbors" not in a.uns:
        sc.pp.neighbors(a, use_rep=rep)
    sc.tl.leiden(a, resolution=resolution)
    gs = _wilcoxon_scores(a, "leiden")
    return latent, gs, _ranked(a.var_names, gs), a.obs["leiden"].values.tolist()


def nmf_level(a, resolution, k_extra, min_own, random_state):
    """The 2024 run_nmf: NMF of log(1e4 x / total + 1) for k in [max(r - k_extra, 2), r + k_extra]; the largest k
    whose factors all have more than `min_own` own top genes (the smallest k always counts as such)."""
    from sklearn.decomposition import NMF
    X = a.layers["counts"]
    X = np.log(1e4 * X / np.sum(X, axis=1)[:, None] + 1)
    X[np.isnan(X)] = 0
    fits, n_modules = [], []
    k_range = np.arange(max(resolution - k_extra, 2), resolution + k_extra + 1).astype(int)
    for k in k_range:
        nmf = NMF(n_components=k, random_state=random_state)
        W = nmf.fit_transform(X)
        V = nmf.components_
        fits.append((W, V))
        owner = np.argmax(V, axis=0)
        m = 0
        if k > k_range[0]:
            for factor in range(k):
                genes = []
                for gene in np.argsort(V[factor])[::-1]:
                    if owner[gene] == factor:
                        genes.append(gene)
                        if len(genes) > min_own:
                            m += 1
                            break
                    else:
                        break
        else:
            m = k
        n_modules.append(m)
    best = np.where(n_modules == np.array(k_range))[0][-1]
    W, V = fits[best]
    return W, V, _ranked(a.var_names, V), np.argmax(W, axis=1).astype(str)


def schpf_level(a, resolution, k_extra, seed):
    """The 2024 run_schpf: scHPF on counts for each k around r (one trial per k); the lowest final loss. numpy's
    global seed is set at every resolution, before its first k, as the 2024 code."""
    import scipy.sparse
    import schpf
    X = scipy.sparse.coo_matrix(a.layers["counts"])
    models, losses = [], []
    np.random.seed(seed)
    for k in np.arange(max(resolution - k_extra, 2), resolution + k_extra + 1).astype(int):
        m = schpf.scHPF(k)
        m.fit(X)
        models.append(m)
        losses.append(m.loss[-1])
    best = models[np.argmin(losses)]
    cs = best.cell_score()
    gs = np.array(best.gene_score()).T
    return cs, gs, _ranked(a.var_names, gs), np.argmax(cs, axis=1).astype(str)


def muvi_level(a, resolution, r2_share, seed):
    """The 2024 run_muvi: MuVI (f-scLVM) with non-negative factors; the factors explaining r2_share of the variance."""
    import muvi
    a = a.copy()
    model = muvi.tl.from_adata(a, prior_mask_key=None, n_factors=int(resolution), nmf=True)
    model.fit(seed=seed)
    muvi.tl.variance_explained(model)
    cache = muvi.tools.utils.setup_cache(model)
    cache.factor_adata                                  # as the 2024 code (builds the cache's factor table)
    r2 = cache.factor_metadata[[f"r2_{vn}" for vn in model.view_names]].sum(1).sort_values(ascending=False)
    n = (r2.cumsum() / r2.sum() < r2_share).sum() + 1
    subset = r2.iloc[: int(n)].index.tolist()
    cs = model.get_factor_scores(factor_idx=subset)
    gs = model.get_factor_loadings(factor_idx=subset)["view_0"]
    muvi.tl.filter_factors(model, r2_thresh=r2_share)
    return cs, gs, _ranked(a.var_names, gs), np.argmax(cs, axis=1).astype(str)


def harmony(a, batch_key, seed):
    """harmonypy directly (harmonypy 2.x returns Z_corr as cells x dimensions; scanpy's wrapper transposes it)."""
    import harmonypy
    ho = harmonypy.run_harmony(a.obsm["X_pca"], a.obs, batch_key, random_state=seed, verbose=False)
    z = np.asarray(ho.Z_corr)
    return z if z.shape[0] == a.n_obs else z.T


def nsbm(a, batch_key, seed, min_share):
    """The 2024 run_nsbm with schist's defaults: PCA, neighbors (on Harmony with a batch key), nested SBM; the
    levels from the finest whose mean cluster has more than min_share of the cells and has no singleton."""
    import scanpy as sc
    import schist as scs
    a = a.copy()
    sc.tl.pca(a)
    if batch_key is not None:
        a.obsm["X_pca_harmony"] = harmony(a, batch_key, seed)
        sc.pp.neighbors(a, use_rep="X_pca_harmony")
    else:
        sc.pp.neighbors(a)
    scs.inference.fit_model(a, random_seed=seed)
    n_levels = len(a.obs.filter(like="nsbm_level").columns)
    min_level = 0
    for level in range(n_levels):
        vc = a.obs[f"nsbm_level_{level}"].value_counts()
        if np.mean(vc) > min_share * a.shape[0] and np.min(vc) > 1:
            min_level = level
            break
    levels = []
    for level in range(min_level, n_levels):
        gs = _wilcoxon_scores(a, f"nsbm_level_{level}")
        levels.append((a.obsm["X_pca"], gs, _ranked(a.var_names, gs), a.obs[f"nsbm_level_{level}"].values.tolist()))
    return levels


# --------------------------------------------------------------------------- one method
def run(method, a, batch_key, seed, cfg, info, fsclvm_input="scaled"):
    """Run one method on the gene-selected input; returns (2024 output dict, runtime in seconds), timed around the
    method as the 2024 run_*.py (gene selection and normalization excluded)."""
    import scanpy as sc
    ts = cfg["target_sum"]
    sweep = cfg["leiden_sweep"] if cfg["sweep"].get(method) == "leiden" else cfg["factor_sweep"]
    if method == "PCA":
        lognorm(a, ts)
        t = time.time()
        levels = [leiden_level(a, r) for r in sweep]
    elif method == "NMF":
        t = time.time()
        levels = [nmf_level(a, r, cfg["k_extra"], cfg["nmf_min_own_genes"], seed) for r in sweep]
    elif method == "scHPF":
        t = time.time()
        levels = [schpf_level(a, r, cfg["k_extra"], seed) for r in sweep]
    elif method == "fscLVM":
        import torch
        if fsclvm_input == "scaled":
            info["regressed_out"] = scaled(a, ts, cfg["scaled_max_value"])
        else:
            lognorm(a, ts)
            info["regressed_out"] = "none: log-normalised only (the X of the 2024 simulation input)"
        info["torch_device"] = "cuda" if torch.cuda.is_available() else "cpu"
        t = time.time()
        levels = [muvi_level(a, r, cfg["muvi_r2_share"], seed) for r in sweep]
    elif method == "nSBM":
        lognorm(a, ts)
        t = time.time()
        # graph-tool reads the seed 0 as a request for an entropy seed, and schist then also leaves the minimization
        # multithreaded, so a run with seed 0 cannot be reproduced; such runs get cfg["nsbm_seed_for_zero"] instead
        nsbm_seed = cfg["nsbm_seed_for_zero"] if int(seed) == 0 else seed
        info["nsbm_seed"] = int(nsbm_seed)
        levels = nsbm(a, batch_key, nsbm_seed, cfg["nsbm_min_mean_cluster_share"])
    elif method == "Harmony":
        lognorm(a, ts)
        t = time.time()
        sc.tl.pca(a)
        latent = harmony(a, batch_key, seed)
        levels = [embedded_level(a, latent, "X_pca_harmony", r) for r in sweep]
    elif method == "Scanorama":
        lognorm(a, ts)
        t = time.time()
        sc.tl.pca(a)
        order = np.argsort(a.obs[batch_key].astype(str).to_numpy(), kind="stable")
        contiguous = bool(np.all(order == np.arange(a.n_obs)))
        info["batches_reordered_for_scanorama"] = not contiguous
        b = a if contiguous else a[order].copy()          # scanorama needs each batch contiguous
        np.random.seed(seed)
        random.seed(seed)
        sc.external.pp.scanorama_integrate(b, batch_key)
        latent = np.asarray(b.obsm["X_scanorama"])
        if not contiguous:
            latent = latent[np.argsort(order)]
        levels = [embedded_level(a, latent, "X_scanorama", r) for r in sweep]
    elif method == "scVI":
        import scvi
        import torch
        t = time.time()
        b = a.copy()
        scvi.model.SCVI.setup_anndata(b, layer="counts", batch_key=batch_key)
        scvi.settings.seed = seed
        model = scvi.model.SCVI(b)
        model.train()
        latent = model.get_latent_representation()
        info["scvi_epochs"] = int(len(model.history["elbo_train"]))
        info["torch_device"] = "cuda" if torch.cuda.is_available() else "cpu"
        lognorm(a, ts)                                     # Wilcoxon on log-normalized counts
        levels = [embedded_level(a, latent, "X_scVI", r) for r in sweep]
    else:
        raise ValueError(f"unknown method {method}")
    return assemble(levels), time.time() - t


# --------------------------------------------------------------------------- saved outputs
def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable)


def save(outs, var_names, obs_names, d, info, n_genes_saved):
    """outputs.json (assignments, signatures truncated, score names, sizes, genes, cells), scores.npz (the score of
    every gene per cluster or factor), latent0.npy (the finest level's latent space)."""
    os.makedirs(d, exist_ok=True)
    sig = {k: list(map(str, v[:n_genes_saved])) for k, v in outs["signatures"].items()}
    names = list(outs["scores"].keys())
    np.savez_compressed(os.path.join(d, "scores.npz"),
                        **{f"s{i}": np.asarray(outs["scores"][n], dtype=np.float64) for i, n in enumerate(names)})
    lat = outs["latents"][0]
    lat = lat.to_numpy() if hasattr(lat, "to_numpy") else np.asarray(lat)
    np.save(os.path.join(d, "latent0.npy"), lat.astype(np.float64))
    write_json(dict(assignments=[list(map(str, x)) for x in outs["assignments"]], signatures=sig, score_names=names,
                    sizes={k: int(v) for k, v in outs["sizes"].items()}, var_names=list(map(str, var_names)),
                    obs_names=list(map(str, obs_names))), os.path.join(d, "outputs.json"))
    info["levels"] = [int(len(set(x))) for x in outs["assignments"]]
    info["latent0_shape"] = list(lat.shape)


def read_outputs(d):
    """A saved method run: (outputs.json, gene scores by name, latent0)."""
    raw = json.load(open(os.path.join(d, "outputs.json")))
    z = np.load(os.path.join(d, "scores.npz"))
    scores = {n: z[f"s{i}"] for i, n in enumerate(raw["score_names"])}
    return raw, scores, np.load(os.path.join(d, "latent0.npy"))


def versions():
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version()}
    for p in ("scanpy", "anndata", "numpy", "scipy", "scikit-learn", "leidenalg", "harmonypy", "scanorama",
              "scvi-tools", "torch", "muvi", "pyro-ppl", "scHPF", "schist", "numba"):
        try:
            out[p] = md.version(p)
        except Exception:
            pass
    return out


# --------------------------------------------------------------------------- Ward baselines
def mean_per_cell(latent, groups):
    """Each cell placed at its group's mean coordinates (2024 run_*_hclust 'avgs')."""
    groups = np.asarray(groups).astype(str)
    out = np.zeros_like(latent, dtype=np.float64)
    for g in np.unique(groups):
        idx = groups == g
        out[idx] = latent[idx].mean(0)
    return out


def ward_cut(Z, sizes):
    from scipy.cluster import hierarchy as sch
    tree = sch.cut_tree(Z, n_clusters=sizes)
    return tree, [int(len(np.unique(tree[:, j]))) for j in range(tree.shape[1])]


def ward_wilcoxon(a, labels, testable_only):
    """Wilcoxon scores of every gene per cluster 0 .. max against the rest, and the ranked genes. testable_only (real
    data): clusters of one cell are not tested and get zero scores. Without it (simulations), every cluster is tested,
    except that a cluster of one cell, which scanpy cannot test, is skipped in the same way (a one-layer scDEF model
    can keep a factor with one cell); other levels are tested as before."""
    import scanpy as sc
    lab = np.asarray(labels).astype(int).astype(str)
    a.obs["_lvl"] = pd.Categorical(lab)
    counts = pd.Series(lab).value_counts()
    if testable_only or (counts < 2).any():
        testable = sorted(counts.index[counts >= 2], key=int)
        sc.tl.rank_genes_groups(a, "_lvl", groups=testable, reference="rest", method="wilcoxon")
    else:
        sc.tl.rank_genes_groups(a, "_lvl", method="wilcoxon")
    scores = []
    for k in range(int(np.max(np.asarray(labels).astype(int))) + 1):
        try:
            v = sc.get.rank_genes_groups_df(a, str(k)).set_index("names").loc[a.var_names]["scores"].values
        except KeyError:
            v = np.zeros(a.n_vars)
        scores.append(v)
    scores = np.array(scores)
    return scores, [a.var_names[np.argsort(scores[k])[::-1]] for k in range(len(scores))]


def ward_assemble(levels, level_scores, level_sigs, latent):
    """The output dict from per-level labels (cut_tree integers), scores and signatures."""
    assignments, signatures, scores, sizes = [], {}, {}, {}
    for i, (lab, sc_, sg) in enumerate(zip(levels, level_scores, level_sigs)):
        prefix = "h" * i
        asg = [f"{prefix}{int(x)}" for x in lab]
        assignments.append(asg)
        uq, cts = np.unique(asg, return_counts=True)
        cnt = dict(zip(uq, cts))
        for k in range(len(sg)):
            name = f"{prefix}{k}"
            signatures[name] = list(map(str, sg[k]))
            scores[name] = np.asarray(sc_[k], dtype=np.float64).tolist()
            sizes[name] = int(cnt.get(name, 0))
    return dict(latents=[latent], signatures=signatures, assignments=assignments, scores=scores, sizes=sizes)


def ward(a, latent, sizes, testable_only, groups=None):
    """Ward linkage on the coordinates of the cells (or, with `groups`, on the cells placed at their group's mean: level 0 is
    the groups, the levels above cut at `sizes[1:]` capped at the number of groups), cut at `sizes`; Wilcoxon
    signatures on the log-normalized counts in a.X at every level. Returns (outputs, requested sizes, cut sizes)."""
    from scipy.cluster import hierarchy as sch
    if groups is None:
        req = [int(s) for s in sizes]
        Z = sch.ward(latent)
    else:
        k = int(len(np.unique(np.asarray(groups).astype(str))))
        req = [k] + [min(int(s), k) for s in sizes[1:]]
        Z = sch.ward(mean_per_cell(latent, groups))
    tree, got = ward_cut(Z, req)
    levels = [tree[:, j] for j in range(tree.shape[1])]
    lv_scores, lv_sigs = zip(*[ward_wilcoxon(a, lab, testable_only) for lab in levels])
    return ward_assemble(levels, lv_scores, lv_sigs, latent), req, got, levels
