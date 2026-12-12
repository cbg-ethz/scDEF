"""The other methods of the simulation-side analyses, run in the environment of the other methods (no scDEF): the
programme runs at one level, and the two extra baselines.

- NMF_sparse_<a>: the benchmark's NMF (same input, K sweep, K choice, signatures, levels) with scikit-learn's L1
  penalty: l1_ratio = 1, alpha_W = a, alpha_H = "same" (a = 0 is the benchmark's NMF).
- PCA_drop<k>: the benchmark's PCA + Leiden + Wilcoxon with the neighbour graph built on the principal components
  after the first k; the latent space saved (and scored) is those components.

The method code is the benchmark's (``_benchmark.methods``), except ``nmf_level_penalised``: ``methods.nmf_level`` takes no
NMF keyword arguments, so its loop is repeated here with them (see the report of this module).
"""
import re
import time

import numpy as np

from . import methods as M


def nmf_name(alpha):
    return f"NMF_sparse_{float(alpha):g}"


def drop_name(k):
    return f"PCA_drop{int(k)}"


def alpha_of(name):
    return float(name.split("_")[-1])


def drop_of(name):
    return int(name[len("PCA_drop"):])


def extra_names(cfg):
    return [nmf_name(a) for a in cfg["alphas"]] + [drop_name(k) for k in cfg["drops"]]


def nmf_level_penalised(a, resolution, k_extra, min_own, random_state, **nmf_kwargs):
    """``methods.nmf_level`` (the 2024 run_nmf) with keyword arguments for scikit-learn's NMF."""
    from sklearn.decomposition import NMF
    X = a.layers["counts"]
    X = np.log(1e4 * X / np.sum(X, axis=1)[:, None] + 1)
    X[np.isnan(X)] = 0
    fits, n_modules = [], []
    k_range = np.arange(max(resolution - k_extra, 2), resolution + k_extra + 1).astype(int)
    for k in k_range:
        nmf = NMF(n_components=k, random_state=random_state, **nmf_kwargs)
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
    return W, V, M._ranked(a.var_names, V), np.argmax(W, axis=1).astype(str)


def pca_drop_level(a, resolution, k):
    """PCA, the neighbour graph on the components after the first k, Leiden, Wilcoxon on X, recomputed at every resolution."""
    import scanpy as sc
    sc.tl.pca(a)
    a.obsm["X_pca_drop"] = np.asarray(a.obsm["X_pca"])[:, k:]
    latent = a.obsm["X_pca_drop"]
    sc.pp.neighbors(a, use_rep="X_pca_drop")
    sc.tl.leiden(a, resolution=resolution)
    gs = M._wilcoxon_scores(a, "leiden")
    return latent, gs, M._ranked(a.var_names, gs), a.obs["leiden"].values.tolist()


def sparsity(outs):
    """Per level of a sparse NMF run: K, the shares of zero cell weights (W) and gene weights (H), and the factors
    whose weights are all zero."""
    out = []
    for i, W in enumerate(outs["latents"]):
        W = np.asarray(W)
        H = np.array([v for n, v in outs["scores"].items() if re.fullmatch("h{%d}\\d+" % i, n)])
        out.append(dict(level=i, K=int(W.shape[1]), W_zero=float((W == 0).mean()), H_zero=float((H == 0).mean()),
                        H_all_zero_factors=int((H.max(1) == 0).sum()), W_all_zero_factors=int((W.max(0) == 0).sum())))
    return out


def run_extra(method, a, seed, mcfg, xcfg, info):
    """One extra baseline on the gene-selected benchmark input over the benchmark's sweep; returns (outputs,
    runtime in seconds)."""
    if method.startswith("NMF_sparse_"):
        t = time.time()
        levels = [nmf_level_penalised(a, r, mcfg["k_extra"], mcfg["nmf_min_own_genes"], seed,
                                      l1_ratio=xcfg["l1_ratio"], alpha_W=alpha_of(method), alpha_H="same")
                  for r in mcfg["factor_sweep"]]
        outs = M.assemble(levels)
        rt = time.time() - t
        info["sparsity"] = sparsity(outs)
        return outs, rt
    if method.startswith("PCA_drop"):
        M.lognorm(a, mcfg["target_sum"])
        t = time.time()
        levels = [pca_drop_level(a, r, drop_of(method)) for r in mcfg["leiden_sweep"]]
        return M.assemble(levels), time.time() - t
    raise ValueError(f"unknown extra baseline {method}")


def run_programme_method(method, a, mcfg, pcfg, xcfg):
    """One method at one level on a programme simulation:
    NMF, scHPF, f-scLVM and sparse NMF at `factors`, PCA + Leiden at `resolution`. Returns the outputs."""
    seed, k, res = int(pcfg["seed"]), int(pcfg["factors"]), float(pcfg["resolution"])
    if method == "PCA":
        M.lognorm(a, mcfg["target_sum"])
        levels = [M.leiden_level(a, res)]
    elif method == "NMF":
        levels = [M.nmf_level(a, k, mcfg["k_extra"], mcfg["nmf_min_own_genes"], seed)]
    elif method == "scHPF":
        levels = [M.schpf_level(a, k, mcfg["k_extra"], seed)]
    elif method == "fscLVM":
        if pcfg["fscLVM_input"] == "scaled":
            M.scaled(a, mcfg["target_sum"], mcfg["scaled_max_value"])
        else:
            M.lognorm(a, mcfg["target_sum"])
        levels = [M.muvi_level(a, k, mcfg["muvi_r2_share"], seed)]
    elif method.startswith("NMF_sparse_"):
        levels = [nmf_level_penalised(a, k, mcfg["k_extra"], mcfg["nmf_min_own_genes"], seed,
                                      l1_ratio=xcfg["l1_ratio"], alpha_W=alpha_of(method), alpha_H="same")]
    else:
        raise ValueError(f"unknown programme method {method}")
    return M.assemble(levels)
