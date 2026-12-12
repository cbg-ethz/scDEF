"""The scoring protocol of the benchmarks and its metrics.

1. The 2024 metrics (``workflow/scripts/_benchmark/evaluate.py`` of scDEF 0.8.0: hierarchy accuracy, hierarchical signature
   consistency, signature accuracy and sparsity, cell-type and batch ARI and ASW), computed for one method at a time,
   in two versions:

   - ``corrected=True`` (the paper's ``scores.csv``): two bugs of the package's ``scdef.utils.hierarchy_utils`` are
     corrected here:
       * cluster naming (comparators): ``get_hierarchy_from_clusters(use_names=False)`` names a clustering's nodes by
         their position in the string-sorted labels, and ``get_cluster_obs_association_scores`` and
         ``simplify_hierarchy`` by ``range(number of clusters)``, while the signatures, sizes and cell assignments use
         the actual labels; with 11 or more clusters at a level ("h10" sorts before "h2") or factors that win no cell,
         nodes are mismatched. Here nodes are named by their labels.
       * hierarchy accuracy (every method): ``compare_hierarchies`` counts a group's own children as false positives
         (they are "not below" another group that is above the group), capping a correctly nested group with two
         children at 0.67. Here "not below" a group is every group except itself and those truly below it.
   - ``corrected=False`` (``scores_2024_verbatim.csv``): the package's 2024 helpers, verbatim.

   The cluster-to-label association scores are computed from contingency tables (the 2024 code sliced the AnnData
   for every pair of cluster and label); the arithmetic, the order of the candidates and the ties are those of the
   2024 code.

2. The clustering protocol: proportions of the
   weights for the non-negative factor models; cell-type ARI, AMI, homogeneity and completeness from KMeans at
   k = number of types (nSBM: its level closest to k); Leiden best of five as a supplementary ARI; batch ARI from
   Leiden at resolution 1.0 (nSBM: its finest level); ASW on the same representation.

3. The signature readouts: factor models read through the most enriched factor at the
   finest level; signature precision and AUPRC against the marker lists; and, for the simulations, level recovery,
   level signatures (and their AUPRC), the batch-specific and shared groups, their nesting, and layer sizes.

The scDEF path uses the package as a user would (``scd.tl.get_hierarchy``, ``assign_obs_to_factors``,
``get_signatures_dict``, ``get_sizes_dict``, ``scd.tl.marker_genes``). Settings come from config
``benchmarks.scoring``.
"""
import re
from collections import ChainMap

import numpy as np
import pandas as pd


def _num(name):
    m = re.search(r"(\d+)$", str(name))
    return (int(m.group(1)) if m else -1, str(name))


def _hu():
    from scdef.utils import hierarchy_utils
    return hierarchy_utils


def _su():
    from scdef.utils import score_utils
    return score_utils


# =========================================================================== 1. hierarchy helpers
def hierarchy_from_clusters(levels, use_names=False, corrected=True, level_prefix="h"):
    """For each cluster of each level but the last, its parent: the cluster of the next level with the largest Jaccard
    index of cells (the package's get_hierarchy_from_clusters, from contingency tables). corrected: nodes named by
    their labels (use_names=True)."""
    if corrected:
        use_names = True
    hierarchy = {}
    prefixes = [level_prefix * level for level in range(len(levels))]
    for level in range(len(levels) - 1):
        lo = np.asarray(levels[level])
        up = np.asarray(levels[level + 1])
        u_lo, i_lo = np.unique(lo, return_inverse=True)
        u_up, i_up = np.unique(up, return_inverse=True)
        n = np.zeros((len(u_lo), len(u_up)), dtype=np.int64)
        np.add.at(n, (i_lo.ravel(), i_up.ravel()), 1)
        s_lo, s_up = n.sum(1), n.sum(0)
        for i, cluster in enumerate(u_lo):
            jac = n[i].astype(float) / (s_lo[i] + s_up - n[i]).astype(float)
            j = int(np.argmax(jac))
            name = f"{cluster}" if use_names else f"{prefixes[level]}{i}"
            parent = f"{u_up[j]}" if use_names else f"{prefixes[level + 1]}{j}"
            hierarchy.setdefault(parent, []).append(name)
    return hierarchy


def simplify_hierarchy(hierarchy, layer_names, layer_sizes, factor_names=None, corrected=True):
    """The package's simplify_hierarchy; corrected: the nodes of each layer are the hierarchy's own names (by number),
    not range(layer size)."""
    hu = _hu()
    if corrected and factor_names is None:
        nodes = set(hierarchy) | {c for cs in hierarchy.values() for c in cs}
        factor_names = [sorted([n for n in nodes if re.fullmatch(re.escape(ln) + r"\d+", str(n))], key=_num)
                        for ln in layer_names]
        layer_sizes = [len(f) for f in factor_names]
    return hu.simplify_hierarchy(hierarchy, layer_names, layer_sizes, factor_names=factor_names)


def _candidates(levels, layer_names, corrected):
    """The (cluster name, level) candidates in the order the 2024 code scores them."""
    out = []
    for li, z in enumerate(levels):
        if corrected:
            names = sorted(set(map(str, z)), key=_num)
        else:
            names = [f"{layer_names[li]}{k}" for k in range(len(np.unique(z)))]
        out += [(nm, li) for nm in names]
    return out


def assign_obs_to_clusters(obs, levels, layer_names, obs_keys, cluster_names=(), corrected=True):
    """For each label of each annotation level, the cluster (of any level) with the largest F1 of cells (the package's
    assign_obs_to_clusters with compute_cluster_obs_association_score); ties to the first candidate. Returns
    (label -> cluster, cluster -> label) merged over the annotation levels as the package (ChainMap)."""
    if not isinstance(obs_keys, list):
        obs_keys = [obs_keys]
    if not obs.index.is_unique:
        raise ValueError("cell names must be unique (the 2024 score counts cells by name)")
    cand = _candidates(levels, layer_names, corrected)
    if len(cluster_names) > 0:
        keep = set(map(str, cluster_names))
        cand = [c for c in cand if c[0] in keep]
    zs = [np.asarray(z).astype(str) for z in levels]
    assigned, matched = [], []
    for key in obs_keys:
        col = obs[key]
        y = col.astype(object).to_numpy()
        a_k, m_k = {}, {}
        for val in pd.unique(col):
            Y = y == val
            n_y = float(Y.sum())
            scores = []
            for name, li in cand:
                K = zs[li] == name
                tp = float((K & Y).sum())
                fp = float(K.sum()) - tp
                fn = n_y - tp
                scores.append(2 * tp / (2 * tp + fp + fn))
            best = cand[int(np.argmax(scores))][0]
            a_k[val] = best
            m_k[best] = val
        assigned.append(a_k)
        matched.append(m_k)
    return dict(ChainMap(*assigned)), dict(ChainMap(*matched))


def compare_hierarchies(inf_complete, true_complete, corrected=True):
    """Hierarchy accuracy: mean over the true groups of the F1 of the groups found below them. corrected: a group's
    false positives are groups below it that are neither truly below it nor itself (the 2024 code also counted the
    group's own children, through the groups below its ancestors)."""
    hu = _hu()
    if not corrected:
        return hu.compare_hierarchies(inf_complete, true_complete)
    fi = hu.flatten_hierarchy(inf_complete)
    ft = hu.flatten_hierarchy(true_complete)
    levels = list(ft.keys())
    every = set(levels) | {g for below in ft.values() for g in below}
    scores = []
    for hrc in levels:
        true_below = ft[hrc]
        true_not_below = every - set(true_below) - {hrc}
        inf_below = fi[hrc]
        tp = sum(1 for g in inf_below if g in true_below)
        fp = sum(1 for g in inf_below if g in true_not_below)
        fn = sum(1 for g in true_below if g not in inf_below)
        scores.append(1 if fp == 0 and len(true_below) == 0 else hu.compute_fscore(tp, fp, fn))
    return np.mean(scores)


def true_hierarchy(obs, hierarchy_obs):
    return hierarchy_from_clusters([obs[o].astype(str).values for o in hierarchy_obs], use_names=True)


def _obs_vals(obs, keys):
    vals = [obs[k].astype("category").cat.categories for k in keys]
    return list(set([v for sub in vals for v in sub]))


# =========================================================================== 1. the 2024 metrics
def hierarchy_accuracy_clusters(obs, keys, levels, true_h, corrected):
    hu = _hu()
    hierarchy = hierarchy_from_clusters(levels, corrected=corrected)
    layer_names = ["h" * level for level in range(len(levels))]
    layer_sizes = [len(np.unique(c)) for c in levels]
    simplified = simplify_hierarchy(hierarchy, layer_names, layer_sizes, corrected=corrected)
    _, matches = assign_obs_to_clusters(obs, levels, layer_names, keys, hu.get_nodes_from_hierarchy(simplified),
                                        corrected=corrected)
    annotated = hu.annotate_hierarchy(simplified, matches)
    vals = _obs_vals(obs, keys)
    return compare_hierarchies(hu.complete_hierarchy(annotated, vals), hu.complete_hierarchy(true_h, vals), corrected)


def hierarchy_accuracy_scdef(m, keys, true_h, corrected):
    import scdef as scd
    from scdef.utils.factor_utils import assign_obs_to_factors
    hu = _hu()
    simplified = scd.tl.get_hierarchy(m, simplified=True)
    _, matches = assign_obs_to_factors(m, keys, hu.get_nodes_from_hierarchy(simplified))
    annotated = hu.annotate_hierarchy(simplified, matches)
    vals = _obs_vals(m.adata.obs, keys)
    return compare_hierarchies(hu.complete_hierarchy(annotated, vals), hu.complete_hierarchy(true_h, vals), corrected)


def signature_consistency(var_names, hierarchy, signatures, scores, sizes, top_genes):
    """Hierarchical signature consistency (2024): for each parent with children, the Jaccard index of its top genes and
    those of the size-weighted mean of its children's max-normalised scores."""
    su = _su()
    var_names = pd.Index(var_names)
    overlaps = []
    for parent, children in hierarchy.items():
        if len(children) > 0:
            gs = np.array([scores[c] / np.max(scores[c]) for c in children])
            sz = np.array([sizes[c] for c in children])
            sz = sz / np.sum(sz)
            consensus = var_names[np.argsort(np.sum(sz[:, None] * gs, axis=0))[::-1]].tolist()
            overlaps.append(su.jaccard_similarity([signatures[parent][:top_genes], consensus[:top_genes]]))
    return 0.0 if len(overlaps) == 0 else np.mean(overlaps)


def _signature_scores(assignments, signatures, markers, top_genes):
    su = _su()
    out = []
    for ct in markers:
        sig = signatures[assignments[ct]][:top_genes]
        mk = markers[ct]
        non = [m for m in markers if m not in mk]          # as the 2024 code: iterates over the type names
        out.append(su.score_signature(sig, mk, non))
    return out


def metrics_2024_clusters(obs, var_names, outs, metrics, keys, true_h, markers, batch_key, corrected, top_genes):
    """The 2024 evaluate_methods for one clustering method (outs: the run_multiple_resolutions dictionary).
    Returns {metric: value} in the 2024 row order; signature accuracy as the list of per-type scores."""
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    su = _su()
    levels = outs["assignments"]
    v = {m: np.nan for m in metrics}
    if "Hierarchy accuracy" in metrics:
        v["Hierarchy accuracy"] = hierarchy_accuracy_clusters(obs, keys, levels, true_h, corrected)
    if "Hierarchical signature consistency" in metrics:
        layer_names = ["h" * level for level in range(len(levels))]
        simplified = simplify_hierarchy(hierarchy_from_clusters(levels, corrected=corrected), layer_names,
                                        [len(np.unique(c)) for c in levels], corrected=corrected)
        v["Hierarchical signature consistency"] = signature_consistency(var_names, simplified, outs["signatures"],
                                                                        outs["scores"], outs["sizes"], top_genes)
    if "Signature accuracy" in metrics:
        layer_names = ["h" * level for level in range(len(levels))]
        asg, _ = assign_obs_to_clusters(obs, levels, layer_names, keys, corrected=corrected)
        v["Signature accuracy"] = _signature_scores(asg, outs["signatures"], markers, top_genes)
    if "Signature sparsity" in metrics:
        ginis = []
        for node in outs["scores"]:
            arr = outs["scores"][node] - np.min(outs["scores"][node])
            ginis.append(0.0 if np.var(arr) == 0.0 else su.gini(arr))
        v["Signature sparsity"] = np.mean(ginis)
    if "Cell Type ARI" in metrics:
        v["Cell Type ARI"] = adjusted_rand_score(obs[keys[0]], levels[0])
    if "Cell Type ASW" in metrics:
        v["Cell Type ASW"] = silhouette_score(outs["latents"][0], obs[keys[0]])
    has_batch = batch_key in obs.columns
    if "Batch ARI" in metrics and has_batch:
        v["Batch ARI"] = 0.0 if len(obs[batch_key].unique()) == 1 else adjusted_rand_score(obs[batch_key], levels[0])
    if "Batch ASW" in metrics and has_batch:
        v["Batch ASW"] = 0.0 if len(obs[batch_key].unique()) == 1 else silhouette_score(outs["latents"][0],
                                                                                         obs[batch_key])
    return v


def metrics_2024_scdef(m, metrics, keys, true_h, markers, batch_key, corrected, top_genes, max_layers):
    """The 2024 evaluate_methods for a scDEF model, with its per-layer ARI rows (Learned<i>vsTrue<j>,
    Learned<i>vsBatch) appended in the 2024 order."""
    import scdef as scd
    from scdef.utils.factor_utils import assign_obs_to_factors
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    su = _su()
    obs = m.adata.obs
    v = {k: np.nan for k in metrics}
    if "Hierarchy accuracy" in metrics:
        v["Hierarchy accuracy"] = hierarchy_accuracy_scdef(m, keys, true_h, corrected)
    if "Hierarchical signature consistency" in metrics:
        sigs, scs = m.get_signatures_dict(scores=True)
        v["Hierarchical signature consistency"] = signature_consistency(
            m.adata.var_names, scd.tl.get_hierarchy(m, simplified=True), sigs, scs, m.get_sizes_dict(), top_genes)
    if "Signature accuracy" in metrics:
        asg, _ = assign_obs_to_factors(m, keys)
        v["Signature accuracy"] = _signature_scores(asg, m.get_signatures_dict(), markers, top_genes)
    if "Signature sparsity" in metrics:
        _, scs = m.get_signatures_dict(scores=True)
        v["Signature sparsity"] = np.mean([su.gini(scs[n] - np.min(scs[n])) for n in scs])
    extra = {}
    if "Cell Type ARI" in metrics:
        v["Cell Type ARI"] = adjusted_rand_score(obs[keys[0]], obs["L0"])
        for j, key in enumerate(keys):
            for i in range(max_layers):
                extra[f"Learned{i}vsTrue{j}"] = adjusted_rand_score(obs[key], obs[m.layer_names[i]]) \
                    if m.n_layers > i else np.nan
    if "Cell Type ASW" in metrics:
        v["Cell Type ASW"] = silhouette_score(m.adata.obsm["X_L0"], obs[keys[0]])
    has_batch = batch_key in obs.columns
    if "Batch ARI" in metrics and has_batch:
        if len(obs[batch_key].unique()) == 1:
            v["Batch ARI"] = 0.0
        else:
            v["Batch ARI"] = adjusted_rand_score(obs[batch_key], obs["L0"])
            for i in range(max_layers):
                if m.n_layers > i:
                    extra[f"Learned{i}vsBatch"] = adjusted_rand_score(obs[batch_key], obs[m.layer_names[i]])
    if "Batch ASW" in metrics and has_batch:
        v["Batch ASW"] = 0.0 if len(obs[batch_key].unique()) == 1 else silhouette_score(m.adata.obsm["X_L0"],
                                                                                         obs[batch_key])
    v.update(extra)
    return v


def flatten(values):
    """List metrics (signature accuracy) averaged, the per-type values returned separately (2024 gather)."""
    vals, per_type = {}, {}
    for metric, v in values.items():
        if isinstance(v, (list, tuple, np.ndarray)):
            per_type[metric] = [float(x) for x in v]
            v = float(np.mean(v)) if len(v) else np.nan
        vals[metric] = float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan
    return vals, per_type


# =========================================================================== 2. clustering protocol
def protocol_base(method):
    if method == "Leiden_Ward":
        return "PCA"
    if method == "scDEF_1L_Ward":
        return "scDEF_1L"
    return method[:-5] if method.endswith("_Ward") else method


def protocol_representation(method, latent, proportion_methods):
    X = np.asarray(latent, dtype=np.float64)
    if protocol_base(method) in proportion_methods:
        if X.min() < 0:
            raise ValueError(f"{method}: negative weights, cannot take proportions")
        X = X / np.maximum(X.sum(1, keepdims=True), 1e-12)
    return X


def _leiden(X, resolutions, cfg):
    import anndata as ad
    import scanpy as sc
    b = ad.AnnData(np.asarray(X, dtype=np.float32))
    sc.pp.neighbors(b, use_rep="X", random_state=cfg["neighbors_random_state"])
    out = []
    lc = cfg["leiden"]
    for res in resolutions:
        sc.tl.leiden(b, resolution=res, random_state=lc["random_state"], flavor=lc["flavor"],
                     n_iterations=lc["n_iterations"], key_added="p")
        out.append((res, b.obs["p"].astype(str).to_numpy()))
    return out


def protocol_values(obs, celltype_key, batch_key, method, cfg, latent=None, levels=None):
    """-> ({metric: value}, the label-free clustering for the batch metrics, description)."""
    from sklearn import metrics as skm
    from sklearn.cluster import KMeans
    y = obs[celltype_key].astype(str).to_numpy()
    k = int(len(np.unique(y)))
    prop = set(cfg["proportion_methods"])
    if latent is not None:
        X = protocol_representation(method, latent, prop)
        main = KMeans(k, n_init=cfg["kmeans"]["n_init"], random_state=cfg["kmeans"]["random_state"]).fit_predict(
            X).astype(str)
        sweep = _leiden(X, cfg["protocol_resolutions"], cfg)
        batch_cl = sweep[0][1]                                   # resolution 1.0
        leiden_best = max(skm.adjusted_rand_score(y, c) for _, c in sweep)
        how = dict(representation="proportions" if protocol_base(method) in prop else "embedding",
                   cell_type="KMeans, k = %d" % k, batch="Leiden, resolution 1.0")
    else:
        lv = [np.asarray(c).astype(str) for c in levels]
        sizes = [len(np.unique(c)) for c in lv]
        main = lv[int(np.argmin([abs(s - k) for s in sizes]))]   # ties: the finer level
        batch_cl = lv[0]
        leiden_best = max(skm.adjusted_rand_score(y, c) for c in lv)
        how = dict(representation="own levels", cell_type="level with size closest to k = %d (%d)" % (
            k, len(np.unique(main))), batch="finest level")
    vals = {"Cell Type ARI": float(skm.adjusted_rand_score(y, main)),
            "Cell Type AMI": float(skm.adjusted_mutual_info_score(y, main)),
            "Cell Type homogeneity": float(skm.homogeneity_score(y, main)),
            "Cell Type completeness": float(skm.completeness_score(y, main)),
            "Cell Type ARI (Leiden, best of five)": float(leiden_best)}
    if latent is not None:
        vals["Cell Type ASW"] = float(skm.silhouette_score(X, y))
    if batch_key is not None and batch_key in obs:
        b = obs[batch_key].astype(str).to_numpy()
        vals["Batch ARI"] = float(skm.adjusted_rand_score(b, batch_cl))
        if latent is not None:
            vals["Batch ASW"] = float(skm.silhouette_score(X, b))
    how.update(k=k, batch_clusters=int(len(np.unique(batch_cl))), cell_type_clusters=int(len(np.unique(main))))
    return vals, batch_cl, how


# =========================================================================== 3. signature readouts
def enriched_factors(weights, labels, groups):
    """For each group, the column with the largest mean normalised weight in the group over the mean outside it."""
    W = np.asarray(weights, dtype=float)
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
    labels = np.asarray(labels).astype(str)
    out = {}
    for g in groups:
        G = labels == str(g)
        if G.any() and not G.all():
            out[str(g)] = int(np.argmax(W[G].mean(0) / np.maximum(W[~G].mean(0), 1e-12)))
    return out


def apply_signature_readout(res, weights, labels, markers, factor_signatures, top_genes):
    """Signature accuracy with each type read through its most enriched factor at the finest level; the previous value
    is kept as "Signature accuracy (largest-weight readout)"."""
    su = _su()
    v = res["fixed"]["values"]
    if "Signature accuracy" not in v:
        return
    pick = enriched_factors(weights, labels, list(markers))
    per = {}
    for ct, mk in markers.items():
        if ct in pick:
            sig = list(factor_signatures[pick[ct]])[:top_genes]
            non = [m for m in markers if m not in mk]
            per[ct] = float(su.score_signature(sig, mk, non))
    v["Signature accuracy (largest-weight readout)"] = v["Signature accuracy"]
    v["Signature accuracy"] = float(np.mean(list(per.values()))) if per else np.nan
    res["signature_readout"] = dict(rule="most enriched factor at the finest level", per_type=per, picks=pick)


def signature_precision_auprc(markers, picks, signatures, scores, var_names, top, common=None):
    """For each type with markers: the cluster or factor picked for it, the fraction of the first n genes of its
    signature that are markers (n = min(top, markers among the genes)), and the average precision of its scores
    over every gene against the markers; means over the types and the per-type values.

    common: the genes on which every method of the data set is scored. Each method has its own genes (2,000 for the
    methods on highly variable genes, 4,000 for NMF, scHPF and f-scLVM, all the genes of the input for scDEF and the
    Ward baselines), so the fraction of marker genes, and with it the chance level of the AUPRC, differs between
    methods. With `common`, the signature, the scores and the markers are
    restricted to these genes for every method; None keeps each method's own genes."""
    from sklearn.metrics import average_precision_score
    genes = np.asarray(var_names).astype(str)
    keep = np.ones(len(genes), bool) if common is None else np.isin(genes, np.asarray(list(common)).astype(str))
    gset = set(genes[keep])
    prec, aps, per = [], [], {}
    for ct, mk in markers.items():
        mk = [g for g in mk if g in gset]
        k = picks.get(str(ct))
        if not mk or k is None or k not in signatures:
            continue
        n = min(top, len(mk))
        sig = [g for g in signatures[k] if g in gset]
        p_ = len(set(sig[:n]) & set(mk)) / n
        ap = np.nan
        if scores is not None and k in scores:
            y = np.isin(genes[keep], mk).astype(int)
            sc_ = np.nan_to_num(np.asarray(scores[k], float), nan=-np.inf)[keep]
            ap = float(average_precision_score(y, sc_))
        prec.append(p_)
        aps.append(ap)
        per[str(ct)] = dict(key=str(k), precision=p_, auprc=ap)

    def mean(v):
        return float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else np.nan
    return mean(prec), mean(aps), per


def add_signature_precision(res, markers, picks, signatures, scores, var_names, top, common=None):
    p_, ap, per = signature_precision_auprc(markers, picks, signatures, scores, var_names, top, common)
    res["fixed"]["values"]["Signature precision"] = p_
    res["fixed"]["values"]["Signature AUPRC"] = ap
    res["signature_precision"] = per


def best_f1_picks(labels, clusters, groups):
    """For each group, the cluster with the largest F1 score."""
    y = np.asarray(labels).astype(str)
    z = np.asarray(clusters).astype(str)
    tab = pd.crosstab(pd.Series(y, name="g"), pd.Series(z, name="k"))
    f1 = 2 * tab.to_numpy() / (tab.sum(1).to_numpy()[:, None] + tab.sum(0).to_numpy()[None, :])
    gs = set(map(str, groups))
    return {str(g): str(tab.columns[int(np.argmax(f1[i]))]) for i, g in enumerate(tab.index) if str(g) in gs}


def factor_marker_signatures(counts, var_names, latent):
    """Marker scores (scd.tl.marker_scores_from_usages, the cNMF gene spectra scores) of a factor model's finest-level
    factors from the counts and the proportions of its weights: (key -> ranked genes, key -> scores), key str(k) for
    weight column k."""
    import scdef as scd
    W = np.asarray(latent, dtype=float)
    P = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
    B = scd.tl.marker_scores_from_usages(counts, P)
    g = np.asarray([str(x) for x in var_names])
    return ({str(k): list(g[np.argsort(-B[k])]) for k in range(B.shape[0])},
            {str(k): B[k] for k in range(B.shape[0])})


# =========================================================================== 3. simulation metrics
def auprc(gene_scores, var_names, up):
    """Average precision of one cluster's or factor's scores over every gene against a group's true up-regulated
    genes."""
    from sklearn.metrics import average_precision_score
    if gene_scores is None or not len(up):
        return np.nan
    y = np.isin(np.asarray(var_names).astype(str), list(up)).astype(int)
    if y.sum() == 0:
        return np.nan
    return float(average_precision_score(y, np.nan_to_num(np.asarray(gene_scores, dtype=float), nan=-np.inf)))


def level_metrics(obs, levels, signatures, truth, true_levels, top, gene_scores=None, var_names=None):
    """Level recovery and level signatures. levels: [(name, labels)], finest first; signatures: cluster -> ranked
    genes; truth: level -> group -> up-regulated genes. For each true level: the method's level with the highest ARI
    (ties: the finest), each group matched to its best-F1 cluster there, the fraction of the first n genes of its
    signature that are true up genes (n = min(top, their number)) and the AUPRC."""
    from sklearn.metrics import adjusted_rand_score
    out = {}
    for tl in true_levels:
        y = obs[tl].astype(str).to_numpy()
        aris = [float(adjusted_rand_score(y, np.asarray(z).astype(str))) for _, z in levels]
        j = int(np.argmax(aris))
        name, z = levels[j]
        z = np.asarray(z).astype(str)
        tab = pd.crosstab(pd.Series(y, name="true"), pd.Series(z, name="method"))
        tab = tab[sorted(tab.columns, key=_num)]
        size_g = tab.sum(1).to_numpy()[:, None]
        size_k = tab.sum(0).to_numpy()[None, :]
        f1 = 2 * tab.to_numpy() / (size_g + size_k)
        groups, scores, aps = {}, [], []
        for i, g in enumerate(tab.index):
            k = tab.columns[int(np.argmax(f1[i]))]
            up = truth[tl].get(g, [])
            n = min(top, len(up))
            sig = signatures.get(k)
            sc_g = np.nan if (n == 0 or sig is None) else len(set(sig[:n]) & set(up)) / n
            ap = auprc((gene_scores or {}).get(k), var_names, up) if gene_scores is not None else np.nan
            groups[g] = dict(cluster=str(k), f1=float(f1[i].max()), cluster_cells=int(tab[k].sum()),
                             group_cells=int(size_g[i, 0]), n_true_up=len(up), n_top=n,
                             signature_missing=sig is None, score=sc_g, auprc=ap,
                             top_genes=list(sig[:n]) if sig else None)
            scores.append(sc_g)
            aps.append(ap)
        out[tl] = dict(n_groups=int(len(tab.index)), recovery=aris[j], method_level=name, method_level_index=j,
                       method_level_clusters=int(len(set(z))), aris=dict(zip([n for n, _ in levels], aris)),
                       signatures=float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan,
                       signatures_auprc=float(np.nanmean(aps)) if np.isfinite(aps).any() else np.nan,
                       groups=groups)
    return out


def enriched_level_signatures(res, obs, weights, factor_signatures, truth, finest, top, factor_scores=None,
                              var_names=None):
    """Level signatures at the finest true level read through the most enriched factor, when the method's best level
    for it is its finest (the level whose weights are saved); the previous value kept as signatures_largest_weight."""
    rec = res["levels"].get(finest)
    if rec is None or rec.get("method_level_index") != 0:
        return
    pick = enriched_factors(weights, obs[finest], list(truth[finest]))
    scores, aps = [], []
    for g, up in truth[finest].items():
        n = min(top, len(up))
        if n and g in pick:
            # a layer with a single factor has no marker genes (scd.tl.marker_genes skips it): no signature, as in
            # level_metrics (a degenerate decomposition)
            if factor_signatures[pick[g]] is None:
                continue
            sig = list(factor_signatures[pick[g]])
            scores.append(len(set(sig[:n]) & set(up)) / n)
            if factor_scores is not None:
                aps.append(auprc(factor_scores[pick[g]], var_names, up))
    rec["signatures_largest_weight"] = rec["signatures"]
    rec["signatures"] = float(np.mean(scores)) if scores else np.nan
    if factor_scores is not None:
        rec["signatures_auprc_largest_weight"] = rec.get("signatures_auprc")
        rec["signatures_auprc"] = float(np.nanmean(aps)) if aps else np.nan
    rec["signature_readout"] = "most enriched factor at the finest level"


def _best_f1(G, z):
    best, bf1 = None, -1.0
    for k in sorted(set(z), key=_num):
        K = z == k
        f1 = 2 * float((G & K).sum()) / (G.sum() + K.sum())
        if f1 > bf1:
            best, bf1 = k, f1
    return best, bf1


def batch_groups(obs, finest, groups, rule, fine="GroupC"):
    """Shared and batch-specific groups at a method's finest level: a cluster is batch-specific with >= min_fraction
    of its cells from one batch and >= min_cells cells; a true specific group is kept when its best-F1 cluster has
    F1 >= min_f1 and is batch-specific, a shared group when it is not; shared_split: the share of the cells of the
    shared groups in batch-specific clusters."""
    z = np.asarray(finest).astype(str)
    batch = obs["Batch"].astype(str).to_numpy()
    y = obs[fine].astype(str).to_numpy()
    tab = pd.crosstab(pd.Series(z, name="cluster"), pd.Series(batch, name="batch"))
    size = tab.sum(1)
    called = set(tab.index[(tab.max(1) / size >= rule["min_fraction"]) & (size >= rule["min_cells"])])
    spec = sorted(set(groups.loc[groups["kind"] == "specific", fine].astype(str)))
    shared = sorted(set(groups.loc[groups["kind"] == "shared", fine].astype(str)))
    per, kept = {}, 0
    for g in spec:
        best, bf1 = _best_f1(y == g, z)
        ok = bf1 >= rule["min_f1"] and best in called
        kept += int(ok)
        per[g] = dict(cluster=best, f1=bf1, cluster_called_specific=best in called, kept=ok)
    sh = np.isin(y, shared)
    split = float(np.isin(z[sh], list(called)).mean()) if sh.any() else np.nan
    shared_kept, per_shared = 0, {}
    for g in shared:
        best, bf1 = _best_f1(y == g, z)
        ok = bf1 >= rule["min_f1"] and best not in called
        shared_kept += int(ok)
        per_shared[g] = dict(cluster=best, f1=bf1, cluster_called_specific=best in called, kept=ok)
    return dict(n_specific_true=len(spec), specific_kept=kept if spec else np.nan, n_shared_true=len(shared),
                shared_split=split, shared_kept=shared_kept if shared else np.nan, clusters=int(len(size)),
                clusters_called_specific=len(called), specific=per, shared=per_shared)


def knn_batch_groups(obs, X, groups, k=15, fine="GroupC"):
    """Shared and batch-specific groups from the k nearest neighbours (Euclidean) of every cell in a representation,
    without clustering.

    shared: for each cell of a shared group, the number of its neighbours in the same group and from another batch,
    over k times the fraction of the other cells of its group from another batch, averaged over the cells of each
    group and then over groups: 1 when the group is found and its batches are mixed as at random, near 0 when it is
    split by batch or not found. specific: the fraction of the neighbours of each cell of a batch-specific group in
    the same group, averaged likewise: 1 when the group is kept apart, about 0.5 when it is merged with one sibling."""
    from sklearn.neighbors import NearestNeighbors
    y = obs[fine].astype(str).to_numpy()
    batch = obs["Batch"].astype(str).to_numpy()
    spec = sorted(set(groups.loc[groups["kind"] == "specific", fine].astype(str)))
    shared = sorted(set(groups.loc[groups["kind"] == "shared", fine].astype(str)))
    idx = NearestNeighbors(n_neighbors=int(k) + 1).fit(np.asarray(X, dtype=np.float64)).kneighbors(
        return_distance=False)[:, :int(k)]
    same = y[idx] == y[:, None]
    other = batch[idx] != batch[:, None]
    per_shared, per_spec = {}, {}
    for g in shared:
        cells = np.where(y == g)[0]
        b = batch[cells]
        counts = pd.Series(b).value_counts()
        p_other = (len(cells) - counts.reindex(b).to_numpy()) / max(len(cells) - 1, 1)
        per_shared[g] = float(np.mean((same[cells] & other[cells]).sum(1) / (int(k) * np.maximum(p_other, 1e-12))))
    for g in spec:
        per_spec[g] = float(same[y == g].mean())
    return dict(shared=float(np.mean(list(per_shared.values()))) if shared else np.nan,
                specific=float(np.mean(list(per_spec.values()))) if spec else np.nan,
                per_shared=per_shared, per_specific=per_spec, k=int(k))


def scib_batch_groups(obs, X, groups, fine="GroupC"):
    """Shared and batch-specific groups by two standard scib-metrics scores, with the finest simulated groups as
    labels (Supplementary Figure sims_batch_groups A): the batch removal adapted silhouette (scib_metrics.bras), which
    scores the mixing of the batches within each label present in more than one batch, here the shared groups, and
    the isolated label score (scib_metrics.isolated_labels), the silhouette of each label present in the fewest
    batches against all other cells, here the batch-specific groups. Both at their scib-metrics defaults, as in the
    integration benchmark on real data; both in [0, 1], higher is better."""
    import scib_metrics
    y = obs[fine].astype(str).to_numpy()
    batch = obs["Batch"].astype(str).to_numpy()
    spec = sorted(set(groups.loc[groups["kind"] == "specific", fine].astype(str)))
    shared = sorted(set(groups.loc[groups["kind"] == "shared", fine].astype(str)))
    n_batches = pd.Series(batch).groupby(y).nunique()
    isolated = sorted(n_batches.index[n_batches == n_batches.min()].astype(str))
    if isolated != spec:
        raise ValueError(f"isolated labels {isolated} differ from the batch-specific groups {spec}")
    if sorted(n_batches.index[n_batches > 1].astype(str)) != shared:
        raise ValueError("the labels in more than one batch differ from the shared groups")
    X = np.asarray(X, dtype=np.float32)
    return dict(shared=float(scib_metrics.bras(X, y, batch)), specific=float(scib_metrics.isolated_labels(X, y, batch)),
                isolated=isolated)


def nesting(obs, levels, groups, kept, min_f1, fine="GroupC", parent_level="GroupB"):
    """Batch-specific groups nested under their shared parent: kept (batch_groups) and, at the method's level with the
    best ARI to the parent level, the cluster holding most of the group's cells also holds most of the cells of each
    sibling and has F1 >= min_f1 with the parent."""
    from sklearn.metrics import adjusted_rand_score
    zs = [np.asarray(z).astype(str) for _, z in levels]
    names = [n for n, _ in levels]
    y_c = obs[fine].astype(str).to_numpy()
    y_b = obs[parent_level].astype(str).to_numpy()
    aris_b = [float(adjusted_rand_score(y_b, z)) for z in zs]
    i_coarse = int(np.argmax(aris_b))
    coarse = zs[i_coarse]
    spec = sorted(set(groups.loc[groups["kind"] == "specific", fine].astype(str)))
    per, n_nested = {}, 0
    for g in spec:
        G = y_c == g
        parent = pd.Series(y_b[G]).mode().iloc[0]
        siblings = sorted(set(y_c[(y_b == parent) & ~G]))
        kc = pd.Series(coarse[G]).mode().iloc[0]
        joined = all(pd.Series(coarse[y_c == s]).mode().iloc[0] == kc for s in siblings) if siblings else False
        P, K = y_b == parent, coarse == kc
        f1p = 2 * float((P & K).sum()) / (P.sum() + K.sum())
        is_kept = bool(kept.get(g, {}).get("kept") in (True, "True"))
        ok = bool(is_kept and joined and f1p >= min_f1)
        n_nested += int(ok)
        per[g] = dict(kept=is_kept, parent=parent, siblings=siblings, coarse_cluster=kc, joined_with_siblings=joined,
                      parent_f1=f1p, nested=ok)
    return dict(nested=n_nested if spec else np.nan, coarse_level=names[i_coarse], coarse_level_ari=aris_b[i_coarse],
                groups=per)


def comparator_levels(method, raw, sweeps, leiden_methods):
    """The levels of a method's saved run, named by their resolution or number of factors."""
    a = raw["assignments"]
    sweep = sweeps.get(method)
    if method == "nSBM" or sweep is None or len(sweep) != len(a):
        names = [f"level {i}" for i in range(len(a))]
    else:
        names = [("resolution %g" if method in leiden_methods else "K %g") % r for r in sweep]
    return [(n, np.asarray(x)) for n, x in zip(names, a)]


def comparator_sizes(method, raw, known, leiden_default):
    sizes = [int(len(set(x))) for x in raw["assignments"]]
    if method not in known:
        return dict(what="clusters at each level of the tree cut (the kept scDEF layer sizes, capped)", sizes=sizes,
                    all_levels=sizes, default_minus_8=None)
    if method in leiden_default:
        return dict(what="Leiden clusters at resolution 1.0 (default)", sizes=[sizes[0]], all_levels=sizes,
                    default_minus_8=sizes[0] - 8)
    if method == "nSBM":
        return dict(what="clusters at each nSBM level", sizes=sizes, all_levels=sizes, default_minus_8=None)
    return dict(what="clusters at each K of the sweep (no default)", sizes=sizes, all_levels=sizes,
                default_minus_8=None)


def scdef_sizes(m, true_sizes=(8, 4, 2)):
    sizes = [int(len(f)) for f in m.factor_names]
    nonempty = [int(m.adata.obs[ln].astype(str).nunique()) for ln in m.layer_names]
    matched = sorted(set(true_sizes) & set(sizes), reverse=True)
    return dict(what="factors per layer of the kept model", sizes=sizes, nonempty_clusters=nonempty,
                true_levels_matched=len(matched), matched=matched, l0_minus_8=sizes[0] - 8)
