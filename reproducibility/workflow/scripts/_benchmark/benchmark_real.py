"""The real-data benchmark input: one AnnData per data set that every method reads, its marker lists, and the derived
planaria markers.

The input contains the cells and genes the scDEF models were fitted on (``results/data/<d>/prepared.h5ad``), raw counts
in ``X`` and ``layers["counts"]`` (sparse, float32), the two annotation levels of the 2024 benchmark (the coarse labels
prefixed "h"), the batch as ``Batch``, and the covariates of the 2024 scaled input.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp


# --------------------------------------------------------------------------- labels
def _rule_map(c, rules):
    """The first matching rule's label, else the label itself; rules: [kind, pattern, label] with kind
    startswith | endswith | contains."""
    for kind, pat, to in rules:
        if (kind == "startswith" and c.startswith(pat)) or (kind == "endswith" and c.endswith(pat)) or \
                (kind == "contains" and pat in c):
            return to
    return c


def _map_labels(values, spec):
    values = pd.Series(np.asarray(values).astype(str))
    if "rules" in spec:
        return values.map(lambda c: _rule_map(c, spec["rules"]))
    if "map" in spec:
        if spec.get("case_insensitive"):
            # the IFN annotation spells "B Activated", the 2024 dictionary "B activated"; unmapped labels are kept
            low = {k.lower(): v for k, v in spec["map"].items()}
            return values.map(lambda c: low.get(c.lower(), c))
        return values.map(lambda c: spec["map"].get(c, c))
    return values


def labels(obs, spec):
    """The two annotation levels {fine name: labels, coarse name: "h" + labels}."""
    fine_spec, coarse_spec = spec["fine"], spec["coarse"]
    fine = obs[fine_spec["obs"]].astype(str)
    if "suffix" in fine_spec:
        s = fine_spec["suffix"]
        fine = pd.Series([f"{c}{s['sep']}{b}" if s["when_contains"] in c else c
                          for c, b in zip(fine, obs[s["obs"]].astype(str))], index=obs.index)
    coarse = _map_labels(obs[coarse_spec["obs"]].astype(str).to_numpy(), coarse_spec)
    lv = spec["hierarchy_obs"]
    return {lv[0]: fine.to_numpy(), lv[1]: ("h" + coarse).to_numpy()}


# --------------------------------------------------------------------------- input
COVARIATES = ("total_counts", "pct_counts_mt", "n_counts")      # those of the 2024 scaled input, where present


def build_input(prepared, spec):
    """The benchmark input of one data set from its prepared AnnData."""
    import anndata as ad
    hobs = list(spec["hierarchy_obs"])
    counts = sp.csr_matrix(prepared.layers["counts"]).astype(np.float32) if not sp.issparse(
        prepared.layers["counts"]) else prepared.layers["counts"].astype(np.float32).tocsr()
    if spec.get("prelabelled"):
        # the human pancreas and the colorectal cancer data contain their labels, batch and depth
        obs = prepared.obs[hobs + ["Batch", "total_counts"]].copy()
        obs.index = obs.index.astype(str)
        for k in hobs + ["Batch"]:
            obs[k] = pd.Categorical(obs[k].astype(str))
    else:
        obs = pd.DataFrame(index=prepared.obs_names.astype(str))
        for k, v in labels(prepared.obs, spec).items():
            obs[k] = pd.Categorical(v)
        if spec.get("batch"):
            obs["Batch"] = pd.Categorical(prepared.obs[spec["batch"]].astype(str).to_numpy())
        for k in COVARIATES:
            if k in prepared.obs:
                obs[k] = prepared.obs[k].to_numpy().astype(float)
        if "total_counts" not in obs:
            obs["total_counts"] = np.asarray(counts.sum(1)).ravel()
    out = ad.AnnData(X=counts, obs=obs, var=pd.DataFrame(index=prepared.var_names.astype(str)))
    out.layers["counts"] = counts.copy()
    if not spec.get("prelabelled") and "transcript_id" in prepared.var:
        out.var["transcript_id"] = prepared.var["transcript_id"].astype(str).to_numpy()
    out.uns["hierarchy_obs"] = hobs
    return out


def input_info(a, spec, dataset, source):
    hobs = list(spec["hierarchy_obs"])
    return dict(data=dataset, n_cells=int(a.n_obs), n_genes=int(a.n_vars), source=source, hierarchy_obs=hobs,
                batch_column=spec.get("batch"),
                label_counts={k: a.obs[k].value_counts().to_dict() for k in hobs},
                batch_counts=a.obs["Batch"].value_counts().to_dict() if "Batch" in a.obs else None)


# --------------------------------------------------------------------------- markers
def match_markers(markers, fine_labels):
    """Re-key the marker lists to the labels' own spelling (case-insensitive); keys matching no label are dropped
    and reported, since the 2024 signature accuracy looks every marker key up among the labels."""
    by_low = {c.lower(): c for c in fine_labels}
    kept = {by_low[k.lower()]: list(v) for k, v in markers.items() if k.lower() in by_low}
    dropped = sorted(k for k in markers if k.lower() not in by_low)
    return kept, dropped


def planaria_markers(a, derived, fine_key):
    """Markers per fine type from the derived marker table (index: gene; column clusters_neoblasts: the type), in the
    order the types first appear; transcript ids mapped to the gene names of the input."""
    tx2name = dict(zip(a.var["transcript_id"].astype(str), a.var_names.astype(str))) if "transcript_id" in a.var \
        else {}
    out = {}
    for ct in pd.unique(a.obs[fine_key].astype(str)):
        genes = derived.index[derived["clusters_neoblasts"].astype(str) == ct].astype(str)
        if len(genes):                  # a type without markers is left out (the 2024 code divides by its length)
            out[ct] = [tx2name.get(g, g) for g in genes]
    return out


def markers_record(a, spec, markers, source):
    hobs = list(spec["hierarchy_obs"])
    fine = set(a.obs[hobs[0]].astype(str))
    genes = set(a.var_names)
    markers, dropped = match_markers(markers, fine)
    missing = {ct: [g for g in gs if g not in genes] for ct, gs in markers.items()}
    missing = {ct: gs for ct, gs in missing.items() if gs}
    return dict(markers=markers, source=source, missing_from_genes=missing, marker_keys_matching_no_label=dropped,
                types_without_markers=sorted(fine - set(markers)))


def derive_markers(a, fine_key, logfc_min, pct_min, top, padj_max, log=print):
    """Seurat FindAllMarkers defaults on the input (counts in X): for each type against all other cells, a Wilcoxon
    test on log-normalized counts (1e4) of the genes with log2 fold change >= logfc_min (Seurat: log2 of mean(expm1)
    + 1) and detected in >= pct_min of either group; Bonferroni over all genes; the top `top` by fold change kept if
    the adjusted p-value is below padj_max. Returns (all tested genes, kept markers)."""
    from scipy.stats import mannwhitneyu
    X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    lib = np.asarray(X.sum(1)).ravel()
    norm = sp.diags(1e4 / lib) @ X
    logn = norm.copy()
    logn.data = np.log1p(logn.data)
    y = a.obs[fine_key].astype(str).to_numpy()
    genes = a.var_names.astype(str).to_numpy()
    rows = []
    for t in sorted(set(y)):
        g, r = y == t, y != t
        mean_g = np.asarray(norm[g].mean(0)).ravel()
        mean_r = np.asarray(norm[r].mean(0)).ravel()
        lfc = np.log2(mean_g + 1) - np.log2(mean_r + 1)
        pct_g = np.asarray((X[g] > 0).mean(0)).ravel()
        pct_r = np.asarray((X[r] > 0).mean(0)).ravel()
        keep = np.where((lfc >= logfc_min) & (np.maximum(pct_g, pct_r) >= pct_min))[0]
        Lg, Lr = logn[g][:, keep].toarray(), logn[r][:, keep].toarray()
        p = mannwhitneyu(Lg, Lr, axis=0, alternative="two-sided").pvalue if len(keep) else np.array([])
        padj = np.minimum(p * len(genes), 1.0)
        for j, k in enumerate(keep):
            rows.append(dict(gene=genes[k], clusters_neoblasts=t, avg_log2FC=lfc[k], pct_1=pct_g[k], pct_2=pct_r[k],
                             p_val=p[j], p_val_adj=padj[j], n_cells=int(g.sum())))
        log(f"{t}: {len(keep)} genes tested")
    full = pd.DataFrame(rows)
    kept = (full.sort_values(["clusters_neoblasts", "avg_log2FC"], ascending=[True, False])
                .groupby("clusters_neoblasts").head(top))
    kept = kept[kept["p_val_adj"] < padj_max]
    return full, kept.set_index("gene")[["clusters_neoblasts"]]
