"""The simulation benchmark: data set ids, the preparation of the splatter output, its ground truth, and the input of
the scDEF fits.

Ids are ``<scenario>_fs<de_fscale>_r<rep>`` (30 data sets: {single, similar, distinct} x de_fscale {2.0, 0.5} x
replicates 0-4). Settings come from config ``benchmarks.sim``. The id helpers import nothing (the rule modules use them).
"""


# --------------------------------------------------------------------------- ids
def dataset_id(scenario, de_fscale, rep):
    return f"{scenario}_fs{float(de_fscale)}_r{int(rep)}"


def all_ids(cfg):
    """Replicate-major, as the paper's driver."""
    return [dataset_id(s, fs, r) for r in cfg["reps"] for s in cfg["scenarios"] for fs in cfg["de_fscales"]]


def parse_id(ds, cfg):
    scenario, fs, rep = ds.split("_")
    fs, rep = float(fs[2:]), int(rep[1:])
    sc = cfg["scenarios"][scenario]
    return dict(id=ds, scenario=scenario, de_fscale=fs, rep=rep, similarity=cfg["similarity"][str(fs)],
                de_prob=cfg["de_prob"], multi=sc["n_batches"] > 1,
                **{k: v for k, v in sc.items() if k != "label"})


def base(ds, cfg):
    p = parse_id(ds, cfg)
    return dict(id=ds, scenario=p["scenario"], de_fscale=p["de_fscale"], similarity=p["similarity"], rep=p["rep"])


# --------------------------------------------------------------------------- reference counts
def reference_counts(path, min_cells, min_genes, shape):
    """scanpy's pbmc3k (10x 3k PBMCs) filtered as SeuratData's pbmc3k: genes in >= min_cells cells, cells with >=
    min_genes genes. Returns (cells x genes integer counts, genes, cells)."""
    import numpy as np
    import pandas as pd

    import scanpy as sc
    import scipy.sparse as sp
    a = sc.read_h5ad(path)
    x = sp.csr_matrix(a.X)
    genes_ok = np.asarray((x > 0).sum(0)).ravel() >= min_cells
    cells_ok = np.asarray((x > 0).sum(1)).ravel() >= min_genes
    a = a[cells_ok, genes_ok].copy()
    x = sp.csr_matrix(a.X).astype(np.int64)
    if list(x.shape) != list(shape):
        raise ValueError(f"unexpected reference size {x.shape}; SeuratData's pbmc3k is {tuple(shape)}")
    return x, list(map(str, a.var_names)), list(map(str, a.obs_names))


# --------------------------------------------------------------------------- preparation
def nesting(meta):
    """Per child level, for each child group its cells per parent group; boundary = cells outside the majority."""
    import numpy as np
    import pandas as pd

    out, total = {}, 0
    for child, parent in (("GroupC", "GroupB"), ("GroupB", "GroupA"), ("GroupC", "GroupA")):
        tab = pd.crosstab(meta[child].astype(str), meta[parent].astype(str))
        rows = {}
        for g, r in tab.iterrows():
            r = r[r > 0]
            rows[g] = dict(parent=str(r.idxmax()), cells=int(r.sum()), outside=int(r.sum() - r.max()),
                           parents={str(k): int(v) for k, v in r.items()})
        n_out = int(sum(v["outside"] for v in rows.values()))
        out[f"{child}->{parent}"] = dict(boundary_cells=n_out, groups=rows)
        if parent != "GroupA" or child != "GroupC":
            total += n_out
    return out, total


def truth(defacs, var_names, cfg):
    """For each level and group, the genes of that level's block with splatter DE factor > 1 for the group, among the
    kept genes, ordered by DE factor."""
    import numpy as np
    import pandas as pd

    kept = set(var_names)
    res, counts = {}, {}
    for level, prefix in cfg["level_prefix"].items():
        lo, hi = cfg["level_block"][level]
        sub = defacs[defacs["level"] == level]
        nums = sub["gene"].str.replace("Gene", "").astype(int)
        if nums.min() != lo or nums.max() != hi:
            raise ValueError(f"{level}: DE factors cover genes {nums.min()}-{nums.max()}, expected {lo}-{hi}")
        res[level], counts[level] = {}, {}
        for g, gs in sub.groupby("group"):
            up = gs[gs["de_factor"] > 1].sort_values("de_factor", ascending=False)
            up_kept = [x for x in up["gene"] if x in kept]
            res[level][prefix + g] = up_kept
            counts[level][prefix + g] = dict(up=int(len(up)), up_kept=len(up_kept),
                                             down=int((gs["de_factor"] < 1).sum()), genes=int(len(gs)))
    return res, counts


def prepare(counts, meta, cfg):
    """The 2024 prepare_input.py: filter cells and genes, the level labels prefixed "", "h", "hh", cells ordered by
    batch (stable). Returns the benchmark input (X = counts)."""
    import numpy as np
    import pandas as pd

    import anndata as ad
    import scanpy as sc
    import scipy.sparse as sp
    if list(counts.columns) != list(meta.index):
        raise ValueError("counts columns and meta rows differ")
    if list(counts.index) != [f"Gene{i + 1}" for i in range(counts.shape[0])]:
        raise ValueError("unexpected gene names in counts.csv")
    a = ad.AnnData(X=sp.csr_matrix(counts.values.T.astype(np.float32)), obs=meta.copy(),
                   var=pd.DataFrame(index=counts.index.astype(str)))
    a.obs_names = meta.index.astype(str)
    sc.pp.filter_cells(a, min_genes=cfg["filter"]["min_genes"])
    sc.pp.filter_genes(a, min_cells=cfg["filter"]["min_cells"])
    for obs, prefix in cfg["level_prefix"].items():
        a.obs[obs] = pd.Categorical(prefix + a.obs[obs].astype(str))
    a.obs["Batch"] = pd.Categorical(a.obs["Batch"].astype(str))
    a.obs["total_counts"] = np.asarray(a.X.sum(1)).ravel().astype(float)
    a = a[a.obs.sort_values("Batch", kind="stable").index].copy()
    hobs = list(cfg["hierarchy_obs"])
    obs = a.obs[hobs + ["Batch", "total_counts"]].copy()
    obs["Group"] = a.obs["Group"].astype(str).to_numpy()
    out = ad.AnnData(X=a.X.copy(), obs=obs, var=pd.DataFrame(index=a.var_names.astype(str)))
    out.layers["counts"] = a.X.copy()
    out.uns["hierarchy_obs"] = hobs
    return out


def markers_record(markers_csv, a, fine):
    import pandas as pd
    genes = set(a.var_names)
    mk = markers_csv
    markers = {str(g): mk.loc[mk["cluster"].astype(str) == str(g), "gene"].astype(str).tolist()
               for g in pd.unique(mk["cluster"].astype(str))}
    missing = {k: [g for g in v if g not in genes] for k, v in markers.items()}
    missing = {k: v for k, v in missing.items() if v}
    labels = set(a.obs[fine].astype(str))
    return dict(markers=markers, source="2024 Seurat FindAllMarkers on GroupC (simulate.R: only.pos, min.pct 0.25, "
                "logfc 0.25, top 10 by avg_log2FC, p_val_adj < 0.05)", missing_from_genes=missing,
                marker_keys_matching_no_label=sorted(set(markers) - labels),
                types_without_markers=sorted(labels - set(markers)))


# --------------------------------------------------------------------------- scDEF input
def scdef_input(inp, cfg):
    """The AnnData every scDEF fit of a data set uses: the input's cells and genes, dense counts in layers["counts"],
    X log-normalized, and the PCA the hierarchical initialization reads (normalize_total, log1p, scale, PCA arpack;
    no regression, the simulated data have no mitochondrial genes)."""
    import numpy as np
    import pandas as pd

    import anndata as ad
    import scanpy as sc
    import scipy.sparse as sp
    counts = inp.layers["counts"]
    counts = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
    a = ad.AnnData(X=counts.astype(np.float32), obs=inp.obs.copy(), var=inp.var.copy())
    a.layers["counts"] = counts.astype(np.float32)
    a.obs["cell_type"] = a.obs[cfg["hierarchy_obs"][0]].astype(str)
    p = cfg["scdef_pca"]
    x = a.copy()
    sc.pp.normalize_total(x, target_sum=p["target_sum"])
    sc.pp.log1p(x)
    a.X = x.X.copy()
    sc.pp.scale(x, max_value=p["max_value"])
    sc.tl.pca(x, svd_solver=p["svd_solver"])
    a.obsm["X_pca"] = x.obsm["X_pca"]
    return a
