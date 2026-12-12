"""Preparation of each real data set, from its raw files to the AnnData that scDEF and the other methods read.

Each function returns an AnnData with raw counts in ``layers["counts"]``, the log-normalised (or, for the 3k PBMCs,
regressed and scaled) expression in ``X`` and the PCA that the hierarchical initialisation of scDEF reads in
``obsm["X_pca"]``. The steps, their order and their settings are those of the analyses in the paper.
"""
import os

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import anndata as ad


def _markers_genes(markers):
    return {g for genes in markers.values() for g in genes}


def _keep_markers(a, markers):
    """Add the marker genes present in the data to the selected genes."""
    for g in _markers_genes(markers or {}):
        if g in a.var_names:
            a.var.loc[g, "highly_variable"] = True


BATCH_COLORS = ["#3b6fb6", "#e08a2c"]


def _categorical(a, cols):
    """Categorical cell type and batch columns (the hierarchy drawings split nodes by them), with the batch colours
    of the figures."""
    for k in cols:
        a.obs[k] = pd.Categorical(a.obs[k], categories=sorted(a.obs[k].unique()))
    if "batch" in cols:
        a.uns["batch_colors"] = BATCH_COLORS[: len(a.obs["batch"].cat.categories)]


def _pca_regressed(a, covariates, svd_solver="arpack"):
    """The PCA that the hierarchical initialisation reads: log-normalised counts with the covariates regressed out,
    scaled to at most 10."""
    x = a.copy()
    x.X = x.layers["counts"].copy()
    x.uns.pop("log1p", None)
    sc.pp.normalize_total(x, target_sum=1e4)
    sc.pp.log1p(x)
    sc.pp.regress_out(x, covariates)
    sc.pp.scale(x, max_value=10)
    sc.tl.pca(x, svd_solver=svd_solver)
    return x.obsm["X_pca"]


def pbmcs3k(raw, cfg, markers):
    """3k PBMCs: the steps of the 3k tutorial (its cells 5-8)."""
    a = sc.read_10x_mtx(raw["pbmcs3k_matrix"], var_names="gene_symbols")
    a.obs.index = a.obs.index.str.replace("-1", "")
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_genes(a, min_cells=3)
    a.var["mt"] = a.var_names.str.startswith("MT-")
    a.var["rb"] = a.var_names.str.startswith("RPS") | a.var_names.str.startswith("RPL")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt", "rb"], percent_top=None, log1p=False, inplace=True)
    a = a[a.obs.n_genes_by_counts < 2500, :]
    a = a[a.obs.pct_counts_mt < 5, :]
    a.layers["counts"] = a.X.toarray()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", layer="counts", n_top_genes=cfg["n_top_genes"])
    _keep_markers(a, markers)
    a = a[:, a.var.highly_variable].copy()
    sc.pp.regress_out(a, ["total_counts", "pct_counts_mt"])
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, svd_solver="arpack")
    sc.pp.neighbors(a, n_neighbors=10, n_pcs=40)
    sc.tl.umap(a)
    ann = pd.read_csv(raw["pbmcs3k_annotations"], index_col=0)
    a.obs["Cell types"] = ann["seurat_annotations"]
    a.obs["Coarse"] = a.obs["Cell types"].map(
        {c: ("T" if c.endswith(" T") else "Mono" if (c.endswith("Mono") or c == "DC") else c)
         for c in ann["seurat_annotations"].astype("category").cat.categories}).astype("category")
    a.obs["cell_type"] = a.obs["Cell types"].astype(str)
    return a


def pbmcs2b(raw, cfg, markers):
    """Two-donor PBMCs: the Drop-seq cells of pbmcsca, as the two-batch tutorial."""
    a = sc.read_h5ad(raw["pbmcsca"])
    a = a[a.obs["Method"] == "Drop-seq"].copy()
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_genes(a, min_cells=10)
    a.var["mt"] = a.var_names.str.startswith("MT-")
    a.var["rb"] = a.var_names.str.startswith("RPS") | a.var_names.str.startswith("RPL")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt", "rb"], percent_top=None, log1p=False, inplace=True)
    a = a[a.obs.n_genes_by_counts < 2000, :]
    a = a[a.obs.pct_counts_mt < 8, :]
    a.layers["counts"] = a.X.toarray()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=cfg["n_top_genes"], layer="counts",
                                batch_key="Experiment")
    _keep_markers(a, markers)
    a = a[:, a.var.highly_variable].copy()
    a.obs["cell_type"] = a.obs["CellType"].astype(str)
    a.obs["batch"] = a.obs["Experiment"].map({"pbmc1": "donor 1", "pbmc2": "donor 2"}).astype(str)
    _categorical(a, ["cell_type", "batch"])
    a.obsm["X_pca"] = _pca_regressed(a, ["total_counts", "pct_counts_mt"])
    return a


def pbmcsifn(raw, cfg, markers=None):
    """Interferon-stimulated PBMCs (ifnb), as the interferon tutorial."""
    a = sc.read_h5ad(raw["ifnb"])
    a.obs = pd.read_csv(raw["ifnb_metadata"], index_col=0)
    a.raw = None
    a.layers["counts"] = a.X.copy()
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_genes(a, min_cells=10)
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    a = a[a.obs.n_genes_by_counts < 5000, :]
    a = a[a.obs.pct_counts_mt < 5, :]
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=cfg["n_top_genes"], layer="counts",
                                batch_key="stim")
    a = a[:, a.var.highly_variable].copy()
    a.obs["cell_type"] = a.obs["seurat_annotations"].astype(str)
    a.obs["batch"] = a.obs["stim"].map({"CTRL": "control", "STIM": "IFN-β"}).astype(str)
    _categorical(a, ["cell_type", "batch"])
    a.obsm["X_pca"] = _pca_regressed(a, ["total_counts", "pct_counts_mt"])
    return a


def planaria(raw, cfg, markers=None):
    """Whole adult planarian, as the planaria tutorial reads it; transcript ids renamed to gene symbols."""
    a = sc.read_h5ad(raw["planaria"])
    a.var["transcript_id"] = a.var_names.astype(str)
    names = cfg["planaria_gene_names"]
    a.var_names = [names.get(g, g) for g in a.var_names]
    a.var_names_make_unique()
    a.obs["cell_type"] = a.obs["clusters"].astype(str)
    return a


def hgsoc(raw, cfg, markers=None):
    """Cancer cells of the HGSOC cohort, prepared from GSE165897."""
    a = sc.read_h5ad(raw["hgsoc"])
    a.obs["cell_type"] = a.obs["cell_subtype"].astype(str)
    return a


def visium(raw, cfg, markers=None):
    """The Visium breast cancer section, as the spatial notebook (its cells 24-28)."""
    a = sc.read_visium(raw["visium"], count_file=cfg["visium_count_file"])
    a.var_names_make_unique()
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True)
    a = a[a.obs["pct_counts_mt"] < 20].copy()
    sc.pp.filter_genes(a, min_cells=10)
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=cfg["n_top_genes"])
    a = a[:, a.var["highly_variable"]].copy()
    sc.pp.pca(a)
    a.obs["cell_type"] = "spot"
    return a


COARSE_PANCREAS = {"alpha": "endocrine", "beta": "endocrine", "delta": "endocrine", "gamma": "endocrine",
                   "epsilon": "endocrine", "acinar": "exocrine", "ductal": "exocrine",
                   "activated_stellate": "stellate", "quiescent_stellate": "stellate",
                   "macrophage": "immune", "mast": "immune", "t_cell": "immune",
                   "endothelial": "endothelial", "schwann": "schwann"}


def _load_pancreas(raw, cfg, log):
    a = ad.read_h5ad(raw["pancreas"])
    x = np.asarray(a.layers["counts"])
    # the counts layer has fractional entries for several technologies; Poisson needs integers
    x = np.rint(x)
    tot = x.sum(1)
    scale = np.minimum(1.0, cfg["pancreas"]["count_cap"] / tot)
    log["cells_scaled_down"] = int((scale < 1).sum())
    x = sp.csr_matrix(np.rint(x * scale[:, None]).astype(np.float32))
    obs = pd.DataFrame(index=a.obs_names.astype(str))
    fine = a.obs["celltype"].astype(str)
    assert not set(fine) - set(COARSE_PANCREAS)
    obs["Cell types"] = fine.to_numpy()
    obs["Coarse cell types"] = ("h" + fine.map(COARSE_PANCREAS)).to_numpy()
    obs["Batch"] = a.obs["tech"].astype(str).to_numpy()
    return ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=a.var_names.astype(str)))


def _read_crc_counts(path, cells):
    chunks, genes, cols = [], [], None
    rd = pd.read_csv(path, sep="\t", index_col=0, usecols=lambda c: c == "Index" or c in cells, chunksize=2000)
    for ch in rd:
        genes += list(ch.index)
        chunks.append(sp.csr_matrix(ch.to_numpy(dtype=np.float32)))
        cols = list(ch.columns)
    return sp.vstack(chunks).T.tocsr(), genes, cols


def _load_crc(raw, cfg, log):
    c = cfg["crc"]
    ann = pd.read_csv(raw["crc_annotation"], sep="\t", index_col=0)
    if len(ann) > c["max_total"]:
        rng = np.random.default_rng(0)
        keep = []
        for _, idx in ann.groupby("Patient").indices.items():
            keep += list(rng.choice(idx, min(c["per_patient"], len(idx)), replace=False))
        ann = ann.iloc[np.sort(keep)]
    x, genes, cols = _read_crc_counts(raw["crc_counts"], set(ann.index))
    ann = ann.loc[cols]
    sub = ann["Cell_subtype"].astype(str)
    shared = [s for s, n in ann.groupby("Cell_subtype")["Cell_type"].nunique().items() if n > 1]
    fine = [f"{s} ({t})" if s in shared else s for s, t in zip(sub, ann["Cell_type"].astype(str))]
    obs = pd.DataFrame(index=pd.Index(cols).astype(str))
    obs["Cell types"] = fine
    obs["Coarse cell types"] = ("h" + ann["Cell_type"].astype(str)).to_numpy()
    obs["Batch"] = ann["Patient"].astype(str).to_numpy()
    obs["Class"] = ann["Class"].astype(str).to_numpy()
    out = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=pd.Index(genes).astype(str)))
    out.var_names_make_unique()
    return out


def _integration_input(a, cfg):
    """Shared steps of the two data sets added to the integration benchmark."""
    sc.pp.filter_genes(a, min_cells=10)
    sc.pp.filter_cells(a, min_genes=1)
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=cfg["n_top_genes"], layer="counts",
                                batch_key="Batch")
    a = a[:, a.var.highly_variable].copy()
    a.var = a.var[[]]
    a.obs["total_counts"] = np.asarray(a.layers["counts"].sum(1)).ravel()
    x = a.copy()
    x.X = x.X.toarray() if sp.issparse(x.X) else x.X
    sc.pp.regress_out(x, ["total_counts"])
    sc.pp.scale(x, max_value=10)
    sc.tl.pca(x, svd_solver="arpack")
    a.obsm["X_pca"] = x.obsm["X_pca"]
    nest = a.obs.groupby("Cell types")["Coarse cell types"].nunique()
    assert (nest == 1).all(), nest[nest > 1]
    for k in ("Cell types", "Coarse cell types", "Batch"):
        a.obs[k] = pd.Categorical(a.obs[k].astype(str))
    a.layers["counts"] = sp.csr_matrix(a.layers["counts"])
    return a


def pancreas(raw, cfg, markers=None, log=None):
    return _integration_input(_load_pancreas(raw, cfg, log if log is not None else {}), cfg)


def crc(raw, cfg, markers=None, log=None):
    return _integration_input(_load_crc(raw, cfg, log if log is not None else {}), cfg)


def crc_epithelium(raw, cfg, markers=None, log=None):
    """Epithelial cells of the patients with enough tumour and normal epithelium (Supplementary Figure
    healthy_tumour)."""
    c = cfg["crc_epithelium"]
    a = pd.read_csv(raw["crc_annotation"], sep="\t", index_col=0)
    e = a[a.Cell_type == "Epithelial cells"]
    ct = pd.crosstab(e.Patient, e.Class)
    keep = ct.index[(ct.get("Tumor", 0) >= c["min_cells"]) & (ct.get("Normal", 0) >= c["min_cells"])]
    e = e[e.Patient.isin(keep)]
    x, genes, cols = _read_crc_counts(raw["crc_counts"], set(e.index))
    adata = ad.AnnData(x, obs=e.loc[cols, ["Patient", "Class", "Cell_type", "Cell_subtype"]].copy())
    adata.var_names = genes
    adata.var_names_make_unique()
    adata.obs = adata.obs.rename(columns={"Patient": "patient", "Class": "class", "Cell_type": "cell_type"})
    adata.obs["class"] = adata.obs["class"].astype(str).str.lower().replace({"tumor": "tumour"})
    adata.obs["patient"] = adata.obs["patient"].astype(str)
    sc.pp.highly_variable_genes(adata, n_top_genes=cfg["n_top_genes"], subset=True, flavor="seurat_v3",
                                batch_key="patient")
    if adata.n_obs > c["max_total"]:
        rng = np.random.default_rng(0)
        idx = []
        for _, g in adata.obs.groupby(["patient", "class"]).indices.items():
            idx += list(rng.choice(g, min(c["per_group"], len(g)), replace=False))
        adata = adata[np.sort(idx)].copy()
    adata.layers["counts"] = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    x = adata.copy()
    x.obs["total_counts"] = adata.layers["counts"].sum(1)
    sc.pp.regress_out(x, ["total_counts"])
    sc.pp.scale(x, max_value=10)
    sc.tl.pca(x, svd_solver="arpack")
    adata.obsm["X_pca"] = x.obsm["X_pca"]
    if log is not None:
        log["patients"] = list(map(str, keep))
    return adata


def crc_epithelium_pair(raw, cfg, markers=None, log=None):
    """Tumour epithelium of one patient and normal epithelium of another, as two batches that coincide with the
    tissue: a dense biological difference confounded with the batch (prepared as crc_epithelium, with the
    tissue as the batch of the gene selection)."""
    c = cfg["crc_epithelium_pair"]
    a = pd.read_csv(raw["crc_annotation"], sep="\t", index_col=0)
    e = a[a.Cell_type == "Epithelial cells"]
    e = e[((e.Patient == c["tumour_patient"]) & (e.Class == "Tumor"))
          | ((e.Patient == c["normal_patient"]) & (e.Class == "Normal"))]
    x, genes, cols = _read_crc_counts(raw["crc_counts"], set(e.index))
    adata = ad.AnnData(x, obs=e.loc[cols, ["Patient", "Class", "Cell_type", "Cell_subtype"]].copy())
    adata.var_names = genes
    adata.var_names_make_unique()
    adata.obs = adata.obs.rename(columns={"Patient": "patient", "Class": "class", "Cell_type": "cell_type"})
    adata.obs["class"] = adata.obs["class"].astype(str).str.lower().replace({"tumor": "tumour"})
    adata.obs["patient"] = adata.obs["patient"].astype(str)
    # with 189 normal cells, the per-batch fit of seurat_v3 is ill-conditioned unless rarely detected genes are removed
    sc.pp.filter_genes(adata, min_cells=c["min_cells_per_gene"])
    sc.pp.highly_variable_genes(adata, n_top_genes=cfg["n_top_genes"], subset=True, flavor="seurat_v3",
                                batch_key="class")
    adata.layers["counts"] = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    x = adata.copy()
    x.obs["total_counts"] = adata.layers["counts"].sum(1)
    sc.pp.regress_out(x, ["total_counts"])
    sc.pp.scale(x, max_value=10)
    sc.tl.pca(x, svd_solver="arpack")
    adata.obsm["X_pca"] = x.obsm["X_pca"]
    if log is not None:
        log["tumour_patient"], log["normal_patient"] = str(c["tumour_patient"]), str(c["normal_patient"])
        log["cells_per_class"] = {k: int(v) for k, v in adata.obs["class"].value_counts().items()}
    return adata


PREPARE = dict(pbmcs3k=pbmcs3k, pbmcs2b=pbmcs2b, pbmcsifn=pbmcsifn, planaria=planaria, hgsoc=hgsoc, visium=visium,
               pancreas=pancreas, crc=crc, crc_epithelium=crc_epithelium,
               crc_epithelium_pair=crc_epithelium_pair)


def prepare(kind, raw, cfg, markers=None, log=None):
    fn = PREPARE[kind]
    if kind in ("pancreas", "crc", "crc_epithelium", "crc_epithelium_pair"):
        return fn(raw, cfg, markers, log=log)
    return fn(raw, cfg, markers)


def dense_counts(a):
    """scDEF reads the counts layer densely."""
    if sp.issparse(a.layers["counts"]):
        a.layers["counts"] = a.layers["counts"].toarray()
    return a
