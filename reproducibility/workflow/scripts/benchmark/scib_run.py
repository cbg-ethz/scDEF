"""scIB integration metrics (scib-metrics package defaults) on the saved embeddings of one integration data set
(rule bench_real_scib; env scib). Proportions of the weights of each cell for scDEF, NMF and scHPF; the embedding as saved
for the others; the PCA method's embedding as the pre-integrated reference (PCR comparison). nSBM has no embedding."""
import os
import sys

sm = snakemake  # noqa: F821
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
if len(sm.log):
    sys.stdout = sys.stderr = open(sm.log[0], "w", buffering=1)
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation  # noqa: E402

c = sm.params.scib
label = sm.params.label
inp = ad.read_h5ad(sm.input.h5ad)
a = ad.AnnData(X=np.zeros((inp.n_obs, 1), dtype=np.float32), obs=inp.obs[[label, "Batch"]].copy())
a.obs_names = inp.obs_names
keys = []
for m, path in zip(c["methods"], sm.input.embeddings):
    X = np.load(path).astype(np.float64)
    assert X.shape[0] == inp.n_obs and np.isfinite(X).all(), m
    if m in c["proportions"]:
        assert X.min() >= 0
        X = X / np.maximum(X.sum(1, keepdims=True), 1e-12)
    name = c["names"].get(m, m)
    a.obsm[name] = X
    keys.append(name)
a.obsm["X_pca"] = a.obsm["PCA"]
bm = Benchmarker(a, batch_key="Batch", label_key=label, embedding_obsm_keys=keys,
                 bio_conservation_metrics=BioConservation(nmi_ari_cluster_labels_leiden=False),
                 batch_correction_metrics=BatchCorrection(), pre_integrated_embedding_obsm_key="X_pca",
                 n_jobs=int(c["n_jobs"]))
bm.benchmark()
bm.get_results(min_max_scale=False).to_csv(sm.output.raw)
bm.get_results(min_max_scale=True).to_csv(sm.output.scaled)
print(bm.get_results(min_max_scale=False).T.to_string())
