"""Another method at one level on one program simulation (rule analysis_programmes_method; env bench, f-scLVM on
the GPU): NMF, scHPF, f-scLVM and the sparse NMF runs at 30 factors, PCA + Leiden at resolution 1.0, seed 42. Writes
the latent space and cluster assignments (.npz) and each component's top genes (.json), for the factor models both by
the factor's own gene scores and by the factor's fraction of the total score of each gene, ties broken by the gene score;
the sparse NMF runs also record K and the fractions of zero weights."""
import os
import sys

sm = snakemake  # noqa: F821
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = str(sm.threads)
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
import json  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402

from _benchmark import methods as M, sim_analyses_methods as X  # noqa: E402

method, mcfg, pcfg = sm.wildcards.method, sm.params.methods, sm.params.cfg["other"]
base = "NMF" if method.startswith("NMF_sparse_") else method
a = ad.read_h5ad(sm.input.h5ad)                     # dense float32 counts, as the paper's runs read them
a, how = M.select_genes(a, mcfg["n_top_genes"][base], None)
print(method, how, flush=True)
outs = X.run_programme_method(method, a, mcfg, pcfg, sm.params.extra)
lat = outs["latents"][0]
lat = lat.to_numpy() if hasattr(lat, "to_numpy") else np.asarray(lat)
n = int(pcfg["signature_genes_saved"])
sig = {k: list(map(str, v[:n])) for k, v in outs["signatures"].items()}
np.savez_compressed(sm.output.npz, latent=lat.astype(np.float64), assign=np.asarray(outs["assignments"][0]).astype(str))
rec = dict(genes=sig)
if method not in pcfg["cluster_methods"]:
    H = np.array([np.asarray(v, float) for v in outs["scores"].values()])       # factors x genes, order of a.var_names
    frac = H / np.maximum(H.sum(0, keepdims=True), 1e-12)
    genes = np.asarray(a.var_names).astype(str)
    rec["genes_share"] = {k: list(genes[np.lexsort((H[i], frac[i]))[::-1][:n]]) for i, k in enumerate(outs["scores"])}
if method.startswith("NMF_sparse_"):
    rec.update(W_zero=float((lat == 0).mean()), H_zero=float((H == 0).mean()), K=int(lat.shape[1]))
with open(sm.output.json, "w") as f:
    json.dump(rec, f)
print(sm.wildcards.sim, method, lat.shape, len(sig), flush=True)
