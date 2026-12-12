"""Distribution of the factor weights of each cell over the 30 simulated data sets (rule bench_sim_cell_weights;
Supplementary Figure cell_weights): for the kept scDEF model with batch annotations (layers 0 and 1), NMF and scHPF
(finest level), the fraction of the top factor, of the second, and the effective number of factors in the weights of
each cell; also on the fraction of the expected counts of the cell that each factor explains (scDEF, NMF)."""
import os
import sys

sm = snakemake  # noqa: F821
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, models  # noqa: E402

io.to_log(sm)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def per_cell(w):
    w = np.clip(np.asarray(w, dtype=np.float64), 0, None)
    tot = w.sum(axis=1, keepdims=True)
    p = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)
    s = -np.sort(-p, axis=1)
    second = s[:, 1] if s.shape[1] > 1 else np.zeros(len(s))
    return dict(top=s[:, 0], second=second, eff=1.0 / np.maximum((p ** 2).sum(axis=1), 1e-12), k=w.shape[1])


rows = []
for ds, base, fit, inp, nmf_lat, nmf_sc, schpf_lat in zip(sm.params.ids, sm.params.bases, sm.input.fits,
                                                          sm.input.scdef_inputs, sm.input.nmf_latent,
                                                          sm.input.nmf_scores, sm.input.schpf_latent):
    m = models.load(os.path.join(os.path.dirname(fit), "model"), models.read_prepared(inp))
    for method, layer in sm.params.series:
        contrib = None
        if method == "scDEF":
            ln = m.layer_names[layer]
            w = np.asarray(m.pmeans[f"{ln}z"])[:, m.factor_lists[layer]]
            if layer == 0:
                W = np.asarray(m.pmeans[f"{ln}W"])[m.factor_lists[0]]
                gs = np.asarray(m.pmeans["gene_scale"])
                b = (m.adata.obs[m.batch_key].astype("category").cat.codes.to_numpy()
                     if m.batch_key and gs.shape[0] > 1 else np.zeros(len(w), int))
                contrib = w * np.einsum("kg,bg->bk", W, gs)[b]
        else:
            w = np.load(nmf_lat if method == "NMF" else schpf_lat)
            if method == "NMF":
                z = np.load(nmf_sc)
                H = np.stack([z[f"s{k}"] for k in range(w.shape[1])])
                contrib = w * H.sum(axis=1)[None]
        r = per_cell(w)
        cols = dict(base, method=method, layer=layer, n_factors=r["k"], cell=np.arange(len(w)), top=r["top"],
                    second=r["second"], eff=r["eff"])
        if contrib is not None:
            rc = per_cell(contrib)
            cols.update(top_counts=rc["top"], second_counts=rc["second"], eff_counts=rc["eff"])
        rows.append(pd.DataFrame(cols))
    print("done", ds, flush=True)
df = pd.concat(rows, ignore_index=True)
df.to_csv(sm.output.csv, index=False)
out = []
for by in (["similarity"], ["similarity", "scenario"]):
    for suffix in ("", "_counts"):
        sub = df.dropna(subset=[f"top{suffix}"])
        g = sub.groupby(["method", "layer"] + by)
        s = pd.DataFrame({
            "factors (median per data set)": g["n_factors"].median(),
            "top share, median": g[f"top{suffix}"].median(),
            "top share > 0.5": g[f"top{suffix}"].apply(lambda x: (x > 0.5).mean()),
            "top two > 0.8": (sub[f"top{suffix}"] + sub[f"second{suffix}"] > 0.8).groupby(
                [sub[c] for c in ["method", "layer"] + by]).mean(),
            "second share, median": g[f"second{suffix}"].median(),
            "effective factors, median": g[f"eff{suffix}"].median(),
        }).round(3)
        s.insert(0, "measure", "weights" if suffix == "" else "expected counts")
        out.append(s.reset_index())
pd.concat(out, ignore_index=True).to_csv(sm.output.summary, index=False)
