"""Programs of scDEF and of the other methods, read as ranked genes and cell scores, and their evaluations: the
perturbation and replication readouts (Spectra-style).

scDEF's programs are read by the `share` readout (each factor's fraction of the weight Psi of a gene within its layer) unless
another readout is named: "confidence" (get_rankings with top_genes, confidence and mean combined), "weights"
(posterior mean weights), "share", "weightshare" (Psi times that fraction).
"""
import json
import os

import numpy as np
import pandas as pd

SUFFIX = {"confidence": "", "weights": "_weights", "share": "_share", "weightshare": "_weightshare"}
FACTOR_METHODS = ["NMF", "scHPF", "fscLVM"]
CLUSTER_METHODS = {"PCA": "Leiden on PCA", "Harmony": "Leiden on Harmony"}


def kept_layer_w(m, i):
    """Posterior mean weights from the kept factors of layer i to the kept factors of layer i - 1.

    Private package API (scdef.tools.factor._kept_layer_w); see the report of the workflow."""
    from scdef.tools.factor import _kept_layer_w
    return _kept_layer_w(m, i)


def psi(m, i):
    """Gene scores Psi of the kept factors of layer i: posterior mean W0, multiplied through the layers above."""
    W0 = np.asarray(m.pmeans["L0W"], dtype=float)
    keep0 = np.asarray(m.factor_lists[0])
    P = W0[keep0] if W0.shape[0] != len(keep0) else W0
    for l in range(1, i + 1):
        P = kept_layer_w(m, l) @ P
    return P


def scdef_components(m, readout="share", n_rank=200):
    """{layer: [(label, genes ranked, cell scores)]}, and the tree parent of each factor (label -> label)."""
    out, parent = {}, {}
    for i, ln in enumerate(m.layer_names):
        keep = np.asarray(m.factor_lists[i], dtype=int)
        if len(keep) < 2:
            continue
        z = np.asarray(m.pmeans[f"{ln}z"])[:, keep]
        if readout == "confidence":
            ranks = m.get_rankings(layer_idx=i, top_genes=n_rank)
        elif readout == "weights":
            ranks = [r[:n_rank] for r in m.get_rankings(layer_idx=i)]
        else:
            P = psi(m, i)
            sh = P / np.maximum(P.sum(0, keepdims=True), 1e-12)
            sc = sh if readout == "share" else P * sh
            var = np.asarray(m.adata.var_names).astype(str)
            ranks = [list(var[np.argsort(sc[j])[::-1][:n_rank]]) for j in range(sc.shape[0])]
        names = list(m.factor_names[i])
        out[ln] = [(f"scDEF {names[j]}", list(ranks[j]), z[:, j]) for j in range(len(keep))]
        if i > 0:
            w = kept_layer_w(m, i)
            child_names = list(m.factor_names[i - 1])
            for c in range(w.shape[1]):
                parent[f"scDEF {child_names[c]}"] = f"scDEF {names[int(np.argmax(w[:, c]))]}"
    return out, parent


def method_components(method_dir, method, obs):
    """[(label, genes ranked, cell scores)] of another method at the benchmark's finest level, from its outputs
    (outputs.json, scores.npz, latent0.npy); cells reordered to ``obs``."""
    if not os.path.exists(os.path.join(method_dir, "outputs.json")):
        return []
    o = json.load(open(os.path.join(method_dir, "outputs.json")))
    npz = np.load(os.path.join(method_dir, "scores.npz"))
    var = np.asarray(o["var_names"])
    order = pd.Index(o["obs_names"]).get_indexer(obs)
    lvl0 = [i for i, n in enumerate(o["score_names"]) if not n.startswith("h")]
    comps = []
    if method in FACTOR_METHODS:
        lat = np.load(os.path.join(method_dir, "latent0.npy"))[order]
        for i in lvl0:
            k = int(o["score_names"][i])
            if k < lat.shape[1]:
                comps.append((f"{method} {k}", list(var[np.argsort(npz[f's{i}'])[::-1]]), lat[:, k]))
    else:
        lab = np.asarray(o["assignments"][0])[order]
        for i in lvl0:
            name = o["score_names"][i]
            comps.append((f"{CLUSTER_METHODS.get(method, method)} {name}", list(var[np.argsort(npz[f's{i}'])[::-1]]),
                          (lab == name).astype(float)))
    return comps
