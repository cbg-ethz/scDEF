"""Scoring one method of one data set, and assembling the per-data-set tables from the per-method records.

The record of a method (``scores/<label>.json``) contains everything the tables need: the corrected and verbatim values
of every metric, the protocol, the signature readouts, the runtime rows and, for the simulations, the level metrics,
the batch-specific and shared groups and the layer sizes. The rows and their order are those of the paper's
tables; Snakemake decides what is out of date.
"""
import json

import numpy as np
import pandas as pd

from . import evaluation as E

NO_EMBEDDING = {"nSBM"}   # methods scored by their own levels, with no latent space of their own: no ASW


def _metrics_list(metrics, markers):
    metrics = list(metrics)
    if not markers and "Signature accuracy" in metrics:
        metrics.remove("Signature accuracy")
    return metrics


def _both(scfg):
    return (True, False) if scfg.get("verbatim", True) else (True,)


# --------------------------------------------------------------------------- comparators and Ward baselines
def score_clusters(method, inp, markers, raw, gene_scores, latent, keys, batch_key, protocol_batch, metrics, scfg):
    """The 2024 metrics (corrected and verbatim; batch_key: the 2024 batch column) and the protocol (protocol_batch:
    the batch column of its batch metrics, or None) of one clustering or factor method from its saved outputs.
    Returns (record, the protocol's label-free clustering)."""
    if list(raw["obs_names"]) != list(inp.obs_names):
        raise ValueError("method cells differ from the shared input")
    obs = inp.obs.copy()
    true_h = E.true_hierarchy(obs, keys)
    outs = dict(latents=[latent], signatures=raw["signatures"], assignments=raw["assignments"], scores=gene_scores,
                sizes=raw["sizes"])
    res = {}
    for corrected in _both(scfg):
        v = E.metrics_2024_clusters(obs, raw["var_names"], outs, metrics, keys, true_h, markers, batch_key,
                                    corrected, scfg["top_genes"])
        vals, pt = E.flatten(v)
        res["fixed" if corrected else "verbatim"] = dict(values=vals, per_type=pt)
    pv, clusters, how = E.protocol_values(inp.obs, keys[0], protocol_batch, method, scfg,
                                          **({"levels": raw["assignments"]} if method == "nSBM" else {"latent": latent}))
    res["fixed"]["values"].update(pv)
    if method in NO_EMBEDDING:
        # nSBM has no embedding of its own: the latent space in its outputs is the uncorrected PCA, so its ASW would be
        # PCA's. Left out of the reported values; the verbatim 2024 values keep it.
        for metric in ("Cell Type ASW", "Batch ASW"):
            res["fixed"]["values"].pop(metric, None)
    res["protocol"] = how
    return res, clusters


def factor_markers(inp, raw, latent):
    genes = [str(g) for g in raw["var_names"]]
    sub = inp if list(map(str, inp.var_names)) == genes else inp[:, genes]
    return E.factor_marker_signatures(sub.layers["counts"], genes, latent)


def real_clusters(method, inp, markers, raw, gene_scores, latent, spec, metrics, scfg, common=None):
    keys = list(spec["hierarchy_obs"])
    metrics = _metrics_list(metrics, markers)
    batch_key = "Batch" if spec.get("batch") else "batch"
    res, _ = score_clusters(method, inp, markers, raw, gene_scores, latent, keys, batch_key,
                            "Batch" if spec.get("batch") else None, metrics, scfg)
    factor = method in set(scfg["factor_signature_methods"])
    labels = inp.obs[keys[0]]
    if factor and markers:
        E.apply_signature_readout(res, latent, labels, markers, [raw["signatures"][str(k)] for k in
                                                                 range(latent.shape[1])], scfg["top_genes"])
    if markers:
        if factor:
            picks = {g: str(k) for g, k in E.enriched_factors(latent, labels, list(markers)).items()}
            msig, msc = factor_markers(inp, raw, latent)
            E.add_signature_precision(res, markers, picks, msig, msc, raw["var_names"], scfg["top_genes"], common)
        else:
            picks = E.best_f1_picks(labels, raw["assignments"][0], list(markers))
            E.add_signature_precision(res, markers, picks, raw["signatures"], gene_scores, raw["var_names"],
                                      scfg["top_genes"], common)
    return res


def sim_clusters(method, inp, markers, truth, groups, multi, raw, gene_scores, latent, metrics, scfg, simcfg, mcfg):
    """groups: the generator's shared and batch-specific groups (four batches), or None."""
    keys = list(simcfg["hierarchy_obs"])
    res, clusters = score_clusters(method, inp, markers, raw, gene_scores, latent, keys, "Batch",
                                   "Batch" if multi else None, metrics, scfg)
    factor = method in set(scfg["factor_signature_methods"])
    sig_lm, gsc_lm = dict(raw["signatures"]), dict(gene_scores)
    if factor:
        msig, msc = factor_markers(inp, raw, latent)
        sig_lm.update(msig)
        gsc_lm.update(msc)
    sweeps = {m: mcfg["leiden_sweep"] if s == "leiden" else mcfg["factor_sweep"] for m, s in mcfg["sweep"].items()}
    leiden = {m for m, s in mcfg["sweep"].items() if s == "leiden"}
    levels = E.comparator_levels(method, raw, sweeps, leiden)
    res["levels"] = E.level_metrics(inp.obs, levels, sig_lm, truth, keys, scfg["top_genes"], gene_scores=gsc_lm,
                                    var_names=raw["var_names"])
    if factor:
        K = latent.shape[1]
        E.apply_signature_readout(res, latent, inp.obs[keys[0]], markers,
                                  [raw["signatures"][str(k)] for k in range(K)], scfg["top_genes"])
        E.enriched_level_signatures(res, inp.obs, latent, [msig[str(k)] for k in range(K)], truth, keys[0],
                                    scfg["top_genes"], factor_scores=[msc[str(k)] for k in range(K)],
                                    var_names=raw["var_names"])
    res["layer_sizes"] = E.comparator_sizes(method, raw, set(mcfg["n_top_genes"]), leiden)
    if groups is not None:
        rule = scfg["batch_groups"]
        res["batch_groups"] = E.batch_groups(inp.obs, clusters, groups, rule, keys[0])
        res["batch_groups_2024"] = E.batch_groups(inp.obs, raw["assignments"][0], groups, rule, keys[0])
        res["nesting"] = E.nesting(inp.obs, levels, groups, res["batch_groups"]["specific"], rule["min_f1"], keys[0],
                                   keys[1])
    else:
        res["batch_groups"] = res["batch_groups_2024"] = res["nesting"] = None
    return res


# --------------------------------------------------------------------------- scDEF
def score_scdef_2024(label, m, inp, markers, keys, batch_key, metrics, scfg):
    true_h = E.true_hierarchy(m.adata.obs, keys)
    res = {}
    for corrected in _both(scfg):
        v = E.metrics_2024_scdef(m, metrics, keys, true_h, markers, batch_key, corrected, scfg["top_genes"],
                                 scfg["scdef_max_layers"])
        vals, pt = E.flatten(v)
        res["fixed" if corrected else "verbatim"] = dict(values=vals, per_type=pt)
    return res


def real_scdef(label, m, inp, markers, spec, metrics, scfg, common=None):
    import scdef as scd
    keys = list(spec["hierarchy_obs"])
    metrics = _metrics_list(metrics, markers)
    res = dict(layer_sizes=[len(f) for f in m.factor_names])
    res.update(score_scdef_2024(label, m, inp, markers, keys, "Batch" if spec.get("batch") else "batch", metrics,
                                scfg))
    X0 = m.adata.obsm["X_L0"]
    pv, _, how = E.protocol_values(inp.obs, keys[0], "Batch" if spec.get("batch") else None, label, scfg, latent=X0)
    res["fixed"]["values"].update(pv)
    res["protocol"] = how
    if markers:
        sd = m.get_signatures_dict()
        labels = m.adata.obs[keys[0]]
        E.apply_signature_readout(res, X0, labels, markers, [sd[f] for f in m.factor_names[0]], scfg["top_genes"])
        names0 = list(m.factor_names[0])
        picks = {g: names0[k] for g, k in E.enriched_factors(X0, labels, list(markers)).items()}
        msig, msc = scd.tl.marker_genes(m)
        E.add_signature_precision(res, markers, picks, msig, msc, list(m.adata.var_names), scfg["top_genes"],
                                  common)
    return res


def sim_scdef(label, m, inp, markers, truth, groups, multi, metrics, scfg, simcfg):
    import scdef as scd
    keys = list(simcfg["hierarchy_obs"])
    res = score_scdef_2024(label, m, inp, markers, keys, "Batch", metrics, scfg)
    levels = [(ln, m.adata.obs[ln].astype(str).to_numpy()) for ln in m.layer_names]
    sigs = m.get_signatures_dict()
    msig, msc = scd.tl.marker_genes(m)
    res.update(levels=E.level_metrics(inp.obs, levels, msig, truth, keys, scfg["top_genes"], gene_scores=msc,
                                      var_names=list(m.adata.var_names)), layer_sizes=E.scdef_sizes(m))
    X0 = m.adata.obsm["X_L0"]
    f0 = list(m.factor_names[0])
    E.apply_signature_readout(res, X0, m.adata.obs[keys[0]], markers, [sigs[f] for f in f0], scfg["top_genes"])
    E.enriched_level_signatures(res, inp.obs, X0, [msig.get(f) for f in f0], truth, keys[0], scfg["top_genes"],
                                factor_scores=[msc.get(f) for f in f0], var_names=list(m.adata.var_names))
    pv, clusters, how = E.protocol_values(inp.obs, keys[0], "Batch" if multi else None, label, scfg, latent=X0)
    res["fixed"]["values"].update(pv)
    res["protocol"] = how
    if groups is not None:
        rule = scfg["batch_groups"]
        res["batch_groups"] = E.batch_groups(inp.obs, clusters, groups, rule, keys[0])
        res["batch_groups_2024"] = E.batch_groups(inp.obs, m.adata.obs["L0"].astype(str).to_numpy(), groups, rule,
                                                  keys[0])
        res["nesting"] = E.nesting(inp.obs, levels, groups, res["batch_groups"]["specific"], rule["min_f1"], keys[0],
                                   keys[1])
    else:
        res["batch_groups"] = res["batch_groups_2024"] = None
    return res


# --------------------------------------------------------------------------- runtimes
def real_scdef_runtime(fit, decomposed=None):
    """The kept seed's minutes and the five-seed total (plus the decomposition's minutes for the decomposition)."""
    seeds, chosen = fit["seeds"], fit["chosen_seed"]
    kept = [r["minutes"] for r in seeds if r["seed"] == chosen][0]
    total = sum(r["minutes"] for r in seeds)
    extra = decomposed["decomposed"]["minutes"] if decomposed is not None else 0.0
    return dict(runtime_s=60 * (kept + extra), five_seed_total_s=60 * (total + extra), chosen_seed=chosen,
                kept_seed_minutes=kept, five_seed_minutes=[r["minutes"] for r in seeds],
                decomposition_minutes=extra or None)


def method_runtime_record(method, run):
    if run.get("status") != "ok":
        return dict(method=method, status=run.get("status", "not run"), error=run.get("error"),
                    budget_hours=run.get("budget_hours"))
    return dict(method=method, status="ok", runtime_s=run["runtime_s"],
                device="gpu" if run.get("cuda_visible_devices") not in (None, "") else "cpu",
                torch_device=run.get("torch_device"), genes=run.get("genes"), n_genes=run.get("n_genes"),
                levels=run.get("levels"))


# --------------------------------------------------------------------------- the per-method record -> rows
def real_rows(label, rec, kind):
    """(rows of scores.csv, rows of scores_2024_verbatim.csv) of one method, in the paper's order."""
    res = rec["result"]
    rows, verb = [], []
    for k, sink in (("fixed", rows), ("verbatim", verb)):
        if k in res:
            sink += [dict(method=label, metric=m, value=v) for m, v in res[k]["values"].items()]
    if kind == "scdef":
        for sink in (rows, verb):
            sink.append(dict(method=label, metric="Runtime", value=rec["runtime"]["runtime_s"]))
            sink.append(dict(method=label, metric="Runtime (five seeds)", value=rec["runtime"]["five_seed_total_s"]))
        rows.append(dict(method=label, metric="Clustering: batch-metric clusters",
                         value=res["protocol"]["batch_clusters"]))
    else:
        rows.append(dict(method=label, metric="Clustering: batch-metric clusters",
                         value=res["protocol"]["batch_clusters"]))
        rows.append(dict(method=label, metric="Runtime", value=rec["runtime"]["runtime_s"]))
        verb.append(dict(method=label, metric="Runtime", value=rec["runtime"]["runtime_s"]))
    return rows, verb


def sim_tables(label, rec, base):
    """The rows of one method of one simulated data set: scores, verbatim scores, level scores, layer sizes, batch
    groups."""
    res = rec["result"]
    rows, verb, lrows, srows, brows = [], [], [], [], []
    for k, sink in (("fixed", rows), ("verbatim", verb)):
        if k in res:
            for metric, v in res[k]["values"].items():
                sink.append(dict(base, method=label, metric=metric, value=v))
        for metric, v in rec["runtime_rows"]:
            sink.append(dict(base, method=label, metric=metric, value=v))
    for tl, r in res["levels"].items():
        for metric, v in (("Level recovery", r["recovery"]), ("Level signatures", r["signatures"]),
                          ("Level signatures AUPRC", r.get("signatures_auprc", np.nan))):
            lrows.append(dict(base, method=label, true_level=tl, n_groups=r["n_groups"], metric=metric, value=v,
                              method_level=r["method_level"], method_level_clusters=r["method_level_clusters"]))
    if res.get("batch_groups") is not None:
        bg = res["batch_groups"]
        brows.append(dict(base, method=label, n_specific_true=bg["n_specific_true"], specific_kept=bg["specific_kept"],
                          n_shared_true=bg["n_shared_true"], shared_split=bg["shared_split"],
                          shared_kept=bg.get("shared_kept"), clusters=bg["clusters"],
                          clusters_called_specific=bg["clusters_called_specific"],
                          specific=json.dumps(bg["specific"])))
        for k, sink in (("batch_groups", rows), ("batch_groups_2024", verb)):
            b = res.get(k) or bg
            sink.append(dict(base, method=label, metric="Specific groups kept", value=b["specific_kept"]))
            sink.append(dict(base, method=label, metric="Shared groups split by batch", value=b["shared_split"]))
            sink.append(dict(base, method=label, metric="Shared groups kept", value=b.get("shared_kept")))
        if res.get("nesting"):
            rows.append(dict(base, method=label, metric="Specific groups nested", value=res["nesting"]["nested"]))
    if res.get("protocol"):
        rows.append(dict(base, method=label, metric="Clustering: batch-metric clusters",
                         value=res["protocol"]["batch_clusters"]))
    ls = res["layer_sizes"]
    srows.append(dict(base, method=label, what=ls["what"], sizes=json.dumps(ls["sizes"]),
                      nonempty_clusters=json.dumps(ls.get("nonempty_clusters")),
                      all_levels=json.dumps(ls.get("all_levels")), true_levels_matched=ls.get("true_levels_matched"),
                      l0_minus_8=ls.get("l0_minus_8"), default_minus_8=ls.get("default_minus_8")))
    return rows, verb, lrows, srows, brows


def frame(rows):
    return pd.DataFrame(rows)
