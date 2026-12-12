"""The simulation-side analyses of scDEF: the simulated programmes, the ablation of scDEF's parts, and the
hierarchy-strength (kappa) and hyperparameter grids (rules/analyses_sim.smk).

Settings come from config ``analyses_sim``;
nothing is hard-coded here. Every scDEF fit uses the recommended workflow, ``scDEF.learn()``, which runs
fit, filter, fit, filter.

Package internals used: ``scdef.tools.factor._kept_layer_w`` (through ``_benchmark.analyses_factors``).
"""
import json

import numpy as np
import pandas as pd


from .sim_analyses_ids import (hyper_jobs, hyper_setting, hyper_settings, parse_grid_id,  # noqa: F401
                               similarity)


# =========================================================================== programmes: data
def make_programmes(a, meta, rep, cfg):
    """The benchmark input ``a`` with the new genes of the simulated programmes.

    Returns (AnnData with X = layers["counts"] = dense float32 counts, the activity matrix cells x programmes, the
    truth record)."""
    import anndata as ad
    counts = a.layers["counts"]
    counts = counts.toarray() if hasattr(counts, "toarray") else np.asarray(counts)
    meta = meta.copy()
    meta.index = meta["Cell"].astype(str)
    meta = meta.loc[list(a.obs_names)]
    programs = cfg["programs"]
    ng, n_new = int(cfg["genes_per_programme"]), int(cfg["new_genes"])
    rng = np.random.default_rng(int(cfg["rng_offset"]) + int(rep))
    lib = counts.sum(1) / counts.sum(1).mean()
    gm = (counts / lib[:, None]).mean(0)
    lo, hi = np.quantile(gm, list(cfg["base_quantiles"]))
    pool = gm[(gm >= lo) & (gm <= hi)]
    base = rng.choice(pool, n_new, replace=True)
    act = np.zeros((a.n_obs, len(programs)))
    gene_prog = np.array(["none"] * n_new, dtype=object)
    fold = np.ones(n_new)
    mult = np.ones((a.n_obs, n_new))
    a_lo, a_hi = cfg["activity"]
    for p, (name, (lvl, grp, frac)) in enumerate(programs.items()):
        scope = np.ones(a.n_obs, bool) if lvl is None else (meta[lvl].astype(str).to_numpy() == grp)
        on = scope & (rng.random(a.n_obs) < frac)
        act[on, p] = rng.uniform(a_lo, a_hi, on.sum())
        genes = np.arange(p * ng, (p + 1) * ng)
        gene_prog[genes] = name
        fold[genes] = np.exp(rng.normal(np.log(cfg["fold_median"]), cfg["fold_sdlog"], ng))
        mult[:, genes] = 1 + (fold[genes][None, :] - 1) * act[:, [p]]
    mu = lib[:, None] * base[None, :] * mult
    cv = cfg["gamma_cv"]
    lam = rng.gamma(1 / cv ** 2, cv ** 2 * mu)
    new = rng.poisson(lam).astype(np.float32)
    names = [f"{cfg['new_gene_prefix']}{i + 1}" for i in range(n_new)]
    X = np.hstack([counts.astype(np.float32), new])
    var = pd.DataFrame(index=list(map(str, a.var_names)) + names)
    out = ad.AnnData(X=X, obs=a.obs.copy(), var=var)
    out.layers["counts"] = X.copy()
    for c in cfg["obs_columns"]:
        out.obs[c] = meta[c].astype(str).to_numpy()
    out.obs["total_counts"] = X.sum(1)
    truth = dict(programs=list(programs), gene_program=dict(zip(names, gene_prog.tolist())),
                 fold=dict(zip(names, fold.tolist())),
                 n_active={k: int((act[:, i] > 0).sum()) for i, k in enumerate(programs)})
    return out, act, truth


# =========================================================================== scDEF fits
def fit_scdef(a, seed, model_kwargs=None, filter_overrides=None, batch_key=None):
    """scDEF.learn() from one seed, with extra model arguments and overrides of both filters' arguments."""
    import scdef as scd
    m = scd.scDEF(a.copy(), counts_layer="counts", batch_key=batch_key, seed=int(seed), **(model_kwargs or {}))
    f = dict(filter_overrides or {})
    m.learn(first_filter=f or None, second_filter=f or None)
    return m


def save_fit(m, npz_path, json_path, n_rank, extra=None):
    """A filtered scDEF fit as the paper's programme files: the .npz holds each layer's cell
    weights (z_<layer>) and assignments (assign_<layer>) for the layers with at least two kept factors; the .json the
    factors of each layer, the gene rankings of every readout (genes: get_rankings with top_genes; genes_w: posterior
    mean weights; genes_share: each factor's share of the gene scores Psi; genes_ws: Psi times share) and each
    factor's tree parent."""
    from . import analyses_factors as af
    m.annotate_adata()
    arrays, meta = {}, dict(layers=[], genes={}, parents={})
    var = np.asarray(m.adata.var_names).astype(str)
    for i, ln in enumerate(m.layer_names):
        keep = np.asarray(m.factor_lists[i], dtype=int)
        if len(keep) < 2:
            continue
        names = list(m.factor_names[i])
        arrays[f"z_{ln}"] = np.asarray(m.pmeans[f"{ln}z"])[:, keep]
        arrays[f"assign_{ln}"] = m.adata.obs[ln].astype(str).to_numpy()
        meta["layers"].append(dict(layer=ln, factors=names))
        for name, r in zip(names, m.get_rankings(layer_idx=i, top_genes=n_rank)):
            meta["genes"][name] = list(map(str, r))
        for name, r in zip(names, m.get_rankings(layer_idx=i)):
            meta.setdefault("genes_w", {})[name] = list(map(str, r[:n_rank]))
        P = af.psi(m, i)
        sh = P / np.maximum(P.sum(0, keepdims=True), 1e-12)
        for key, sc in (("genes_share", sh), ("genes_ws", P * sh)):
            for j, name in enumerate(names):
                meta.setdefault(key, {})[name] = list(var[np.argsort(sc[j])[::-1][:n_rank]])
        if i > 0:
            w = af.kept_layer_w(m, i)
            prev = list(m.factor_names[i - 1])
            for c in range(w.shape[1]):
                meta["parents"][prev[c]] = names[int(np.argmax(w[:, c]))]
    np.savez_compressed(npz_path, **arrays)
    meta.update(extra or {})
    with open(json_path, "w") as f:
        json.dump(meta, f)


def share_programmes(m, n_rank):
    """The share-readout programmes of every layer with at least two kept factors: "<layer> <factor>" -> genes."""
    from . import analyses_factors as af
    var = np.asarray(m.adata.var_names).astype(str)
    progs = {}
    for i, ln in enumerate(m.layer_names):
        if len(m.factor_lists[i]) < 2:
            continue
        P = af.psi(m, i)
        sh = P / np.maximum(P.sum(0, keepdims=True), 1e-12)
        for j, name in enumerate(m.factor_names[i]):
            progs[f"{ln} {name}"] = list(var[np.argsort(sh[j])[::-1][:n_rank]])
    return progs


def ablation_diag(m, a, variant, spec, minutes, top):
    """The record of an ablation fit: kept layer sizes, the posterior BRD and ARD of the kept layer-0
    factors, final loss, the log-likelihood per count of the fitted cells at the posterior means (every factor of the
    final fit) under the model's own likelihood (the negative binomial at its inverse dispersion, or the Poisson),
    and the share of each kept layer-0 factor's weight in its top genes."""
    import jax
    from scipy.special import gammaln
    keep0 = np.asarray(m.factor_lists[0], dtype=int)
    ln0 = m.layer_names[0]
    W0 = np.asarray(m.pmeans[f"{ln0}W"], dtype=float)
    Z0 = np.asarray(m.pmeans[f"{ln0}z"], dtype=float)
    X = a.layers["counts"]
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    cs = np.asarray(m.pmeans["cell_scale"], dtype=float).reshape(len(Z0), -1)
    gs = np.asarray(m.pmeans["gene_scale"], dtype=float).reshape(-1, W0.shape[1])
    mu = (Z0 @ W0) * cs * gs[0][None, :]
    theta = m.nb_theta_values() if getattr(m, "likelihood", "poisson") == "negative_binomial" else None
    if theta is None:
        ll = float((X * np.log(mu + 1e-12) - mu - gammaln(X + 1)).sum() / X.sum())
    else:  # one gene-scale row in the ablation data, so one inverse dispersion
        th = float(np.mean(theta))
        ll = float((gammaln(X + th) - gammaln(th) - gammaln(X + 1) + th * (np.log(th) - np.log(th + mu))
                    + X * (np.log(mu + 1e-12) - np.log(th + mu))).sum() / X.sum())
    Wk = W0[keep0]
    srt = np.sort(Wk, axis=1)[:, ::-1]
    return dict(variant=variant, layer_sizes=[len(fl) for fl in m.factor_lists], minutes=round(minutes, 2),
                device=str(jax.devices()[0]), final_loss=float(m.final_loss()), loglik_per_count=ll,
                likelihood=getattr(m, "likelihood", "poisson"),
                brd=np.asarray(m.pmeans["brd"], dtype=float).ravel()[keep0].round(4).tolist(),
                ard=np.asarray(m.pmeans["ard"], dtype=float).ravel()[keep0].round(4).tolist(),
                top50_weight_share=(srt[:, :top].sum(1) / srt.sum(1)).round(4).tolist(),
                model_kwargs=spec["model"], filter_overrides=spec["filter"])


# =========================================================================== programmes: technical factors
UNMATCHED_MAX_CELLS = 10   # a layer-0 factor that is the largest factor of fewer cells
UNMATCHED_MAX_R = 0.3      # and whose gene scores correlate below this with every simulated group and programme
MATCH_MIN_OVERLAP = 0.25   # matched_layer0: the overlap coefficient of a factor's first genes with a simulated set


def simulated_gene_sets(truth, defacs):
    """[(name, genes)] of a programme simulation: the up-regulated genes (DE factor above 1) of every group at every
    level ("<level>:<group>"), and the genes of every programme."""
    de = pd.read_csv(defacs)
    out = [(f"{lvl}:{g}", set(d.loc[d["de_factor"] > 1, "gene"].astype(str))) for (lvl, g), d in
           de.groupby(["level", "group"])]
    return out + [(p, {g for g, q in truth["gene_program"].items() if q == p}) for p in truth["programs"]]


def matched_layer0(json_path, truth, defacs, ng):
    """{layer-0 factor: (best overlap coefficient, simulated set)} of a saved fit (save_fit): the overlap coefficient
    |A & B| / min(|A|, |B|) between the factor's first ``ng`` genes by share of the gene scores (genes_share) and each
    simulated gene set (simulated_gene_sets). A factor matches a simulated group or programme if the best is at least
    MATCH_MIN_OVERLAP. The ranking stands in for the
    gene scores, which the ablation fits did not save: on the ten full models saved whole (rule
    analysis_programme_edges_fit) the rule agrees with the correlation rule of drop_unmatched_layer0 (r of at least
    UNMATCHED_MAX_R) on all 178 layer-0 factors."""
    meta = json.load(open(json_path))
    sets = simulated_gene_sets(truth, defacs)
    out = {}
    for f in meta["layers"][0]["factors"]:
        top = set(meta["genes_share"][f][:ng])
        out[f] = max(((len(top & S) / min(ng, len(S)), n) for n, S in sets if S), key=lambda t: t[0])
    return out


def drop_unmatched_layer0(m, truth, defacs):
    """Mark as technical, and remove from the model, the layer-0 factors that match nothing simulated
    (scd.tl.set_technical_factors and scd.tl.drop_technical): the largest factor of fewer than UNMATCHED_MAX_CELLS cells whose gene scores (Psi) correlate below
    UNMATCHED_MAX_R with the simulated gene scores of every group, at every level (the log Splatter DE factors of the
    genes the group itself up-regulates, 0 elsewhere), and of every programme (its log fold changes on its genes).
    They absorb the excess variance of Splatter's lowly expressed genes. The factors are renamed afterwards (set_factor_names). Used for the
    one model of Supplementary Figure sims_programme_example only.

    ``truth``: the programme truth record (dict); ``defacs``: path of the data set's defacs.csv.
    Returns ({name before removal: dict(best_r, cells)} of the removed factors, {name before: name after} of the kept
    factors of every layer)."""
    import scdef as scd
    from . import analyses_factors as af
    m.annotate_adata()
    var = np.asarray(m.adata.var_names).astype(str)
    de = pd.read_csv(defacs)
    refs = []
    for _, d in de.groupby(["level", "group"]):
        d = d.set_index("gene")["de_factor"]
        refs.append(np.array([np.log(d[x]) if x in d.index and d[x] > 1 else 0.0 for x in var]))
    for p in truth["programs"]:
        refs.append(np.array([np.log(truth["fold"][g]) if truth["gene_program"].get(g) == p else 0.0 for g in var]))
    P = af.psi(m, 0)
    main = m.adata.obs[m.layer_names[0]].astype(str).value_counts()
    out = {}
    for j, f in enumerate([str(x) for x in m.factor_names[0]]):
        best = max(np.corrcoef(P[j], s)[0, 1] for s in refs)
        if int(main.get(f, 0)) < UNMATCHED_MAX_CELLS and best < UNMATCHED_MAX_R:
            out[f] = dict(best_r=round(float(best), 3), cells=int(main.get(f, 0)))
    before = {(i, int(o)): str(n) for i in range(m.n_layers) for o, n in zip(m.factor_lists[i], m.factor_names[i])}
    if out:
        scd.tl.set_technical_factors(m, factors=list(out))
        scd.tl.drop_technical(m)
    after = {(i, int(o)): str(n) for i in range(m.n_layers) for o, n in zip(m.factor_lists[i], m.factor_names[i])}
    return out, {before[k]: v for k, v in after.items() if k in before}


# =========================================================================== programmes: scoring
def components(npz_path, json_path, key):
    """[(label, layer, genes, cell scores)] of a saved scDEF fit: every factor of every
    saved layer, its genes by the readout `key` (genes, genes_w, genes_share, genes_ws) and its cell weights.
    Returns [] when the fit lacks the readout."""
    meta = json.load(open(json_path))
    if key not in meta:
        return []
    z = np.load(npz_path, allow_pickle=True)
    return [(name, L["layer"], meta[key][name], z[f"z_{L['layer']}"][:, j])
            for L in meta["layers"] for j, name in enumerate(L["factors"])]


def method_components(npz_path, json_path, clusters, key="genes"):
    """[(label, "", genes, cell scores)] of another method's programme run: clusters
    (PCA + Leiden: each cluster's indicator) or factors (the latent column of each factor), with the genes of the
    readout `key` (genes, or genes_share for the factor models). Returns [] when the run lacks the readout."""
    meta = json.load(open(json_path))
    if key not in meta:
        return []
    z = np.load(npz_path, allow_pickle=True)
    out = []
    if clusters:
        lab = z["assign"]
        for k, g in meta[key].items():
            out.append((k, "", g, (lab == k).astype(float)))
    else:
        lat = z["latent"]
        for k, g in meta[key].items():
            if int(k) < lat.shape[1]:
                out.append((k, "", g, lat[:, int(k)]))
    return out


NONNEG_FACTOR_FITS = ("scDEF", "NMF", "scHPF")   # fits whose cell scores are non-negative factor weights


def _normalised(comps):
    """The cell scores as each cell's share of its weights over the components of the same layer (rows summing to
    1), as for the cell-type metrics of the non-negative factor models."""
    by_layer = {}
    for i, (_, layer, _, s) in enumerate(comps):
        by_layer.setdefault(layer, []).append(i)
    out = list(comps)
    for idx in by_layer.values():
        tot = np.maximum(np.sum([np.clip(comps[i][3], 0, None) for i in idx], axis=0), 1e-12)
        for i in idx:
            lab, layer, genes, s = comps[i]
            out[i] = (lab, layer, genes, np.clip(s, 0, None) / tot)
    return out


def read_components(files, readout, clusters):
    """The components of one row of programs_scores.csv: files = {fit: (npz, json)}; readout = (fit, gene key). The
    cell scores of the non-negative factor models are normalised per cell."""
    fit, key = readout
    npz, js = files[fit]
    if fit.startswith("scDEF"):
        comps = components(npz, js, key)
    else:
        comps = method_components(npz, js, clusters, key)
    if not clusters and fit.startswith(NONNEG_FACTOR_FITS):
        comps = _normalised(comps)
    return comps


def _tree_fields(obs, lvl, grp, lab, parents, assign):
    """Where a matched factor's tree parent sits: its cells in the programme's scope, the scope's
    cells under it, and its cells in the top branch (GroupA) containing the scope."""
    scope = obs[lvl].astype(str).to_numpy() == grp
    par = parents[lab]
    up = [k for k, v in assign.items() if (v == par).any()]
    cells = assign[up[0]] == par if up else np.zeros(len(scope), bool)
    br = obs.loc[scope, "GroupA"].astype(str).mode().iloc[0]
    in_branch = obs["GroupA"].astype(str).to_numpy() == br
    return dict(parent=par, parent_cells_in_scope=float(scope[cells].mean()) if cells.any() else np.nan,
                scope_cells_under_parent=float(cells[scope].mean()),
                parent_cells_in_branch=float(in_branch[cells].mean()) if cells.any() else np.nan)


SPREAD_MIN_RATIO = 0.5    # Not in config/analyses_sim.yaml: the
                          # programmes config is a parameter of the rules that make the data sets and fit the models,
                          # so a new key there reruns all of them.


def groups_spanned(scores, groups, min_ratio=SPREAD_MIN_RATIO):
    """The number of finest groups whose mean (non-negative) cell score is at least ``min_ratio`` times that of the
    group with the largest mean. Factor weights are never exactly zero, so a share of the total weight does not
    separate a program of one group from a shared one (every factor held at least 5% of its weight in every group)."""
    m = pd.Series(np.clip(np.asarray(scores, dtype=float), 0, None)).groupby(np.asarray(groups)).mean()
    return int((m >= min_ratio * m.max()).sum()) if m.max() > 0 else 0


def programme_rows(ds, obs, truth, act, files, cfg):
    """The rows of programs_scores.csv of one data set: per readout and programme, the precision
    of the top genes of the component that best recovers the programme's genes, the Spearman correlation of that
    component's cell scores with the true activity (and the best over components), and for the tree fit the tree
    parent of the matched factor."""
    from scipy.stats import spearmanr
    ng = int(cfg["genes_per_programme"])
    sim_ = similarity(ds, cfg["similarity"])
    tree = cfg["tree_method"]
    rows = []
    for label, readout in cfg["readouts"].items():
        if readout[0] not in files:
            continue
        comps = read_components(files, readout, clusters=readout[0] in cfg["other"]["cluster_methods"])
        if not comps:
            continue
        parents = assign = None
        if readout[0] == tree:
            z = np.load(files[tree][0], allow_pickle=True)
            parents = json.load(open(files[tree][1]))["parents"]
            assign = {k[len("assign_"):]: z[k] for k in z.files if k.startswith("assign_")}
        for p, name in enumerate(truth["programs"]):
            G = {g for g, q in truth["gene_program"].items() if q == name}
            prec = [len(set(g[:ng]) & G) / ng for _, _, g, _ in comps]
            b = int(np.argmax(prec))
            lab, layer, genes, s = comps[b]
            rho = spearmanr(s, act[:, p]).correlation
            rho_best = max(spearmanr(c[3], act[:, p]).correlation for c in comps)
            fine = obs["GroupC"].astype(str).to_numpy()
            row = dict(id=ds, similarity=sim_, method=label, program=name, gene_precision=prec[b], cell_spearman=rho,
                       best_cell_spearman=rho_best, component=lab, layer=layer,
                       groups_spanned=groups_spanned(s, fine),
                       true_groups_spanned=groups_spanned(act[:, p], fine))
            lvl, grp, _ = cfg["programs"][name]
            if parents is not None and lvl is not None and lab in parents:
                row.update(_tree_fields(obs, lvl, grp, lab, parents, assign))
            rows.append(row)
    return rows


def extra_programme_rows(ds, truth, files, methods, cfg):
    """programs_scores_extra.csv: the gene precision of the best factor of each
    sparse NMF run, with its number of factors and sparsity."""
    ng = int(cfg["genes_per_programme"])
    rows = []
    for method in methods:
        npz, js = files[method]
        comps = method_components(npz, js, clusters=False)
        if not comps:
            continue
        meta = json.load(open(js))
        for name in truth["programs"]:
            G = {g for g, q in truth["gene_program"].items() if q == name}
            prec = [len(set(g[:ng]) & G) / ng for _, _, g, _ in comps]
            rows.append(dict(id=ds, similarity=similarity(ds, cfg["similarity"]), method=method, program=name,
                             gene_precision=max(prec), K=meta["K"], W_zero=meta["W_zero"], H_zero=meta["H_zero"]))
    return rows


# =========================================================================== ablation: scoring
def ablation_sim_rows(ds, obs, truth, variant, npz_path, json_path, cfg, defacs=None):
    """The rows of one ablation fit on one programme simulation: the fit (layers, layer-0 factors,
    sizes, log-likelihood, top-50 weight share, best ARI of any layer with each true level and, given ``defacs``, the
    layer-0 factors that match a simulated group or programme and those that match nothing, matched_layer0) and, per
    programme, the share-readout gene precision, the layer and the matched factor's parent's cells in the scope's top
    branch."""
    from sklearn.metrics import adjusted_rand_score
    ng = int(cfg["genes_per_programme"])
    sim_ = similarity(ds, cfg["similarity"])
    comps = components(npz_path, json_path, "genes_share")
    z = np.load(npz_path, allow_pickle=True)
    meta = json.load(open(json_path))
    parents = meta["parents"]
    assign = {k[len("assign_"):]: z[k] for k in z.files if k.startswith("assign_")}
    diag = meta.get("diag", {})
    fr = dict(id=ds, similarity=sim_, variant=variant, n_layers=len(meta["layers"]),
              n_l0=len(meta["layers"][0]["factors"]),
              sizes="-".join(str(len(L["factors"])) for L in meta["layers"]),
              loglik_per_count=diag.get("loglik_per_count", np.nan),
              top50_weight_share=float(np.median(diag["top50_weight_share"])) if diag else np.nan)
    for lvl in ("GroupC", "GroupB", "GroupA"):
        g = obs[lvl].astype(str).to_numpy()
        fr[f"ari_{lvl}"] = max(adjusted_rand_score(g, v) for v in assign.values())
    if defacs is not None:
        best = [b for b, _ in matched_layer0(json_path, truth, defacs, ng).values()]
        fr["n_l0_matched"] = int(sum(b >= MATCH_MIN_OVERLAP for b in best))
        fr["n_l0_unmatched"] = len(best) - fr["n_l0_matched"]
    rows = []
    for name in truth["programs"]:
        G = {g for g, q in truth["gene_program"].items() if q == name}
        prec = [len(set(g[:ng]) & G) / ng for _, _, g, _ in comps]
        b = int(np.argmax(prec))
        lab, layer = comps[b][0], comps[b][1]
        row = dict(id=ds, similarity=sim_, variant=variant, program=name, gene_precision=prec[b], layer=layer,
                   parent_cells_in_branch=np.nan)
        lvl, grp, _ = cfg["programs"][name]
        if lvl is not None and lab in parents:
            row["parent_cells_in_branch"] = _tree_fields(obs, lvl, grp, lab, parents, assign)["parent_cells_in_branch"]
        rows.append(row)
    return fr, rows


def spectra_coherence(D, gene_index, genes, top):
    """Spectra's coherence of a programme's first `top` genes on held-out cells:
    the mean over gene pairs of log(p_gh + 0.01) - log(p_g + 0.01) - log(p_h + 0.01)."""
    N = D.shape[0]
    idx = [gene_index[g] for g in genes if g in gene_index][:top]
    d = D[:, idx]
    n = d.sum(0)
    co = d.T @ d
    iu = np.triu_indices(len(idx), 1)
    coh = np.log(co[iu] / N + 0.01) - np.log(np.outer(n / N + 0.01, n / N + 0.01)[iu])
    return float(coh.mean())


def ablation_real_rows(data, variant, res, D, gene_index, top):
    dg = res["diag"]
    fit = dict(data=data, variant=variant, sizes="-".join(map(str, dg["layer_sizes"])),
               loglik_per_count=dg["loglik_per_count"], top50_weight_share=float(np.median(dg["top50_weight_share"])),
               brd_range=f"{min(dg['brd']):.2g}-{max(dg['brd']):.2g}",
               ard_range=f"{min(dg['ard']):.2g}-{max(dg['ard']):.2g}")
    rows = [dict(data=data, variant=variant, layer=name.split(" ")[0], program=name,
                 coherence=spectra_coherence(D, gene_index, genes, top)) for name, genes in res["programs"].items()]
    return fit, rows


def ablation_tests(sim_programmes, real_coherence, cfg_tests, n_programmes):
    """The paired tests the text cites (ablation_tests.py): simulations, each reduced model's programme gene precision
    paired with the full model's, better / equal / worse and the two-sided Wilcoxon signed-rank test (zero_method
    wilcox); PBMCs, the coherence of the layer-0 programmes against the full model's, two-sided Mann-Whitney U."""
    from scipy import stats
    ref = cfg_tests["reference"]
    wide = sim_programmes.pivot_table(index=["id", "program"], columns="variant", values="gene_precision",
                                      aggfunc="first")
    if wide.shape[0] != n_programmes or not wide.notna().all().all():
        raise ValueError(f"expected {n_programmes} programmes with every variant, got {wide.shape}")
    sims = {}
    for v in cfg_tests["variants"]:
        diff = (wide[v] - wide[ref]).to_numpy()
        w = stats.wilcoxon(wide[v], wide[ref], zero_method=cfg_tests["zero_method"], alternative="two-sided")
        sims[v] = dict(better=int((diff > 0).sum()), equal=int((diff == 0).sum()), worse=int((diff < 0).sum()),
                       median_full=float(wide[ref].median()), median_variant=float(wide[v].median()),
                       wilcoxon_statistic=float(w.statistic), p=float(w.pvalue))
    df = real_coherence[real_coherence["layer"].astype(str) == cfg_tests["layer"]]
    pbmcs = {}
    for data, g in df.groupby("data"):
        full = g.loc[g["variant"] == ref, "coherence"].to_numpy()
        pbmcs[data] = {}
        for v in cfg_tests["variants"]:
            x = g.loc[g["variant"] == v, "coherence"].to_numpy()
            if len(x) == 0:   # a variant not fitted on the PBMCs (ablation.real.variants)
                continue
            u = stats.mannwhitneyu(x, full, alternative="two-sided")
            pbmcs[data][v] = dict(n_full=len(full), n_variant=len(x), median_full=float(np.median(full)),
                                  median_variant=float(np.median(x)), p=float(u.pvalue))
    return dict(simulations=sims, pbmcs=pbmcs)


# =========================================================================== kappa and hyperparameter grids
def load_sim_model(model_dir, scdef_input):
    """A saved scDEF model of a simulation with its input (annotated as the paper's scorers did)."""
    from . import models
    a = models.read_prepared(scdef_input)
    import scdef as scd
    m = scd.scDEF.load(model_dir, adata=a)
    if "L0" not in m.adata.obs:
        m.annotate_adata()
    return m


def kappa_rows(m, inp_obs, groups, base, hierarchy_obs, scfg, truth=None):
    """The scores of one fit of the kappa grid: per layer but the root, the ARI of its assignments to each true level and to the
    batches; at layer 0 under the protocol, cell-type ARI and ASW, batch ASW and ARI, and the groups kept. With the
    simulation's truth, also the AUPRC of the marker scores at the best-ARI layer of each true level, as in
    ``hyper_records`` (rows ``Signature AUPRC to <level>`` and ``Level recovery to <level>``, at that layer, so that the kappa grid shows the rows of the other grids)."""
    from sklearn.metrics import adjusted_rand_score
    from . import evaluation as E
    rows = []
    if truth is not None:
        import scdef as scd
        levels = [(ln, m.adata.obs[ln].astype(str).to_numpy()) for ln in m.layer_names]
        msig, msc = scd.tl.marker_genes(m)
        lm = E.level_metrics(inp_obs, levels, msig, truth, hierarchy_obs, scfg["top_genes"], gene_scores=msc,
                             var_names=list(m.adata.var_names))
        for tl, r in lm.items():
            rows.append(dict(base, layer=int(r["method_level_index"]), metric=f"Signature AUPRC to {tl}",
                             value=r["signatures_auprc"]))
            rows.append(dict(base, layer=int(r["method_level_index"]), metric=f"Level recovery to {tl}",
                             value=r["recovery"]))
    for k, ln in enumerate(m.layer_names[:-1]):
        z = m.adata.obs[ln].astype(str).to_numpy()
        for tl in hierarchy_obs:
            rows.append(dict(base, layer=k, metric=f"ARI to {tl}",
                             value=float(adjusted_rand_score(inp_obs[tl].astype(str), z))))
        rows.append(dict(base, layer=k, metric="Batch ARI (layer assignments)",
                         value=float(adjusted_rand_score(inp_obs["Batch"].astype(str), z))))
    pv, clusters, _ = E.protocol_values(inp_obs, hierarchy_obs[0], "Batch", "scDEF", scfg, latent=m.adata.obsm["X_L0"])
    for metric in ("Cell Type ARI", "Cell Type ASW", "Batch ASW", "Batch ARI"):
        rows.append(dict(base, layer=0, metric=metric, value=pv.get(metric)))
    bg = E.batch_groups(inp_obs, clusters, groups, scfg["batch_groups"], hierarchy_obs[0])
    rows.append(dict(base, layer=0, metric="Specific groups kept", value=bg["specific_kept"]))
    rows.append(dict(base, layer=0, metric="Shared groups kept", value=bg["shared_kept"]))
    return rows


TOP_WEIGHT_GENES = 50   # hyper_records: as the ablation's top_weight_genes


def hyper_records(m, inp_obs, groups, truth, hierarchy_obs, scfg):
    """The scores of one fit of the hyperparameter grid: per true level the best-ARI layer, its ARI, and the precision and AUPRC of its
    marker genes (scd.tl.marker_genes); at layer 0 under the protocol, cell-type ARI and ASW, batch ASW, and the groups
    kept."""
    import scdef as scd
    from . import evaluation as E
    levels = [(ln, m.adata.obs[ln].astype(str).to_numpy()) for ln in m.layer_names]
    msig, msc = scd.tl.marker_genes(m)
    lm = E.level_metrics(inp_obs, levels, msig, truth, hierarchy_obs, scfg["top_genes"], gene_scores=msc,
                         var_names=list(m.adata.var_names))
    recs = []
    for tl, r in lm.items():
        recs += [dict(level=tl, metric="Level recovery", value=r["recovery"]),
                 dict(level=tl, metric="Best layer", value=r["method_level_index"]),
                 dict(level=tl, metric="Level signatures", value=r["signatures"]),
                 dict(level=tl, metric="Level signatures AUPRC", value=r["signatures_auprc"])]
    pv, clusters, _ = E.protocol_values(inp_obs, hierarchy_obs[0], "Batch", "scDEF", scfg, latent=m.adata.obsm["X_L0"])
    for metric in ("Cell Type ARI", "Cell Type ASW", "Batch ASW"):
        recs.append(dict(level="layer 0", metric=metric, value=pv.get(metric)))
    bg = E.batch_groups(inp_obs, clusters, groups, scfg["batch_groups"], hierarchy_obs[0])
    recs += [dict(level="layer 0", metric="Specific groups kept", value=bg["specific_kept"]),
             dict(level="layer 0", metric="Shared groups kept", value=bg["shared_kept"])]
    # the median over the kept layer-0 factors of the fraction of their gene weights in their top 50 genes, as
    # ablation_diag
    keep0 = np.asarray(m.factor_lists[0], dtype=int)
    W0 = np.asarray(m.pmeans[f"{m.layer_names[0]}W"], dtype=float)[keep0]
    srt = np.sort(W0, axis=1)[:, ::-1]
    recs.append(dict(level="layer 0", metric="Top 50 weight",
                     value=float(np.median(srt[:, :TOP_WEIGHT_GENES].sum(1) / srt.sum(1)))))
    return recs

