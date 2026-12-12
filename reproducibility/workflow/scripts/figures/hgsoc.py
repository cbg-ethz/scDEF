"""Figures 6 and 7 (fig5_hgsoc, fig6_hgsoc), the HGSOC tree (supp_hgsoc_tree) and Table S1 (supp_hgsoc_names_table).

Figure 6 (patients): A hierarchy, nodes split by patient; B cells per patient per factor and C UMAPs of the cell
weights by patient (as in the preprint), both at the layers of fig5_layers; the decomposition's patient-specific layer-0 factors are in Supplementary Figure
supp_hgsoc_programmes; D PCA UMAP; E Harmony UMAP; F patients per cluster.
Figure 7 (treatment): A the mean weight fraction of each layer-2 state in each patient before and after NACT; B PROGENy pathway
scores per factor; C radial hierarchy by treatment and by patient; D radial hierarchy colored by the scores of four
genes. The factor names and the technical factors are picks (config/picks.yaml, hgsoc/batch).
Supplementary Figure supp_hgsoc_programmes: the programs plot (scd.pl.programmes) of the decomposition, layer 0 up to
layer 4, with the cells grouped by treatment phase and by patient within each phase, every layer-0 factor with at least
20 cells as a row, the patient-specific ones (by the rate of use in each
patient) in bold, and those enriched in
one treatment phase across patients in the color of that phase.
"""
import os
import textwrap
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")


import harmonypy  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

import scdef as scd  # noqa: E402
from scdef.utils import data_utils  # noqa: E402
from _benchmark import analyses_factors, figures_hgsoc, graphs  # noqa: E402

cfg, pk = sm.params.cfg, sm.params.picks
TREAT = list(cfg["phases"])
TCOL = figures_hgsoc.treatment_colors(TREAT)
SITE_COLORS = ["#2b2b2b", "#a8a8a8", "#6b6b6b", "#d4d4d4"]   # Supplementary Figure S20: sampling sites, by size
LAYERS = [int(k) for k in cfg["layers"]]
FIG5_LAYERS = [int(k) for k in cfg.get("fig5_layers", cfg["layers"])]     # Figure 6 B and C
FIG6_LAYERS = [int(k) for k in cfg.get("fig6_layers", cfg["layers"])]     # Figure 7 B
MIN_SHARE = float(cfg["min_share"])
MIN_PHASE = int(cfg["min_phase"])
TECHNICAL = tuple(pk["technical"])
NAMES = dict(pk["names"])
GENES = list(pk["gene_trees"])
fc.apply_batch_style()


def factor_order(m, k):
    """Layer-k factors grouped by their parent in the layer above, then by size."""
    names = list(m.factor_names[k])
    sizes = m.adata.obs[m.layer_names[k]].astype(str).value_counts()
    keep = [i for i in range(len(names)) if sizes.get(names[i], 0) > 0]
    if k + 1 < m.n_layers:
        parent = np.argmax(analyses_factors.kept_layer_w(m, k + 1), axis=0)
        return [names[i] for i in sorted(keep, key=lambda i: (parent[i], -sizes.get(names[i], 0)))]
    return sorted([names[i] for i in keep], key=lambda f: -sizes.get(f, 0))


def stacked_bars(ax, m, k, key, colors, order, tick_size=5.2, labels=True):
    col = m.adata.obs[m.layer_names[k]].astype(str)
    ct = pd.crosstab(col, m.adata.obs[key]).reindex(order).fillna(0)
    bottom = np.zeros(len(ct))
    for c in ct.columns:
        ax.bar(range(len(ct)), ct[c], bottom=bottom, color=colors[c], width=0.85, lw=0, label=c)
        bottom += ct[c].to_numpy()
    if labels:
        ax.set_xticks(range(len(ct)), [f.split("_")[-1] for f in order], rotation=90, fontsize=tick_size)
        ax.tick_params(axis="x", length=1.5, pad=1)
    else:
        ax.set_xticks([])
    ax.set_xlim(-0.6, len(ct) - 0.4)
    ax.tick_params(axis="y", labelsize=5.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ct


def embeddings(a):
    """Uncorrected UMAP (the PCA UMAP stored with the data) and a Harmony UMAP; Leiden on both."""
    lc = cfg["leiden"]
    out = {}
    x = a.copy()
    sc.pp.neighbors(x, use_rep="X_pca", n_neighbors=int(lc["n_neighbors"]), random_state=0)
    sc.tl.leiden(x, resolution=float(lc["resolution"]), flavor="igraph", n_iterations=2, directed=False,
                 random_state=0)
    out["PCA"] = (np.asarray(a.obsm["X_umap"]), x.obs["leiden"].astype(str).to_numpy())
    z = np.asarray(harmonypy.run_harmony(a.obsm["X_pca"], a.obs, ["patient_id"], verbose=False).Z_corr)
    z = z if z.shape[0] == a.n_obs else z.T
    y = sc.AnnData(np.zeros((a.n_obs, 1))); y.obsm["H"] = z
    sc.pp.neighbors(y, use_rep="H", n_neighbors=int(lc["n_neighbors"]), random_state=0)
    sc.tl.umap(y, random_state=0)
    sc.tl.leiden(y, resolution=float(lc["resolution"]), flavor="igraph", n_iterations=2, directed=False,
                 random_state=0)
    out["Harmony"] = (np.asarray(y.obsm["X_umap"]), y.obs["leiden"].astype(str).to_numpy())
    return out


def patients_per_cluster(labels, patients):
    df = pd.crosstab(pd.Series(labels, name="c"), pd.Series(patients, name="p"))
    share = df.div(df.sum(axis=1), axis=0)
    return (share >= MIN_SHARE).sum(axis=1).to_numpy()


def progeny():
    net = pd.read_csv(sm.input.progeny, index_col=0)
    return net.sort_values("padj").groupby("source").head(int(cfg["progeny_top"]))


def patient_factors(dec, ref):
    """The decomposition's patient-specific layer-0 factors: the fraction of the cells of one patient that use the factor
    (more than use_share of their normalized L0 weight) at least patient_factor_min_ratio times that of any other
    patient (figures_hgsoc.batch_specific_by_rate). ``ref`` is not used."""
    rep = figures_hgsoc.batch_specific_by_rate(dec, "patient_id", float(sm.params.treatment["use_share"]),
                                               float(cfg["patient_factor_min_ratio"]),
                                               int(cfg["patient_factor_min_patient_cells"]),
                                               int(cfg["patient_factor_min_cells"]))
    rep = rep[rep["specific"]]
    obs = dec.adata.obs
    W, genes = fc.l0_weights(dec), np.asarray(dec.adata.var_names)
    idx = {f: i for i, f in enumerate(dec.factor_names[0])}
    rows = []
    for _, r in rep.iterrows():
        f = r["factor"]
        mk = (obs["L0"].astype(str) == f).to_numpy()
        rows.append(dict(factor=f, n=int(mk.sum()), patient=r["batch"], rate=float(r["rate"]),
                         rate_second=float(r["rate_second"]), ratio=float(r["ratio"]),
                         post=float((obs.loc[mk, "treatment_phase"] == TREAT[1]).mean()),
                         genes=list(genes[np.argsort(W[idx[f]])[::-1][:3]])))
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def layer_umaps(fig, spec, m, pcol):
    """UMAPs of the cell weights of each layer in FIG5_LAYERS, colored by patient (scd.tl.umap, as Figure 5)."""
    scd.tl.umap(m, layers=sorted(FIG5_LAYERS, reverse=True))
    pv = m.adata.obs["patient_id"].astype(str).to_numpy()
    g = GridSpecFromSubplotSpec(1, len(FIG5_LAYERS), subplot_spec=spec, wspace=0.06)
    for j, k in enumerate(FIG5_LAYERS):
        ax = fig.add_subplot(g[j])
        fc.scatter(ax, np.asarray(m.adata.obsm[f"X_umap_{m.layer_names[k]}"]), pv, pcol, f"Layer {k}")


def fig5(ref, dec, a, pcol, emb):
    patients = list(a.obs["patient_id"].cat.categories)
    fig = plt.figure(figsize=(7.2, 4.4))
    G = GridSpec(3, 2, figure=fig, width_ratios=[3.2, 1], height_ratios=[1.0, 1.15, 1.05],
                 hspace=0.45, wspace=0.14, left=0.05, right=0.99, top=0.955, bottom=0.1)
    letters = []
    ax = fig.add_subplot(G[0, 0])
    g = scd.pl.make_graph(ref, wedged="patient_id", show_signatures=False, n_cells=True, show_label=False)
    graphs.render_into(ax, g, "16,3.6!")
    letters.append((G[0, 0], "A"))
    # The factors of L0 and L1 are not labeled, as in fig6_hgsoc B, so their bars are narrower than those of the layers
    # above, which are labeled at 5.2 pt without overlaps; layers with few factors get a minimum width.
    widths = [0.5 * len(factor_order(ref, k)) if k < 2 else max(len(factor_order(ref, k)), 4) for k in FIG5_LAYERS]
    gB = GridSpecFromSubplotSpec(1, len(FIG5_LAYERS), subplot_spec=G[1, 0], width_ratios=widths, wspace=0.34)
    for j, k in enumerate(FIG5_LAYERS):
        axb = fig.add_subplot(gB[j])
        order = factor_order(ref, k)
        stacked_bars(axb, ref, k, "patient_id", pcol, order, labels=k >= 2)
        axb.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
        axb.set_title(f"Layer {k}", fontsize=6.5, pad=2)
        if j == 0:
            axb.set_ylabel("cells", fontsize=6, labelpad=1)
            letters.append((G[1, 0], "B"))
    pf = patient_factors(dec, ref)
    layer_umaps(fig, G[2, 0], ref, pcol)
    letters.append((G[2, 0], "C"))
    pv = ref.adata.obs["patient_id"].astype(str).to_numpy()
    av = a.obs["patient_id"].astype(str).to_numpy()
    for i, name in enumerate(("PCA", "Harmony")):
        axr = fig.add_subplot(G[i, 1])
        fc.scatter(axr, emb[name][0], av, pcol, name)
        letters.append((G[i, 1], "DE"[i]))
    axf = fig.add_subplot(G[2, 1])
    groups = {"PCA": patients_per_cluster(emb["PCA"][1], av),
              "Harmony": patients_per_cluster(emb["Harmony"][1], av),
              "scDEF": patients_per_cluster(ref.adata.obs["L0"].astype(str).to_numpy(), pv),
              "scDEF\ndecomp.": patients_per_cluster(dec.adata.obs["L0"].astype(str).to_numpy(),
                                                     dec.adata.obs["patient_id"].astype(str).to_numpy())}
    box_col = {"PCA": "#e377c2", "Harmony": "#d62728", "scDEF": "#2ca02c", "scDEF\ndecomp.": "#98df8a"}
    for i, (name, v) in enumerate(groups.items()):
        col = box_col[name]
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
        axf.scatter(i + jit, v, s=3, lw=0, color=col, alpha=0.9, zorder=1)
        axf.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True, zorder=2,
                    boxprops=dict(facecolor=plt.matplotlib.colors.to_rgba(col, 0.45), edgecolor=col, lw=0.7),
                    medianprops=dict(color=col, lw=0.8), whiskerprops=dict(color=col, lw=0.7),
                    capprops=dict(color=col, lw=0.7))
    shown = {"scDEF\ndecomp.": "scDEF\n(decomposed)"}   # the key stays, for the numbers
    axf.set_xticks(range(len(groups)), [shown.get(k, k) for k in groups], fontsize=5.2)
    axf.set_ylabel("patients per cluster", fontsize=6, labelpad=1)
    axf.set_ylim(0, len(patients) + 0.5)
    axf.set_xlim(-0.5, len(groups) - 0.35)   # room for the last label inside the figure
    axf.tick_params(axis="y", labelsize=5.2)
    for side in ("top", "right"):
        axf.spines[side].set_visible(False)
    letters.append((G[2, 1], "F"))
    h = [plt.Line2D([], [], marker="o", ls="", ms=3, mfc=pcol[p], mec="none") for p in patients]
    fig.legend(h, patients, loc="lower left", ncol=len(patients), frameon=False, fontsize=5.2,
               bbox_to_anchor=(0.04, 0.0), handletextpad=0.1, columnspacing=0.6)
    for spec, letter in letters:
        bb = spec.get_position(fig)
        fig.text(max(bb.x0 - 0.035, 0.002), bb.y1 + 0.004, letter, fontsize=10, fontweight="bold", va="bottom")
    fc.save(fig, sm.output.fig5_pdf, sm.output.fig5_png, dpi=400)
    plt.close(fig)
    ppc = {k: dict(n_clusters=int(len(v)), median=float(np.median(v)),
                   quartiles=[float(q) for q in np.percentile(v, [25, 75])],
                   single_patient=int((v == 1).sum()), all_patients=int((v == len(patients)).sum()))
           for k, v in groups.items()}
    return ppc, pf


def supp_programmes(dec, specific, pcol, enriched):
    """The programs plot of the decomposition, the cells of each treatment phase ordered by a hierarchical
    clustering of their normalized layer-0 weights (Ward, optimal leaf ordering), with strips for the patient and the
    sampling site, up to
    cells_per_group cells of each patient in each phase, and the tree up to layer 4. Rows: every layer-0 factor with
    at least min_cells cells, the patient-specific ones (patient_factors) in bold; with the default selection by mean
    fraction, no factor of EOC136 is selected, as the weight of its cells is spread over many factors. The labels of the factors
    enriched in one treatment phase across patients (``enriched``: factor -> phase, the Methods rule of Figure 6 C
    applied to the decomposition) are in the color of that phase. The rule counts the cells that use each factor (more than
    use_share of their normalized L0 weight), not the mean weight, because
    counting patients by the sign of the change in mean weight picks 17 factors with at least eight of ten patients in
    one direction, 10 of them patient-specific, from their small weights in the other patients."""
    from scdef.plotting.programmes import _shares, _tree_order
    pc = cfg["programmes"]
    sizes = dec.adata.obs["L0"].astype(str).value_counts()
    rows = [f for f in _tree_order(dec, 0) if sizes.get(f, 0) >= int(pc["min_cells"])]
    specific = set(specific)
    obs = dec.adata.obs
    patients = list(obs["patient_id"].cat.categories)      # by number of cells
    sites = obs["anatomical_location"].astype(str).value_counts().index.tolist()   # by number of cells
    scol = dict(zip(sites, SITE_COLORS))
    obs["anatomical_location"] = pd.Categorical(obs["anatomical_location"].astype(str), categories=sites)
    dec.adata.uns["anatomical_location_colors"] = [scol[x] for x in sites]
    fig = plt.figure(figsize=(7.2, float(pc["height"])))
    G = GridSpec(1, 1, figure=fig, left=0.01, right=0.99, top=0.99, bottom=0.15)
    scd.pl.programmes(dec, groupby="treatment_phase", groups=TREAT, balance_by="patient_id",
                      annotate=["patient_id", "anatomical_location"], cell_order="cluster",
                      top_layer=int(pc["top_layer"]), layer=0, factors=rows, sort_groups=False,
                      max_cells_per_group=int(pc["cells_per_group"]) * len(patients), n_genes=3, fontsize=5.6, fig=fig,
                      node_fontsize=4.8,   # the package default, 3.8, is too small to read
                      subplot_spec=G[0], show=False, pie_size=20, node_labels="genes",
                      colorbar_label="normalized L0 weight", place_parents="tree", pie_by="treatment_phase",
                      legend=False, show_means=False, strip_labels=["treatment", "patient", "site"],
                      width_ratios=(0.72, 0.66, 1.02))
    for ax in fig.axes:
        for lab in ax.get_yticklabels():
            f = lab.get_text().split(" ")[0]
            if f in specific:
                lab.set_fontweight("bold")
            if f in enriched:
                lab.set_color(TCOL[enriched[f]])
    for row, (keys, cols) in enumerate(((TREAT, TCOL), (patients, pcol), (sites, scol))):
        h = [plt.Line2D([], [], marker="s", ls="", ms=4, mfc=cols[k], mec="none") for k in keys]
        fig.legend(h, keys, loc="lower center", ncol=len(keys), frameon=False, fontsize=5.6,
                   bbox_to_anchor=(0.5, 0.044 - 0.021 * row), handletextpad=0.2, columnspacing=0.9)
    fc.save(fig, sm.output.programmes_pdf, sm.output.programmes_png, dpi=400)
    plt.close(fig)
    S = _shares(dec, 0)
    obs = dec.adata.obs.loc[S.index]
    lab = obs["patient_id"].astype(str) + " | " + obs["treatment_phase"].astype(str)
    sig = {str(k): [str(g) for g in v[:10]] for k, v in dec.get_signatures_dict(top_genes=10).items()}
    site = obs["anatomical_location"].astype(str).groupby(lab).agg(lambda v: "/".join(sorted(set(v))))
    return dict(enriched={f: t for f, t in enriched.items() if f in set(rows)},
                mean_weight=S.groupby(lab).mean().round(4).to_dict("index"),
                n_cells=lab.value_counts().to_dict(), site=site.to_dict(),
                top_genes={f: sig.get(f, []) for f in S.columns})


def tex_p(p):
    mant, exp = f"{p:.0e}".split("e")
    return f"${mant} \\times 10^{{{int(exp)}}}$"


def names_table(m, enr, path):
    """Table S1 rows: each layer-2 factor's name, top genes and the best term of each library."""
    sig = m.get_signatures_dict(top_genes=4)
    lines = []
    for f in m.factor_names[2]:
        sub = enr[enr["factor"] == f]
        cells = []
        for lib in cfg["enrichment"]["libraries"]:
            t = sub[sub["Gene_set"] == lib].sort_values("Adjusted P-value").head(1)
            cells.append("--" if not len(t) else
                         f"{t['Term'].iloc[0].split(' (GO:')[0]} ({tex_p(t['Adjusted P-value'].iloc[0])})")
        name = NAMES.get(f, "--").replace("γ", "$\\gamma$").replace("α", "$\\alpha$")
        genes = ", ".join("\\textit{" + g + "}" for g in sig[f][:4])
        row = [f.replace("_", "\\_"), name, genes] + cells
        lines.append(" & ".join(row) + " \\\\")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return lines


def condition_shares(m, k):
    """Mean fraction of each layer-k factor in the layer-k weights of the cells, per patient and treatment phase."""
    obs = m.adata.obs
    pat = obs["patient_id"].astype(str).to_numpy()
    ph = obs["treatment_phase"].astype(str).to_numpy()
    z = np.asarray(m.pmeans[f"{m.layer_names[k]}z"])[:, m.factor_lists[k]]
    share = z / z.sum(1, keepdims=True)
    keep = [p for p in obs["patient_id"].cat.categories
            if min(((pat == p) & (ph == t)).sum() for t in TREAT) >= MIN_PHASE]
    rows = {(p, t): share[(pat == p) & (ph == t)].mean(0) for p in keep for t in TREAT}
    return pd.DataFrame(rows, index=list(m.factor_names[k])).T


def change_order(m, k):
    """Layer-k factors ordered by their mean within-patient change in weight fraction, those higher after NACT first."""
    S = condition_shares(m, k)
    d = (S.xs(TREAT[1], level=1) - S.xs(TREAT[0], level=1)).mean()
    return d.sort_values(ascending=False).index.tolist()


def box_panel(fig, spec, m):
    """Figure 6 A: for each factor of fig6a, box plots of the mean normalized weight (in its layer) of the patients with
    at least MIN_PHASE cells of each phase, treatment-naive and post-NACT, with the patients as points joined by a
    line."""
    sel = [(str(f), str(name) if name else NAMES[str(f)]) for f, name in cfg["fig6a"]]
    # a row above the boxes for the titles, which wrap at about 18 characters, such that they stay inside the figure
    # and clear of panel C
    top = GridSpecFromSubplotSpec(2, 1, subplot_spec=spec, height_ratios=[0.2, 1.0], hspace=0.0)
    g = GridSpecFromSubplotSpec(1, len(sel), subplot_spec=top[1], wspace=0.5)
    out, first = {}, None
    for j, (f, name) in enumerate(sel):
        S = condition_shares(m, int(f.split("_")[0][1:]))
        patients = S.index.get_level_values(0).unique().tolist()
        v = np.array([[S.loc[(p, t), f] for t in TREAT] for p in patients])
        ax = fig.add_subplot(g[j])
        first = first or ax
        bp = ax.boxplot([v[:, 0], v[:, 1]], positions=[0, 1], widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5),
                        boxprops=dict(lw=0.5))
        for patch, t in zip(bp["boxes"], TREAT):
            patch.set_facecolor(matplotlib.colors.to_rgba(TCOL[t], 0.35)); patch.set_edgecolor(TCOL[t])
        for x0, x1 in v:
            ax.plot([0, 1], [x0, x1], color="#b8b8b8", lw=0.35, zorder=1)
        for i, t in enumerate(TREAT):
            ax.scatter(np.full(len(v), i), v[:, i], s=4, color=TCOL[t], lw=0, zorder=3)
        ax.set_xticks([0, 1], ["treatment-\nnaive", "post-\nNACT"], fontsize=5.2)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, None)
        ax.set_title(f"{textwrap.fill(name, 18)}\n{f}", fontsize=5.6, pad=3)
        ax.tick_params(length=2, labelsize=5.2, pad=1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        out[f] = dict(name=name, higher_after=int((v[:, 1] > v[:, 0]).sum()), n_patients=len(patients),
                      median=[round(float(np.median(v[:, i])), 4) for i in range(2)],
                      values={p: [round(float(x), 4) for x in row] for p, row in zip(patients, v)})
    first.set_ylabel("mean normalized weight\nof the patient", fontsize=5.6, labelpad=2)
    return out


TECHNICAL_GRAY = "#8c8c8c"   # the labels of the technical factors in fig6_hgsoc B


def gene_score_colorbar(fig, spec):
    """The color bar of the gene trees of fig6_hgsoc D: the score of the gene in each factor relative to the factor's top
    gene, in the gene colormap of make_graph(gene_score=...) (as in fig3_planaria D)."""
    holder = fig.add_subplot(spec)
    holder.axis("off")
    cax = holder.inset_axes([0.2, 0.45, 0.6, 0.4])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=scd.pl.GENE_CMAP),
                      cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.set_label("Normalized gene score", fontsize=5.4, labelpad=1)
    cb.ax.tick_params(labelsize=5.2, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)


def fig6(m, a, pcol):
    patients = list(a.obs["patient_id"].cat.categories)
    fig = plt.figure(figsize=(7.2, 4.1))
    G = GridSpec(2, 2, figure=fig, width_ratios=[2.6, 1.05], height_ratios=[0.9, 1.0],
                 hspace=0.26, wspace=0.12, left=0.06, right=0.99, top=0.955, bottom=0.085)
    letters = []
    # B: the factors of L0 and L1 are not labeled, so their columns are narrower than those of the layers above, which
    # are labeled at 5.2 pt
    widths = [len(factor_order(m, k)) * (0.45 if k < 2 else 1.0) for k in FIG6_LAYERS]
    panel_a = box_panel(fig, G[0, 0], m)
    letters.append((G[0, 0], "A"))
    orders = {k: [f for f in change_order(m, k) if f in set(factor_order(m, k))] for k in FIG6_LAYERS}
    # ORA of each factor's top genes against PROGENy, z-scored across pathways (Methods)
    res = data_utils.prepare_pathway_factor_scores(m, progeny(), top_genes=int(cfg["progeny_ora_top_genes"]),
                                                   method="ora", z_score=True)
    mats, net_paths = res[0]["Pathway"], res[2]["Pathway"]
    gB = GridSpecFromSubplotSpec(1, len(FIG6_LAYERS), subplot_spec=G[1, 0], width_ratios=widths, wspace=0.3)
    vmax = max(float(np.nanmax(np.abs(mats[k]))) for k in FIG6_LAYERS)
    scores = {}
    for j, k in enumerate(FIG6_LAYERS):
        names = list(m.factor_names[k])
        M = np.asarray(mats[k])[:, [names.index(f) for f in orders[k]]]
        scores[m.layer_names[k]] = pd.DataFrame(M, index=net_paths, columns=orders[k]).round(2).to_dict()
        ax = fig.add_subplot(gB[j])
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        if k < 2:
            ax.set_xticks([])
        else:
            ax.set_xticks(range(len(orders[k])), [f.split("_")[-1] for f in orders[k]], rotation=90, fontsize=5.2)
        for t, f in zip(ax.get_xticklabels(), orders[k]):
            if f in TECHNICAL:
                t.set_color(TECHNICAL_GRAY)
        ax.set_yticks(range(len(net_paths)), net_paths if j == 0 else [], fontsize=5.2)
        ax.tick_params(length=0)
        ax.set_title(f"Layer {k}", fontsize=6.5, pad=2)
        if j == 0:
            letters.append((G[1, 0], "B"))
    cb = fig.colorbar(im, ax=fig.axes[-len(FIG6_LAYERS):], fraction=0.02, pad=0.01)
    cb.set_label("PROGENy z-score", fontsize=5.4, labelpad=2); cb.ax.tick_params(labelsize=5.2, length=2)
    gC = GridSpecFromSubplotSpec(1, 2, subplot_spec=G[0, 1], wspace=0.02)
    for i, (key, title) in enumerate((("treatment_phase", "Treatment"), ("patient_id", "Patient"))):
        ax = fig.add_subplot(gC[i])
        graphs.render_into(ax, graphs.radial_tree(m, wedged=key), "4,4", anchor="C")   # centered
        ax.set_title(title, fontsize=6.5, pad=1)
        if i == 0:
            letters.append((G[0, 1], "C"))
    gD = GridSpecFromSubplotSpec(3, 2, subplot_spec=G[1, 1], wspace=0.02, hspace=0.26, height_ratios=[1, 1, 0.22])
    for i, gene in enumerate(GENES[:4]):
        ax = fig.add_subplot(gD[i // 2, i % 2])
        graphs.render_into(ax, graphs.radial_tree(m, gene_score=gene), "4,4")
        ax.set_title(gene, fontsize=6.2, pad=1, style="italic")
        if i == 0:
            letters.append((G[1, 1], "D"))
    gene_score_colorbar(fig, gD[2, :])
    h = [plt.Line2D([], [], marker="s", ls="", ms=4, mfc=TCOL[t], mec="none") for t in TREAT]
    h += [plt.Line2D([], [], marker="o", ls="", ms=3, mfc=pcol[p], mec="none") for p in patients]
    fig.legend(h, TREAT + patients, loc="lower left", ncol=len(h), frameon=False, fontsize=5.2,
               bbox_to_anchor=(0.03, -0.01), handletextpad=0.1, columnspacing=0.6)
    for spec, letter in letters:
        bb = spec.get_position(fig)
        fig.text(max(bb.x0 - 0.04, 0.002), bb.y1 + 0.004, letter, fontsize=10, fontweight="bold", va="bottom")
    fc.save(fig, sm.output.fig6_pdf, sm.output.fig6_png, dpi=400)
    plt.close(fig)
    S = condition_shares(m, 2)
    return dict(panel_a=panel_a, technical=list(TECHNICAL), names=NAMES,
                condition_shares_L2={f"{p} {t}": v for (p, t), v in S.round(4).to_dict("index").items()},
                progeny_ora=scores)


def effective_factors(m):
    """Per-cell effective number of layer-0 factors, by treatment within each patient."""
    scd.tl.set_cell_entropies(m)
    obs = m.adata.obs
    col = [c for c in obs.columns if c.endswith("_effective_n_factors")][0]
    by = obs.groupby(["patient_id", "treatment_phase"], observed=True)[col].median().unstack()
    return dict(column=col, median_by_patient=by.round(3).to_dict("index"),
                patients_higher_post=int((by[TREAT[1]] > by[TREAT[0]]).sum()),
                n_patients=int(by.dropna().shape[0]))


a = figures_hgsoc.data(sm.input.data, TREAT)
pcol = figures_hgsoc.patient_colors(list(a.obs["patient_id"].cat.categories))
ref = figures_hgsoc.load(fc.model_dir(sm.input.batch), a, "batch", pcol, TREAT)
dec = figures_hgsoc.load(fc.model_dir(sm.input.decomposed), a, "decomposed", pcol, TREAT)
m6 = ref if cfg["fig6_model"] == "batch" else dec
m6_token = sm.input.batch if cfg["fig6_model"] == "batch" else sm.input.decomposed
fc.check_factors(m6, list(TECHNICAL) + list(NAMES) + list(pk["name_source"]), f"hgsoc/{cfg['fig6_model']}")
fc.check_genes(m6, GENES, f"hgsoc/{cfg['fig6_model']} gene_trees")
emb = embeddings(a)
n5 = dict(layer_sizes=dict(ref=[len(f) for f in ref.factor_lists], dec=[len(f) for f in dec.factor_lists]))
n5["patients_per_cluster"], pf = fig5(ref, dec, a, pcol, emb)
n5["patient_specific_factors"] = dict(n=int(len(pf)), patients=sorted(pf["patient"].unique().tolist()),
                                      min_ratio=float(pf["ratio"].min()),
                                      rows=pf.round(3).to_dict("records"))
n6 = dict(fig6_model={"batch": "ref", "decomposed": "dec-top2"}[cfg["fig6_model"]], fig6=fig6(m6, a, pcol))
enr = pd.read_csv(sm.input.enrichment, index_col=0)
names_table(m6, enr, sm.output.table)
n5["effective_factors"] = {name: effective_factors(m) for name, m in (("ref", ref), ("dec", dec))}
g = scd.pl.make_graph(m6, wedged="treatment_phase", show_signatures=True, top_genes=int(cfg["tree_top_genes"]),
                      n_cells_label=True)
graphs.render_pdf(g, sm.output.tree)
tcfg = sm.params.treatment
_, s_dec = figures_hgsoc.within_patient_enrichment(dec, 0, TREAT, int(cfg["min_phase"]), int(tcfg["min_cells"]),
                                                   float(tcfg["log2_fc"]), float(tcfg["use_share"]))
enriched = {**{f: TREAT[1] for f in figures_hgsoc.recurrent(s_dec, "up")},
            **{f: TREAT[0] for f in figures_hgsoc.recurrent(s_dec, "down")}}
print("decomposition, L0 factors enriched by treatment phase:", enriched)
fc.write_json(supp_programmes(dec, pf["factor"], pcol, enriched), sm.output.programmes_numbers)
fc.write_json(n5, sm.output.fig5_numbers)
fc.write_json(n6, sm.output.fig6_numbers)
fc.write_json(graphs.tree_numbers(m6, model=os.path.realpath(fc.model_dir(m6_token))), sm.output.tree_numbers)
print("wrote", sm.output.fig5_pdf, sm.output.fig6_pdf, sm.output.tree, sm.output.table)
