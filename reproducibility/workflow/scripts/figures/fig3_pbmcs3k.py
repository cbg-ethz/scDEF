"""Figure 3 (fig3_pbmcs3k): the 3k PBMC programmes, their hierarchy and a path through a shared ancestor.

(A) layers 0 to show_layers - 1 of the kept model, nodes split by annotated cell type and sized by cells, labelled with
    the top genes of their signature, the path of (B, C) in black;
(B) the cells on the path (affinity >= min_affinity) ordered by their position along it: cell type, the factors' scores
    and the top signature genes of each factor not shown above it, smoothed and scaled to [0, 1] per row;
(C) position along the path against diffusion pseudotime for the cells of the two end labels.
The replication in other PBMC data sets is not drawn; its numbers are written to the numbers file: the matched
layer-0 programmes whose parents also match (rule factor_evals_replicate; replication.median_parents_match, with the
chance baseline replication.median_chance) and the programmes with a counterpart (replication.median_with_counterpart),
where the coarse layers of scDEF against the single level of the other methods mix resolution with replication.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import tempfile  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpecFromSubplotSpec  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import scdef as scd  # noqa: E402
from _benchmark import analyses_paths, figures_pbmc, graphs, style  # noqa: E402

cfg, main_cfg, pk = sm.params.cfg, sm.params.cfg["main"], sm.params.picks
TYPES = list(cfg["types"])
PATH = list(pk["path"])
SRC, TGT = pk["path_source"], pk["path_target"]
MIN_AFF = float(main_cfg["min_affinity"])

# the factor-evaluation style, then the batch-figure style over it (as the paper's script imported them)
style.apply()
fc.apply_batch_style()


def tree_panel(ax, m):
    """Layers 0 to show_layers - 1 drawn by the package: nodes split by the annotated types, labelled with the top
    genes of their signature, edges grey and the path in black. The layers above only repeat the factors below them
    under the root, so they are left out of the drawn hierarchy."""
    drop = {str(f) for i in range(int(main_cfg["show_layers"]), m.n_layers) for f in m.factor_names[i]}
    h = scd.tl.get_hierarchy(m, simplified=False, drop_factors=sorted(drop))
    g = scd.pl.make_graph(m, hierarchy=h, wedged="Cell types", show_signatures=True,
                          top_genes=int(main_cfg["tree_top_genes"]), color_edges=False, edge_color="#b0b0b0",
                          path=PATH, path_color="black", drop_factors=sorted(drop), min_fontsize=8, max_fontsize=9)
    g.attr(dpi="300", rankdir="TB", nodesep="0.03", ranksep="0.22")
    # a gap between the branches of the top drawn layer
    top = int(main_cfg["show_layers"]) - 1
    graphs.separate_branches(g, h, [str(f) for f in m.factor_names[top] if str(f) not in drop], margin="10")
    g.format = "png"
    with tempfile.TemporaryDirectory() as d:
        ax.imshow(plt.imread(g.render(os.path.join(d, "tree"), cleanup=True)))
    ax.axis("off")
    return dict(hierarchy={k: list(v) for k, v in h.items()})


def path_cells(m):
    key = "tp_fig"
    paths = scd.tl.build_transition_paths(m, sources=[PATH[0]], targets=[PATH[-1]], max_path_len=9, key_added=key)
    if not paths or list(paths[0]) != PATH:
        raise fc.PickError(f"config/picks.yaml: pbmcs3k/checked path {PATH} is not the model's shortest path "
                           f"between its ends ({paths[0] if paths else None})")
    scd.tl.score_paths(m, paths_key=key)
    return m.adata.obsm[f"{key}_affinities"][:, 0], m.adata.obsm[f"{key}_positions"][:, 0]


def smooth(v, w):
    s = pd.Series(v).rolling(w, center=True, min_periods=1).mean().to_numpy()
    lo, hi = np.nanmin(s), np.nanmax(s)
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


def heatmap_panel(fig, spec, m, aff, pos, tcol):
    on = aff >= MIN_AFF
    idx = np.where(on)[0][np.argsort(pos[on], kind="stable")]
    obs = m.adata.obs
    X = m.adata.layers["counts"] if "counts" in m.adata.layers else m.adata.X
    X = X[idx]
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    lib = X.sum(1, keepdims=True)
    L = np.log1p(X / np.maximum(lib, 1) * 1e4)
    var = list(map(str, m.adata.var_names))
    w = max(5, int(float(main_cfg["heatmap_window"]) * len(idx)))
    n_genes = int(main_cfg["heatmap_genes_per_factor"])
    shown, blocks = set(), []
    for f in PATH:
        k = int(f.split("_")[0][1:])
        j = list(m.factor_names[k]).index(f)
        z = np.asarray(m.pmeans[f"{m.layer_names[k]}z"])[:, np.asarray(m.factor_lists[k])][idx, j]
        genes = []
        for g in m.get_rankings(layer_idx=k)[j][:4]:
            g = str(g)
            if g not in shown:
                genes.append(g)
                shown.add(g)
            if len(genes) == n_genes:
                break
        blocks.append((f, smooth(z, w), [(g, smooth(L[:, var.index(g)], w)) for g in genes]))
    gsub = GridSpecFromSubplotSpec(1, 1, subplot_spec=spec)
    ax = fig.add_subplot(gsub[0])
    rows, labels, cmaps = [], [], []
    types = obs["cell_type"].astype(str).to_numpy()[idx]
    for f, zs, gl in blocks:
        rows.append(zs); labels.append(f); cmaps.append("Spectral_r")
        for g, gs in gl:
            rows.append(gs); labels.append(g); cmaps.append("viridis")
    for r, (v, cm) in enumerate(zip(rows, cmaps)):
        ax.imshow(v[None, :], aspect="auto", cmap=cm, vmin=0, vmax=1, interpolation="nearest",
                  extent=(0, len(idx), r + 0.5, r - 0.5))
    ax.set_xlim(0, len(idx))
    ax.imshow(np.array([[matplotlib.colors.to_rgb(tcol[t]) for t in types]]), aspect="auto",
              extent=(0, len(idx), -0.6, -1.5), interpolation="nearest")
    ax.set_ylim(len(rows) - 0.5, -1.5)
    ax.set_yticks([-1.05] + list(range(len(rows))))
    ax.set_yticklabels(["Cell type"] + labels, fontsize=5)
    for t, lab, cm in zip(ax.get_yticklabels()[1:], labels, cmaps):
        if cm == "viridis":
            t.set_fontstyle("italic")
        elif lab in PATH:
            t.set_fontweight("bold")
    ax.set_xticks([])
    ax.set_xlabel("Cells ordered by position along the path", labelpad=2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    y0 = 0
    for f, zs, gl in blocks[:-1]:
        y0 += 1 + len(gl)
        ax.axhline(y0 - 0.5, color="white", lw=0.8)
    for i, (cm, lab_) in enumerate((("Spectral_r", "Factor score"), ("viridis", "Expression"))):
        cax = ax.inset_axes([1.015, 0.55 - 0.5 * i, 0.012, 0.4])
        cb = plt.colorbar(matplotlib.cm.ScalarMappable(cmap=cm), cax=cax, ticks=[0, 1])
        cb.ax.tick_params(labelsize=5, length=1.5, width=0.4)
        cb.outline.set_linewidth(0.3)
        cb.set_label(lab_, fontsize=5, labelpad=1)
    return ax, dict(cells_on_path=int(on.sum()), genes={b[0]: [g for g, _ in b[2]] for b in blocks}, window=w)


def scatter_panel(ax, m, aff, pos, tcol):
    lab = m.adata.obs["cell_type"].astype(str).to_numpy()
    on = aff >= MIN_AFF
    s_on, t_on = on & (lab == SRC), on & (lab == TGT)
    both = s_on | t_on
    pt = analyses_paths.dpt(m, both, lab == SRC)
    rho = float(spearmanr(pos[both], pt).correlation)
    for t in (SRC, TGT):
        mk = (lab[both] == t)
        ax.scatter(pos[both][mk], pt[mk], s=2.5, lw=0, color=tcol[t], label=t, rasterized=True, alpha=0.8)
    ax.set_xlabel("Position along the path")
    ax.set_ylabel("Diffusion pseudotime")
    ax.set_xlim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", handletextpad=0.1, markerscale=2.5)
    return dict(n_source_on=int(s_on.sum()), n_target_on=int(t_on.sum()),
                median_pos_source=float(np.median(pos[s_on])), median_pos_target=float(np.median(pos[t_on])),
                spearman_dpt=rho)


def replication_numbers():
    rc = pd.read_csv(sm.input.components)
    share = rc.assign(ok=rc.best_overlap >= float(main_cfg["counterpart_overlap"])).groupby(
        ["method", "a", "b"]).ok.mean().reset_index()
    keys = ["scDEF L0", "scDEF L1", "scDEF L2", "NMF", "scHPF", "fscLVM", "Leiden on PCA"]
    med = {key: float(np.median(share[share.method == key].ok)) for key in keys}
    tr = pd.read_csv(sm.input.tree)
    nL1 = rc[rc.method == "scDEF L1"].groupby("a").component.nunique()
    t = tr.groupby(["a", "b"]).parents_match.mean().reset_index()
    t["chance"] = t.b.map(lambda b: 1 / nL1[b])
    return dict(median_with_counterpart=med, median_parents_match=float(t.parents_match.median()),
                median_chance=float(t.chance.median()), n_pairs=int(len(t)))


m = figures_pbmc.annotate_3k(fc.load(sm.input.fitted, sm.input.data, "nobatch"), TYPES)
fc.check_factors(m, PATH, "pbmcs3k/nobatch path")
fc.check_labels(m.adata.obs["cell_type"], [SRC, TGT], "pbmcs3k/nobatch path_source and path_target")
tcol = {t: matplotlib.colors.to_hex(c) for t, c in fc.palette(TYPES).items()}
numbers = {}
fig = plt.figure(figsize=(7.2, 6.3))
gs = fig.add_gridspec(3, 2, height_ratios=[2.75, 1.55, 1.55], width_ratios=[2.05, 1], hspace=0.36, wspace=0.34,
                      left=0.095, right=0.985, top=0.995, bottom=0.065)
ax_a = fig.add_subplot(gs[0, :])
numbers["tree"] = tree_panel(ax_a, m)
handles = [plt.Line2D([], [], marker="o", lw=0, ms=4, color=tcol[t], label=t) for t in TYPES]
fig.legend(handles=handles, loc="upper left", frameon=False, fontsize=5.6, handletextpad=0.1, ncol=9,
           bbox_to_anchor=(0.09, ax_a.get_position().y0 + 0.005), columnspacing=0.9)
aff, pos = path_cells(m)
# B and C span the two lower rows side by side
ax_b, numbers["heatmap"] = heatmap_panel(fig, gs[1:, 0], m, aff, pos, tcol)
ax_c = fig.add_subplot(gs[1:, 1])
numbers["path"] = scatter_panel(ax_c, m, aff, pos, tcol)
numbers["replication"] = replication_numbers()
for ax, s, x0 in ((ax_a, "A", 0.005), (ax_b, "B", 0.005), (ax_c, "C", None)):
    bb = ax.get_position()
    fig.text(bb.x0 - 0.085 if x0 is None else x0, bb.y1 + (0.0 if ax is ax_a else 0.012), s, fontsize=10,
             fontweight="bold", va="top" if ax is ax_a else "bottom")
fc.save(fig, sm.output.pdf, sm.output.png, dpi=300)
plt.close(fig)
fc.write_json(numbers, sm.output.numbers)
print("wrote", sm.output.pdf)
