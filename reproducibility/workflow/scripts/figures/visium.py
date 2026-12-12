"""Figure 8 (fig7_visium): the scDEF hierarchy of a Visium breast cancer section as a network of gene signatures,
with each factor's spatial autocorrelation and the neighborhood enrichment between layer-0 factors, and the spatial
maps of one layer.

Moran's I and the neighborhood enrichment are computed as squidpy defines them (nearest spots, row-normalized weights;
z-scores against label permutations). The regions of interest of the original study (placed by the marker gene it
mapped for each, read from the full count matrix) are computed for the numbers only. Also writes the network on its own
and the spatial maps of every factor of some layers (not in the paper).
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import re  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

import scdef as scd  # noqa: E402
from _benchmark import models  # noqa: E402

cfg, pk = sm.params.cfg, sm.params.picks
ROI = cfg["roi"]
ROI_MARKERS = dict(ROI["markers"])
NETWORK_TOP_LAYER = int(pk["network_top_layer"])
NETWORK_STRETCH = float(pk["network_stretch"])
fc.apply_batch_style()


def load():
    m = models.load(fc.model_dir(sm.input.fitted), sm.input.data, "nobatch")
    scd.tl.set_confident_signatures(m)
    return m


def spot_graph(xy, k):
    """Symmetric adjacency of each spot with its k nearest spots (the Visium hexagonal neighbors)."""
    idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(len(xy)), k)
    A = sparse.coo_matrix((np.ones(rows.size), (rows, idx.ravel())), shape=(len(xy), len(xy))).tocsr()
    return ((A + A.T) > 0).astype(float)


def morans_i(A, x):
    """Moran's I with row-normalized weights."""
    W = sparse.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
    z = x - x.mean()
    return float(len(x) / W.sum() * (z @ (W @ z)) / (z @ z))


def factor_morans_i(m, A):
    out = {}
    for k, layer in enumerate(m.layer_names):
        P = np.asarray(m.adata.obsm[f"X_{layer}_probs"])
        for j, f in enumerate(m.factor_names[k]):
            if P[:, j].std() > 0:
                out[f] = morans_i(A, P[:, j])
    return out


def nhood_enrichment(A, labels, n_perms, seed=0):
    """z-score of the number of neighboring spot pairs between each two labels, against permuted labels."""
    cats = sorted(set(labels), key=lambda s: int(s.split("_")[-1]))
    code = pd.Categorical(labels, categories=cats).codes
    r, c = sparse.triu(A, k=1).nonzero()

    def counts(cd):
        M = np.zeros((len(cats), len(cats)))
        np.add.at(M, (cd[r], cd[c]), 1)
        return M + M.T - np.diag(np.diag(M))

    obs = counts(code)
    rng = np.random.default_rng(seed)
    perm = np.stack([counts(rng.permutation(code)) for _ in range(n_perms)])
    z = (obs - perm.mean(0)) / np.maximum(perm.std(0), 1e-12)
    return pd.DataFrame(z, index=cats, columns=cats)


def pair_shares(z):
    """The edge value of each pair of layer-0 factors, the same in both orders: each factor's z-scores with the other
    factors (its own, on the diagonal, left out) shifted to a minimum of zero and divided by their sum, and the two
    fractions of a pair averaged, such that an edge does not depend on the factor numbering."""
    Z = np.asarray(z.to_numpy(), dtype=float)
    S = np.where(np.eye(len(Z), dtype=bool), np.nan, Z)
    S = S - np.nanmin(S, axis=1, keepdims=True)
    S = np.nan_to_num(S / np.nansum(S, axis=1, keepdims=True))
    return (S + S.T) / 2


# Moran's I: darker for higher autocorrelation: the observed range, 0.5 to 1, over
# the light half of Purples, such that the black node labels stay readable; no z-score, since Moran's I has an absolute
# scale (0, no autocorrelation)
MORAN_CMAP = "Purples_light_half"
MORAN_RANGE = (0.5, 1.0)
if MORAN_CMAP not in matplotlib.colormaps:
    matplotlib.colormaps.register(matplotlib.colors.ListedColormap(
        matplotlib.colormaps["Purples"](np.linspace(0.0, 0.5, 256)), name=MORAN_CMAP))


def moran_fill(moran):
    """Moran's I rescaled from MORAN_RANGE to 0-1, the values make_graph passes to the color map."""
    lo, hi = MORAN_RANGE
    return {f: float(np.clip((v - lo) / (hi - lo), 0, 1)) for f, v in moran.items()}


def network(m, moran, z, top_layer=NETWORK_TOP_LAYER):
    """The hierarchy up to ``top_layer``, every node filled by its Moran's I, and violet edges between layer-0 factors
    whose spots neighbor each other more than chance (as in the spatial notebook)."""
    keep = {f"L{k}" for k in range(top_layer + 1)}
    hier = {f: c for f, c in scd.tl.get_hierarchy(m, simplified=False).items() if f.split("_")[0] in keep}
    # min_fontsize 6.5 (default 5) for legibility; from 7 the nodes widen until they touch and neato draws
    # every edge straight, through the nodes
    g = scd.pl.make_graph(m, hierarchy=hier, show_signatures=True,
                          top_genes=[int(cfg["network_top_genes"])] * m.n_layers, show_label=True, color_edges=False,
                          filled=moran_fill(moran), shell=True, node_size_min=0.5, r=5, r_decay=0.55, gene_cmap=MORAN_CMAP,
                          min_fontsize=6.5)
    n = pair_shares(z)
    names = list(z.index)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            g.edge(names[i], names[j], penwidth=str((10 * n[i, j]) ** 4), color="violet")
    g.attr(outputorder="edgesfirst", splines="true")
    pin = re.compile(r'pos="?(-?[0-9.eE+-]+),(-?[0-9.eE+-]+)!"?')
    g.body = [pin.sub(lambda mm: f'pos="{float(mm.group(1)) * NETWORK_STRETCH},{mm.group(2)}!"', l) for l in g.body]
    return g


def roi_labels(m, A):
    """The region of each spot (empty when none), and the smoothed marker z-scores. Markers are read from the full
    count matrix, since not all of them are among the genes the model was fitted on."""
    import scanpy as sc
    raw = sc.read_visium(sm.input.raw, count_file=sm.params.count_file)
    raw.var_names_make_unique()
    raw = raw[m.adata.obs_names]
    lib = np.asarray(raw.X.sum(1)).ravel()
    X = raw[:, list(ROI_MARKERS.values())].X
    X = np.asarray(X.todense() if sparse.issparse(X) else X, dtype=float)
    E = np.log1p(X / lib[:, None] * 1e4)
    W = A + sparse.eye(A.shape[0])
    W = sparse.diags(1.0 / np.asarray(W.sum(1)).ravel()) @ W
    for _ in range(int(ROI["hops"])):
        E = W @ E
    Z = (E - E.mean(0)) / E.std(0)
    names = np.array(list(ROI_MARKERS))
    lab = names[np.argmax(Z, 1)].astype(object)
    lab[Z.max(1) < float(ROI["min_z"])] = ""
    return lab, Z


def roi_pieces(A, mask, min_spots=int(ROI["min_spots"])):
    """Connected pieces (on the spot graph) of a region, largest first, keeping those of at least min_spots."""
    from scipy.sparse.csgraph import connected_components
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    n, comp = connected_components(A[idx][:, idx], directed=False)
    pieces = [idx[comp == c] for c in range(n)]
    return sorted([p for p in pieces if len(p) >= min_spots], key=len, reverse=True)


def roi_factors(m, lab):
    """For each region and layer, the factors with the largest mean normalized weight in its spots, and that weight."""
    out = {}
    for r in ROI_MARKERS:
        sel = lab == r
        out[r] = dict(n_spots=int(sel.sum()))
        for k, layer in enumerate(m.layer_names[:-1]):
            P = np.asarray(m.adata.obsm[f"X_{layer}_probs"])
            mean = P[sel].mean(0) if sel.any() else np.zeros(P.shape[1])
            order = np.argsort(mean)[::-1][:3]
            out[r][layer] = [(m.factor_names[k][j], round(float(mean[j]), 3)) for j in order]
    return out


def he_image(m):
    lib = list(m.adata.uns["spatial"])[0]
    sp = m.adata.uns["spatial"][lib]
    return sp["images"]["hires"], sp["scalefactors"]["tissue_hires_scalef"]


def spot_xy(m):
    """Spot centers in hires-image pixels (y increases downward, as in the image)."""
    _, sf = he_image(m)
    return np.asarray(m.adata.obsm["spatial"]) * sf


def spot_size(ax, m, scale=1.15):
    """Marker area (points^2) at which the spots tile ``ax`` (call after the limits are set)."""
    xy = spot_xy(m)
    d = np.median(NearestNeighbors(n_neighbors=2).fit(xy).kneighbors(xy)[0][:, 1])
    x0, x1 = ax.get_xlim()
    width_pt = ax.get_window_extent().width * 72 / ax.figure.dpi
    return float((scale * d * width_pt / abs(x1 - x0)) ** 2)


def frame(ax, m, pad=20):
    xy = spot_xy(m)
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].max() + pad, xy[:, 1].min() - pad)
    ax.set_aspect("equal")
    ax.axis("off")


def spatial_map(ax, m, values, title, note=None, cmap=scd.pl.FACTOR_CMAP, vmax=None, s=None, fontsize=6):
    """Spots colored by ``values`` (factor scores: the package's factor colormap)."""
    xy = spot_xy(m)
    frame(ax, m)
    ax.scatter(xy[:, 0], xy[:, 1], c=values, s=s or spot_size(ax, m), cmap=cmap, vmin=0,
               vmax=vmax or np.quantile(values, 0.99), lw=0, rasterized=True)
    frame(ax, m)
    ax.set_title(title, fontsize=fontsize, pad=1.5, linespacing=1.1)
    if note:
        ax.text(0.98, 0.02, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=fontsize - 1,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def layer_maps(m, k, moran, path, cols=4):
    """Spatial maps of every factor of layer ``k`` (supplement, not in the paper)."""
    sig = m.get_signatures_dict(top_genes=3)
    names = list(m.factor_names[k])
    P = np.asarray(m.adata.obsm[f"X_{m.layer_names[k]}_probs"])
    rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(7.2, 1.95 * rows))
    axs = np.atleast_1d(axs).ravel()
    for j, f in enumerate(names):
        spatial_map(axs[j], m, P[:, j], f"{f}\n{' '.join(sig[f][:3])}", note=f"I = {moran.get(f, np.nan):.2f}")
    for ax in axs[len(names):]:
        ax.axis("off")
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def figure(m, k_maps):
    """(A) the spatial maps of the layer-``k_maps`` factors on one color scale, without annotations; (B) the network
    of layers 0 to NETWORK_TOP_LAYER with Moran's I and neighborhood enrichment."""
    plt.rcParams.update({"pdf.fonttype": 42})
    net = plt.imread(sm.output.network_png)
    names = list(m.factor_names[k_maps])
    P = np.asarray(m.adata.obsm[f"X_{m.layer_names[k_maps]}_probs"])
    vmax = float(np.quantile(P, 0.995))
    h_maps, w_net = 1.62, 7.2
    h_net = w_net * net.shape[0] / net.shape[1]
    fig = plt.figure(figsize=(7.2, h_maps + h_net + 0.25))
    G = GridSpec(2, 1, figure=fig, height_ratios=[h_maps, h_net], hspace=0.04, left=0.005, right=0.995,
                 top=1 - 0.2 / (h_maps + h_net + 0.25), bottom=0.005)
    gA = G[0].subgridspec(1, len(names) + 1, width_ratios=[1] * len(names) + [0.3], wspace=0.06)
    sig = m.get_signatures_dict(top_genes=2)
    axs = []
    for j, f in enumerate(names):
        ax = fig.add_subplot(gA[j]); axs.append(ax)
        spatial_map(ax, m, P[:, j], f"{f}  {' '.join(sig[f][:2])}", vmax=vmax, fontsize=6)
    axR = axs[0]
    cax = fig.add_subplot(gA[-1])
    pos = cax.get_position(); cax.set_position([pos.x0 + 0.05 * pos.width, pos.y0 + 0.12 * pos.height,
                                                pos.width * 0.22, 0.72 * pos.height])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=scd.pl.FACTOR_CMAP), cax=cax)
    cb.set_label(f"fraction of L{k_maps} weight", fontsize=5.2, labelpad=2); cb.ax.tick_params(labelsize=5, length=1.5)
    axB = fig.add_subplot(G[1]); axB.imshow(net, interpolation="lanczos"); axB.axis("off")
    # legends in the upper-left corner, which the shell layout of the negative binomial fit leaves empty (the
    # lower-right corner contains L3_4)
    cax2 = axB.inset_axes([0.02, 0.955, 0.15, 0.016])
    cb2 = plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(*MORAN_RANGE), cmap=MORAN_CMAP), cax=cax2,
                       orientation="horizontal")
    cb2.ax.xaxis.set_label_position("top")
    cb2.set_label("node color: Moran's I of the factor", fontsize=5.4, labelpad=2)
    cb2.ax.tick_params(labelsize=5, length=1.5)
    axB.plot([0.02, 0.17], [0.875, 0.875], color="violet", lw=2, transform=axB.transAxes, clip_on=False)
    axB.text(0.095, 0.885, "edge: neighborhood enrichment\nbetween L0 factors", ha="center", va="bottom",
             fontsize=5.4, transform=axB.transAxes)
    for ax, letter in ((axR, "A"), (axB, "B")):
        bb = ax.get_position()
        fig.text(0.006, bb.y1 + (0.004 if ax is axR else -0.01), letter, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(sm.output.pdf, dpi=600)
    fig.savefig(sm.output.png, dpi=300)
    plt.close(fig)


m = load()
if NETWORK_TOP_LAYER >= m.n_layers:
    raise fc.PickError(f"config/picks.yaml: visium/nobatch network_top_layer {NETWORK_TOP_LAYER} is not a layer of the "
                       f"model ({m.n_layers} layers)")
A = spot_graph(np.asarray(m.adata.obsm["spatial"]), int(cfg["n_neighbours"]))
moran = factor_morans_i(m, A)
z = nhood_enrichment(A, m.adata.obs["L0"].astype(str).to_numpy(), int(cfg["n_perms"]))
g = network(m, moran, z)
g.format = "pdf"
g.render(sm.output.network_pdf[:-4], cleanup=True)
g.format = "png"
g.graph_attr.update(dpi="200")
g.render(sm.output.network_png[:-4], cleanup=True)
rois, _ = roi_labels(m, A)
for k, path in zip(cfg["layer_maps"], sm.output.layer_maps):
    layer_maps(m, int(k), moran, path)
figure(m, int(cfg["k_maps"]))
numbers = dict(rois=dict(markers=ROI_MARKERS, hops=int(ROI["hops"]), min_z=float(ROI["min_z"]),
                         min_spots=int(ROI["min_spots"]),
                         pieces={r: [len(p) for p in roi_pieces(A, rois == r)] for r in ROI_MARKERS},
                         factors=roi_factors(m, rois)),
               layer_sizes=[len(f) for f in m.factor_lists], morans_i={k_: round(v, 3) for k_, v in moran.items()},
               nhood_enrichment_L0=z.round(2).to_dict(),
               nhood_edge_share_L0=pd.DataFrame(pair_shares(z), index=z.index, columns=z.columns).round(4).to_dict(),
               signatures={f: list(v) for f, v in m.get_signatures_dict(top_genes=8).items()})
fc.write_json(numbers, sm.output.numbers)
print("wrote", sm.output.pdf)
