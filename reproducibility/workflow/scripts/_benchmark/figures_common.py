"""Shared pieces of the real-data figures: rcParams, colours, model loading for figure rules, and the checks of the
choices in config/picks.yaml.

The real-data figures of the paper were drawn with two sets of rcParams. ``RC_BATCH`` is the set of the batch-figure
family (Figure 5 and the scripts that shared its style: the 3k, two-donor, interferon, planaria, HGSOC and Visium
figures); ``_benchmark.style.RC`` is the set of the factor-evaluation family (programme, healthy-tumour figures). The
3k main figure used both, the second over the first. They are kept apart so that each figure renders as in the paper.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import style  # noqa: E402

# The rcParams of the batch-figure family (no font family, spines kept).
RC_BATCH = {"font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6,
            "ytick.labelsize": 6, "legend.fontsize": 5.8, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
            "ytick.major.width": 0.5, "pdf.fonttype": 42}
INK, MUTED = "#222222", "#6b6b6b"
BATCH_COLORS = style.BATCH_COLORS


def batch_order(batches):
    """The batches in the order of the figures: the control condition first, so that it is blue and the stimulated
    one orange; the others
    alphabetical. The prepared data keep their alphabetical order ("IFN-β" before "control"), which the fits read."""
    return sorted(map(str, set(batches)), key=lambda b: (b != "control", b))


def batch_colors(batches):
    """The colour of each batch, by name, in the order of ``batch_order``."""
    return dict(zip(batch_order(batches), BATCH_COLORS))


SHAPE_COLOR = {"branch_split": "#b0532a", "overlaid": "#b0532a", "branch_skewed": "#2f6f9e"}
# How the three fits are named in every figure, matching the manuscript and the package.
FIT = {"nobatch": "without batch annotations", "ref": "with batch annotations", "dec": "decomposed"}


def apply_batch_style():
    plt.rcParams.update(RC_BATCH)


def apply_evals_style():
    style.apply()


def palette(cats):
    """tab20 colours in the order of the categories (cell types)."""
    cmap = plt.get_cmap("tab20")
    return {c: cmap(i % 20) for i, c in enumerate(cats)}


# The PBMC cell types of the figures that also show batches (Figure 4 and the two-donor and interferon supplementary
# figures), by lineage, in hue families without the blue and orange of the batches: monocytes green, dendritic cells olive, B cells
# purple, CD4 T cells pink, CD8 T and NK cells brown, megakaryocytes and erythrocytes grey.
PBMC_TYPE_COLORS = {
    "CD14 Mono": "#2ca02c", "CD14+ monocyte": "#2ca02c", "CD16 Mono": "#98df8a", "CD16+ monocyte": "#98df8a",
    "DC": "#bcbd22", "Dendritic cell": "#bcbd22", "pDC": "#dbdb8d", "Plasmacytoid dendritic cell": "#dbdb8d",
    "B": "#9467bd", "B cell": "#9467bd", "B Activated": "#c5b0d5",
    "CD4 Naive T": "#e377c2", "CD4+ T cell": "#e377c2", "CD4 Memory T": "#f7b6d2", "T activated": "#d62728",
    "CD8 T": "#8c564b", "Cytotoxic T cell": "#8c564b", "NK": "#c49c94", "Natural killer cell": "#c49c94",
    "Mk": "#7f7f7f", "Megakaryocyte": "#7f7f7f", "Eryth": "#c7c7c7",
}


def batch_figure_palette(cats):
    """Cell type colours next to batch colours: ``PBMC_TYPE_COLORS`` by name, the other categories in the tab20
    colours that are neither blue nor orange nor cyan, in the order of the categories."""
    spare = [c for i, c in enumerate(plt.get_cmap("tab20").colors) if i not in (0, 1, 2, 3, 18, 19)]
    out, k = {}, 0
    for c in cats:
        if str(c) in PBMC_TYPE_COLORS:
            out[c] = PBMC_TYPE_COLORS[str(c)]
        else:
            out[c] = spare[k % len(spare)]; k += 1
    return out


def l0_weights(m):
    """Posterior mean layer-0 gene weights of the kept factors."""
    W = np.asarray(m.pmeans["L0W"])
    if W.shape[0] != len(m.factor_names[0]):
        W = W[np.asarray(m.factor_lists[0])]
    return W


def umap_point_size(ax, n):
    """scanpy's default point size, 120000 / n points^2 on its 4-inch panel, scaled to the area of this panel."""
    pos = ax.get_position()
    side = min(pos.width * ax.figure.get_figwidth(), pos.height * ax.figure.get_figheight())
    return 120000.0 / max(n, 1) * (side / 4.0) ** 2


def umap(ax, xy, colors, order=None, title=None, fontsize=6.5):
    """A UMAP in the preprint's style, that of sc.pl.umap with frameon=False: no frame, ticks or axis labels, opaque points of scanpy's
    size for this panel, cells in a fixed random order. ``colors`` holds one colour per cell, in the order of ``xy``."""
    xy = np.asarray(xy)
    order = np.random.default_rng(0).permutation(len(xy)) if order is None else np.asarray(order)
    c = np.asarray(colors, dtype=object)[order]
    ax.scatter(xy[order, 0], xy[order, 1], s=umap_point_size(ax, len(xy)), lw=0, rasterized=True, c=list(c))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fontsize, pad=2)


def scatter(ax, xy, values, colors, title=None):
    """An embedding coloured by a categorical value (``umap``)."""
    umap(ax, xy, [colors[v] for v in values], title=title)


def model_dir(token):
    """The model directory next to a kept model's token (results/fits/<data>/<kind>/best/fits.json)."""
    return os.path.join(os.path.dirname(token), "model")


def load(token, prepared, kind, adata=None):
    """A kept model with the prepared data (``_benchmark.models.load``)."""
    from . import models
    return models.load(model_dir(token), adata if adata is not None else prepared, kind)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def save(fig, pdf, png=None, dpi=300, **kw):
    """Save a figure to the declared outputs (PDF, and PNG when declared)."""
    for p in (pdf, png):
        if p:
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
            fig.savefig(p, dpi=dpi, **kw)


# ----------------------------------------------------------------------------- picks


class PickError(ValueError):
    pass


def _fail(what, missing, have):
    raise PickError(
        f"config/picks.yaml: {what} names {missing}, which the model does not have (it has {have}). The picks are "
        "tied to the paper's models (reuse mode); a refitted model has other factors, so they must be picked again.")


def check_factors(m, names, what):
    have = [str(f) for fs in m.factor_names for f in fs]
    missing = [str(n) for n in names if str(n) not in set(have)]
    if missing:
        _fail(what, missing, have)


def check_genes(m, genes, what):
    have = set(map(str, m.adata.var_names))
    missing = [g for g in genes if g not in have]
    if missing:
        raise PickError(f"config: {what} names genes that are not among the model's genes: {missing}")


def check_labels(values, labels, what):
    have = set(map(str, values))
    missing = [x for x in labels if x not in have]
    if missing:
        raise PickError(f"config/picks.yaml: {what} names labels that are not in the data: {missing}")


def log_to(path):
    """Send stdout and stderr of a rule's script to its log."""
    import sys
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sys.stderr = sys.stdout = open(path, "w")
