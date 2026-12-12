"""Pieces shared by the PBMC figures: the 3k model's annotation, the score heatmaps by layer and batch mixing within
cell types."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from sklearn.metrics import adjusted_rand_score

from .figures_common import INK, palette


def annotate_3k(m, types):
    """The 3k model's annotation as the figures draw it: cell types in a fixed order and colour, and the confident
    signatures (filtering clears them; graphs and scores need them)."""
    import scdef as scd
    obs = m.adata.obs
    obs["cell_type"] = obs["Cell types"].astype(str)
    obs["Cell types"] = pd.Categorical(obs["Cell types"].astype(str), categories=types)
    m.adata.uns["Cell types_colors"] = [plt.matplotlib.colors.to_hex(c) for c in palette(types).values()]
    scd.tl.set_confident_signatures(m)
    return m


def layer_title(m, k):
    """'Layer 1', or for iscDEF's named layers 'Layer 2 (markers)'."""
    name = m.layer_names[k]
    if getattr(m, "markers_layer", None) == k:
        return f"Layer {k} (markers)"
    return f"Layer {k}" if name == f"L{k}" else f"Layer {k} ({name})"


def shown_layers(m):
    return [k for k in range(m.n_layers) if len(m.factor_names[k]) > 1]


def score_blocks(fig, spec, m, mats, title, cmap, types, vmax=1.0):
    """One heatmap per layer: rows are the annotated types, columns that layer's factors ordered by the type they
    score highest for."""
    layers = shown_layers(m)
    widths = [len(m.factor_names[k]) for k in layers]
    g = GridSpecFromSubplotSpec(1, len(layers), subplot_spec=spec, width_ratios=widths, wspace=0.06)
    first = None
    for i, k in enumerate(layers):
        M = np.nan_to_num(mats[k])
        order = sorted(range(M.shape[1]), key=lambda j: (int(np.argmax(M[:, j])), -M[:, j].max()))
        ax = fig.add_subplot(g[i])
        im = ax.imshow(M[:, order], cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(order)), [m.factor_names[k][j] for j in order], rotation=90, fontsize=4.6)
        ax.set_yticks(range(len(types)), types if i == 0 else [], fontsize=5.6)
        ax.tick_params(length=0)
        marker = getattr(m, "markers_layer", None) == k
        ax.set_title(layer_title(m, k), fontsize=6.5, pad=2, color="#2e7d32" if marker else INK,
                     fontweight="bold" if marker else "normal")
        first = first or ax
    cb = fig.colorbar(im, ax=fig.axes[-len(layers):], fraction=0.02, pad=0.01)
    cb.ax.set_title(title, fontsize=5.4, pad=3, loc="left")
    cb.ax.tick_params(labelsize=5.2, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    return first


def placement(m, layers, min_cells, min_batch_cells=10):
    """Batch ARI of the layer assignments within each cell type with at least ``min_cells`` cells (and at least
    ``min_batch_cells`` in each batch)."""
    obs = m.adata.obs
    out = {}
    for c in sorted(obs["cell_type"].unique()):
        mk = (obs["cell_type"] == c).to_numpy()
        if mk.sum() < min_cells or obs.loc[mk, "batch"].value_counts().min() < min_batch_cells:
            continue
        out[c] = {l: float(adjusted_rand_score(obs.loc[mk, "batch"], obs.loc[mk, l].astype(str)))
                  for l in layers if l in obs and obs[l].nunique() > 1}
    return pd.DataFrame(out).T[list(layers)]
