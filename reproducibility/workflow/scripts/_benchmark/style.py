"""The visual language of the paper's figures: one typeface and size, method colours, box plots with their points.

Every figure script calls ``apply()`` before drawing. Conventions: DejaVu Sans at
6.5 pt, 0.5 pt lines, bold 10 pt panel letters; one colour per method across all figures; every box plot shows its
values as dots under the box, with the fill at 0.45 opacity; factor scores in Spectral_r, gene scores in viridis.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RC = {"font.family": "DejaVu Sans", "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
      "ytick.labelsize": 6, "axes.titlesize": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
      "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42,
      "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.5}

# One colour per method, in every figure (matplotlib's tab10).
METHOD_COLORS = {"scDEF": "#2ca02c", "scDEF light": "#98df8a", "scDEF_decomposed": "#98df8a", "scDEF_un": "#c7e9c0",
                 "PCA": "#e377c2", "Leiden": "#e377c2", "NMF": "#1f77b4", "scHPF": "#9467bd", "fscLVM": "#17becf",
                 "f-scLVM": "#17becf", "nSBM": "#7f7f7f", "scVI": "#ff7f0e", "Harmony": "#d62728",
                 "Leiden, Harmony": "#d62728", "Scanorama": "#8c564b", "chance": "0.55"}
METHOD_LABELS = {"scDEF_decomposed": "scDEF (decomposed)", "scDEF_un": "scDEF (no batch)", "fscLVM": "f-scLVM"}
BATCH_COLORS = ["#3b6fb6", "#e08a2c"]
FACTOR_CMAP = "Spectral_r"
GENE_CMAP = "viridis"
# One axis label for the precision of the top 40 genes of a factor across the paper
PRECISION_LABEL = "Precision (top 40 genes)"


def apply():
    plt.rcParams.update(RC)


def box(ax, values, pos, color, width=0.6, hatch=None, seed=None, max_dots=None):
    """A box plot of the values with every value drawn as a dot under the box (no outlier markers).
    With ``max_dots``, the box is still drawn from every value but only a random sample of that many is drawn as dots."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if not len(v):
        return
    bp = dict(facecolor=matplotlib.colors.to_rgba(color, 0.45) if hatch is None else "none", edgecolor=color,
              lw=0.7, hatch=hatch)
    rng = np.random.default_rng(len(v) * 7919 + int(round(pos * 1000)) if seed is None else seed)
    d = v if max_dots is None or len(v) <= max_dots else rng.choice(v, max_dots, replace=False)
    jit = rng.uniform(-0.28, 0.28, len(d)) * width
    ax.scatter(pos + jit, d, s=2.5, lw=0, color=color, alpha=0.9, zorder=1)
    ax.boxplot(v, positions=[pos], widths=width, patch_artist=True, manage_ticks=False, showfliers=False,
               boxprops=bp, medianprops=dict(color=color, lw=0.8), whiskerprops=dict(color=color, lw=0.7),
               capprops=dict(color=color, lw=0.7), zorder=2)


def letter(fig, ax, s, dx=0.06):
    """A bold panel letter at the top left of the axes."""
    fig.text(ax.get_position().x0 - dx, ax.get_position().y1 + 0.03, s, fontsize=10, fontweight="bold",
             va="bottom")


def save(fig, path_without_extension, dpi=300, formats=("pdf", "png")):
    for ext in formats:
        fig.savefig(f"{path_without_extension}.{ext}", dpi=dpi)
