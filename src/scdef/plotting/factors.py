"""Factor plotting functions for scDEF.

This module provides factor-related plotting functions for scDEF models.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import scanpy as sc
import copy
from scipy.cluster.hierarchy import ward, leaves_list
from scipy.spatial.distance import pdist
from scipy.stats import norm
from typing import (
    Optional,
    Sequence,
    Literal,
    Mapping,
    Dict,
    List,
    Tuple,
    Any,
    Union,
    TYPE_CHECKING,
)
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import pandas as pd
from ..utils import data_utils
from ._colors import FACTOR_CMAP, continuous_cmap

if TYPE_CHECKING:
    from scdef.models._scdef import scDEF


def obs_factor_dotplot(
    model: "scDEF",
    obs_key: str,
    layer_idx: int,
    cluster_rows: bool = True,
    cluster_cols: bool = True,
    figsize: Tuple[float, float] = (8, 2),
    s_min: int = 100,
    s_max: int = 500,
    titlesize: int = 12,
    labelsize: int = 12,
    legend_fontsize: int = 12,
    legend_titlesize: int = 12,
    cmap: str = FACTOR_CMAP,
    logged: bool = False,
    width_ratios: List[float] = [5, 1, 1],
    show_ylabel: bool = True,
    show: bool = True,
) -> Optional[Figure]:
    """Plot dotplot showing factor assignments for observations.

    Args:
        model: scDEF model instance
        obs_key: key in model.adata.obs to use for grouping
        layer_idx: layer index to plot
        cluster_rows: whether to cluster rows
        cluster_cols: whether to cluster columns
        figsize: figure size
        s_min: minimum circle size
        s_max: maximum circle size
        titlesize: title font size
        labelsize: label font size
        legend_fontsize: legend font size
        legend_titlesize: legend title font size
        cmap: colormap name
        logged: whether to log transform colors
        width_ratios: width ratios for subplots
        show_ylabel: whether to show y-axis label
        show: whether to show the plot

    Returns:
        Figure object if show is False, None otherwise
    """
    # For each obs, compute the average cell score on each factor among the cells that attach to that obs, use as color
    # And compute the fraction of cells in the obs that attach to each factor, use as circle size
    layer_name = model.layer_names[layer_idx]

    obs = model.adata.obs[obs_key].unique()
    n_obs = len(obs)
    n_factors = len(model.factor_lists[layer_idx])

    df_rows = []  # noqa: F841
    c = np.zeros((n_obs, n_factors))
    s = np.zeros((n_obs, n_factors))
    for i, obs_val in enumerate(obs):
        cells_from_obs = model.adata.obs.index[
            np.where(model.adata.obs[obs_key] == obs_val)[0]
        ]
        n_cells_obs = len(cells_from_obs)
        for factor in range(n_factors):
            factor_name = model.factor_names[layer_idx][factor]
            cells_attached = model.adata.obs.index[
                np.where(
                    model.adata.obs.loc[cells_from_obs][f"{layer_name}"] == factor_name
                )[0]
            ]
            if len(cells_attached) == 0:
                average_weight = 0  # np.nan
                fraction_attached = 0  # np.nan
            else:
                average_weight = np.mean(
                    model.adata.obs.loc[cells_from_obs][f"{factor_name}_score"]
                )
                fraction_attached = len(cells_attached) / n_cells_obs
            c[i, factor] = average_weight
            s[i, factor] = fraction_attached

    # arrays, such that the clustering below can reorder them (lists raised TypeError)
    ylabels = np.asarray(obs)
    xlabels = np.asarray(model.factor_names[layer_idx])

    if cluster_rows:
        Z = ward(pdist(s))
        hclust_index = leaves_list(Z)
        s = s[hclust_index]
        c = c[hclust_index]
        ylabels = ylabels[hclust_index]

    if cluster_cols:
        Z = ward(pdist(s.T))
        hclust_index = leaves_list(Z)
        s = s[:, hclust_index]
        c = c[:, hclust_index]
        xlabels = xlabels[hclust_index]

    x, y = np.meshgrid(np.arange(len(xlabels)), np.arange(len(ylabels)))

    fig, axes = plt.subplots(1, 3, figsize=figsize, width_ratios=width_ratios)
    plt.sca(axes[0])
    ax = plt.gca()
    s = s / np.max(s)
    s *= s_max
    s += s_max / s_min
    if logged:
        c = np.log(c)
    plt.scatter(x, y, c=c, s=s, cmap=cmap)

    ax.set(
        xticks=np.arange(n_factors),
        yticks=np.arange(n_obs),
        xticklabels=xlabels,
        yticklabels=ylabels,
    )
    ax.tick_params(axis="both", which="major", labelsize=labelsize)
    ax.set_xticks(np.arange(n_factors + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_obs + 1) - 0.5, minor=True)
    ax.grid(which="minor")

    if show_ylabel:
        ax.set_ylabel(obs_key, rotation=270, labelpad=20.0, fontsize=labelsize)
    plt.xlabel("Factor", fontsize=labelsize)
    plt.title(f"Layer {layer_idx}\n", fontsize=titlesize)

    # Make legend
    map_f_to_s = {"0": 5, "25": 7, "50": 9, "75": 11, "100": 13}
    plt.sca(axes[1])
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.get_xaxis().set_ticks([])
    ax.get_yaxis().set_ticks([])
    circles = [
        Line2D(
            [],
            [],
            color="white",
            marker="o",
            markersize=map_f_to_s[f],
            markerfacecolor="gray",
        )
        for f in map_f_to_s.keys()
    ]
    lg = plt.legend(  # noqa: F841
        circles[::-1],
        list(map_f_to_s.keys())[::-1],
        numpoints=1,
        loc=2,
        frameon=False,
        fontsize=legend_fontsize,
    )
    plt.title("Fraction of \ncells in group (%)", fontsize=legend_titlesize)

    plt.sca(axes[2])
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.get_xaxis().set_ticks([])
    ax.get_yaxis().set_ticks([])
    cb = plt.colorbar(ax=axes[0], cmap=cmap)
    cb.ax.set_title("Average\ncell score", fontsize=legend_titlesize)
    cb.ax.tick_params(labelsize=legend_fontsize)
    plt.grid("off")
    if show:
        plt.show()


def _hierarchical_row_order(data: np.ndarray) -> np.ndarray:
    """Return row indices that sort ``data`` by Ward hierarchical clustering."""
    n_rows = data.shape[0]
    if n_rows <= 1:
        return np.arange(n_rows, dtype=int)
    if np.allclose(data, data[0:1], rtol=0.0, atol=0.0, equal_nan=True):
        return np.arange(n_rows, dtype=int)
    Z = ward(pdist(data))
    return leaves_list(Z)


def _ordered_group_labels(
    group_labels: pd.Series,
    group_order: Optional[Sequence[str]],
    group_obs_key: str,
) -> List[str]:
    present_groups = group_labels.unique().tolist()
    if group_order is not None:
        ordered_groups = []
        for g in group_order:
            gs = str(g)
            if gs not in present_groups:
                raise ValueError(
                    f"group_order value {gs!r} not present in "
                    f"{group_obs_key} for the selected cells."
                )
            ordered_groups.append(gs)
        extra = [g for g in present_groups if g not in ordered_groups]
        return ordered_groups + extra
    if hasattr(group_labels, "cat"):
        ordered_groups = [
            str(c) for c in group_labels.cat.categories if str(c) in present_groups
        ]
        extra = [g for g in present_groups if g not in ordered_groups]
        return ordered_groups + extra
    return sorted(present_groups)


def _group_obs_colors(
    model: "scDEF",
    group_obs_key: str,
    ordered_groups: Sequence[str],
) -> Dict[str, Tuple[float, float, float]]:
    cat_to_color: Dict[str, Tuple[float, float, float]] = {}
    uns_colors_key = f"{group_obs_key}_colors"
    if uns_colors_key in model.adata.uns and hasattr(
        model.adata.obs[group_obs_key], "cat"
    ):
        categories = list(model.adata.obs[group_obs_key].cat.categories)
        colors = model.adata.uns[uns_colors_key]
        cat_to_color = {
            str(cat): mcolors.to_rgb(colors[i])
            for i, cat in enumerate(categories)
            if i < len(colors)
        }
    cmap_groups = plt.get_cmap("tab10", max(len(ordered_groups), 1))
    for i, grp in enumerate(ordered_groups):
        if grp not in cat_to_color:
            cat_to_color[grp] = cmap_groups(i)[:3]
    return cat_to_color


def _resolve_layer_factor_columns(
    model: "scDEF",
    layer_idx: int,
    n_columns: int,
    factors: Optional[Sequence[Union[str, int]]],
    sort_layer_factors: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return column indices and display labels for a layer matrix."""
    layer_names = list(model.factor_names[layer_idx])
    name_to_idx = {name: i for i, name in enumerate(layer_names)}

    if factors is not None:
        if len(factors) == 0:
            raise ValueError("factors must contain at least one factor.")
        col_indices: List[int] = []
        labels: List[str] = []
        for fac in factors:
            if isinstance(fac, int):
                idx = int(fac)
                if idx < 0 or idx >= len(layer_names):
                    raise IndexError(
                        f"Factor index {idx} out of bounds for layer {layer_idx} "
                        f"({len(layer_names)} factors)."
                    )
                col_indices.append(idx)
                labels.append(layer_names[idx])
            else:
                name = str(fac)
                if name not in name_to_idx:
                    raise ValueError(
                        f"Factor {name!r} not found in layer {layer_idx} "
                        f"({layer_names})."
                    )
                col_indices.append(name_to_idx[name])
                labels.append(name)
        return np.array(col_indices, dtype=int), np.array(labels, dtype=object)

    if sort_layer_factors:
        order = model.get_layer_factor_orders()[layer_idx]
    else:
        order = np.arange(n_columns, dtype=int)
    return order, np.array(layer_names, dtype=object)[order]


def _corrected_hierarchy_order(
    model: "scDEF",
    column_members: Sequence[Sequence[str]],
) -> np.ndarray:
    """Hierarchy plotting order for the columns of the batch-corrected matrix.

    ``model.get_layer_factor_orders()[0]`` ranks layer-0 *slots* grouped by
    parent. A merged column's members share a parent, so they are contiguous in
    that ranking and the group inherits their position: each column is ranked by
    its best-placed member. Columns whose members cannot be located keep their
    current position by falling back to a large rank.
    """
    slot_of_name = {str(name): i for i, name in enumerate(model.factor_names[0])}
    try:
        layer_order = np.asarray(model.get_layer_factor_orders()[0], dtype=int)
    except (AttributeError, IndexError, KeyError):
        return np.arange(len(column_members), dtype=int)
    rank_of_slot = {int(slot): pos for pos, slot in enumerate(layer_order)}

    fallback = len(rank_of_slot) + 1
    keys: List[Tuple[int, int]] = []
    for col, members in enumerate(column_members):
        ranks = [
            rank_of_slot.get(slot_of_name[str(name)], fallback)
            for name in members
            if str(name) in slot_of_name
        ]
        # Tie-break on the original column position so the sort stays stable.
        keys.append((min(ranks) if ranks else fallback, col))
    return np.array([col for _, col in sorted(keys)], dtype=int)


def _resolve_corrected_factor_columns(
    corrected_labels: Sequence[str],
    factors: Optional[Sequence[Union[str, int]]],
    model: Optional["scDEF"] = None,
    column_members: Optional[Sequence[Sequence[str]]] = None,
    sort_layer_factors: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Column indices and labels for the batch-corrected L0 matrix.

    Labels are the merged names produced by
    [`factor_batch_correction`][scdef.tl.factor_batch_correction] (e.g. ``"L0_7+L0_14"``),
    which do not exist in ``model.factor_names``; ``factors`` is matched against
    them directly. With ``sort_layer_factors`` and no explicit ``factors``,
    columns follow the hierarchy ordering via
    `_corrected_hierarchy_order`.
    """
    labels = [str(label) for label in corrected_labels]
    if factors is None:
        if sort_layer_factors and model is not None and column_members is not None:
            order = _corrected_hierarchy_order(model, column_members)
        else:
            order = np.arange(len(labels), dtype=int)
        return order, np.array(labels, dtype=object)[order]

    if len(factors) == 0:
        raise ValueError("factors must contain at least one factor.")
    label_to_idx = {label: i for i, label in enumerate(labels)}
    col_indices: List[int] = []
    out_labels: List[str] = []
    for fac in factors:
        if isinstance(fac, int):
            idx = int(fac)
            if idx < 0 or idx >= len(labels):
                raise IndexError(
                    f"Factor index {idx} out of bounds for the corrected layer-0 "
                    f"matrix ({len(labels)} columns)."
                )
        else:
            name = str(fac)
            if name not in label_to_idx:
                raise ValueError(
                    f"Factor {name!r} not found in the corrected layer-0 columns "
                    f"({labels}). Merged columns are named like 'L0_7+L0_14'."
                )
            idx = label_to_idx[name]
        col_indices.append(idx)
        out_labels.append(labels[idx])
    return np.array(col_indices, dtype=int), np.array(out_labels, dtype=object)


def _build_obs_cell_factor_panel(
    cell_matrix: np.ndarray,
    group_labels: pd.Series,
    ordered_groups: Sequence[str],
    cat_to_color: Mapping[str, Tuple[float, float, float]],
    cluster_cells: bool,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Return heatmap, group color strip, and row boundaries for one panel."""
    row_blocks: List[np.ndarray] = []
    group_track_colors: List[np.ndarray] = []
    group_boundaries: List[int] = []
    current_row = 0
    for grp in ordered_groups:
        grp_mask = (group_labels == grp).to_numpy()
        if not np.any(grp_mask):
            continue
        block = cell_matrix[grp_mask]
        if cluster_cells:
            block = block[_hierarchical_row_order(block)]
        row_blocks.append(block)
        n_rows_block = block.shape[0]
        group_track_colors.append(np.tile(cat_to_color[grp], (n_rows_block, 1)))
        current_row += n_rows_block
        group_boundaries.append(current_row)
    if len(row_blocks) == 0:
        raise ValueError("No cells left after grouping.")
    return (
        np.vstack(row_blocks),
        np.vstack(group_track_colors),
        group_boundaries,
    )


def obs_cell_factor_heatmap(
    model: "scDEF",
    subset_obs_key: str,
    subset_obs: Union[str, Sequence[str]],
    group_obs_key: str,
    layer_idx: int = 0,
    factors: Optional[Sequence[Union[str, int]]] = None,
    values: Literal["score", "prob"] = "score",
    cluster_cells: bool = True,
    sort_layer_factors: bool = True,
    merge_batch_technical: bool = False,
    group_order: Optional[Sequence[str]] = None,
    show_group_track: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    figwidth: float = 10.0,
    row_height: float = 0.004,
    group_track_width: float = 0.05,
    cmap: Union[str, mcolors.Colormap] = FACTOR_CMAP,
    norm: Optional[mcolors.Normalize] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    colorbar_label: Optional[str] = None,
    group_separator_linewidth: float = 1.0,
    group_separator_color: str = "white",
    group_separator_alpha: float = 0.9,
    xlabel: str = "Factors",
    factor_label_rotation: float = 90.0,
    factor_fontsize: int = 8,
    label_fontsize: int = 10,
    colorbar_label_fontsize: int = 9,
    colorbar_tick_fontsize: int = 8,
    show_annotations: bool = False,
    annotation_fontsize: int = 8,
    annotation_rotation: float = 45.0,
    save: Optional[str] = None,
    show: bool = True,
) -> Optional[Figure]:
    """Heatmap of per-cell factor scores or probabilities for one or more obs subsets.

    Restricts to cells matching ``subset_obs`` in ``subset_obs_key`` (for example
    one patient or coarse cell type), orders rows by ``group_obs_key`` (for example
    treatment or subtype), and within each group optionally sorts cells by Ward
    hierarchical clustering on the displayed factor vectors. Columns are factors
    from ``layer_idx``. By default columns follow the hierarchy graph
    (``model.get_layer_factor_orders()``); pass ``factors`` to select and order
    columns explicitly.

    When ``subset_obs`` contains multiple values, one heatmap panel is drawn per
    value as a vertical stack of subplots with a shared x-axis (factor columns).
    The ``group_obs_key`` color strip is drawn to the **left** of each heatmap.

    Requires ``model.annotate()`` (or equivalent) so layer scores and/or
    probabilities are stored in ``adata.obsm`` as ``X_<layer>`` and
    ``X_<layer>_probs``.

    Args:
        model: scDEF model instance.
        subset_obs_key: ``adata.obs`` column selecting the outer group (e.g. patient).
        subset_obs: Value or values of ``subset_obs_key`` to include.
        group_obs_key: ``adata.obs`` column defining row blocks (e.g. treatment).
        layer_idx: Layer whose factors form the heatmap columns.
        factors: Optional list of factor names (or indices within the layer) to
            plot. Columns appear in this order; overrides ``sort_layer_factors``.
        values: ``"score"`` for raw cell factor scores; ``"prob"`` for normalized
            probabilities from ``X_<layer>_probs``. With
            ``merge_batch_technical``, probabilities are instead re-derived by
            row-normalizing the *merged* matrix, so a merged column holds the
            probability mass of the whole group rather than of one batch half
            (identical to summing the members' probabilities when
            ``reduce="sum"``).
        cluster_cells: If True, hierarchically cluster cells within each
            ``group_obs_key`` block (Ward linkage on Euclidean distance).
        sort_layer_factors: If True and ``factors`` is None, order columns with
            ``model.get_layer_factor_orders()``. This applies with
            ``merge_batch_technical`` too: a merged column's members share a
            parent, so they are contiguous in the hierarchy ordering and the
            merged column simply takes their place.
        merge_batch_technical: If True, replace each group of batch-technical
            splits with one merged column via
            [`factor_batch_correction`][scdef.tl.factor_batch_correction], so the program
            reads as a single column firing across *both* batch blocks instead
            of two columns each firing in one. Merged columns are labeled
            ``"L0_7+L0_14"`` so the corrected split stays visible. Layer 0 only.
            ``factors`` may reference merged labels. With ``values="prob"``,
            probabilities are re-derived from the merged scores (see
            ``values``).
        group_order: Optional explicit order of ``group_obs_key`` categories;
            default uses categorical order when available, else sorted unique values.
        show_group_track: Draw a narrow color strip for ``group_obs_key`` to the
            left of each heatmap.
        figsize: Figure size ``(width, height)`` in inches. If None, inferred from
            ``figwidth``, ``row_height``, and the number of cells per panel.
        figwidth: Figure width in inches when ``figsize`` is None.
        row_height: Height in inches per cell row when ``figsize`` is None.
        group_track_width: Gridspec width ratio for the group strip (default matches
            the colorbar column width).
        cmap: Matplotlib colormap name or ``Colormap`` instance for the heatmap.
        norm: Optional normalization for the heatmap colormap (e.g.
            ``matplotlib.colors.Normalize``). If set, overrides ``vmin``/``vmax``.
        vmin: Optional lower bound for the color scale (ignored when ``norm`` is set).
        vmax: Optional upper bound for the color scale (ignored when ``norm`` is set).
        colorbar_label: Optional colorbar title; inferred from ``values`` if None.
        group_separator_linewidth: Line width of horizontal separators between
            ``group_obs_key`` blocks.
        group_separator_color: Color of subgroup separator lines.
        group_separator_alpha: Alpha of subgroup separator lines.
        xlabel: X-axis label.
        factor_label_rotation: Rotation of factor names on the x-axis.
        factor_fontsize: Font size for factor name tick labels.
        label_fontsize: Font size for the x-axis label.
        colorbar_label_fontsize: Font size for the colorbar title.
        colorbar_tick_fontsize: Font size for colorbar tick labels.
        show_annotations: If True, show ``factor_obs['annotation']`` labels on a
            secondary x-axis at the top of the first (top-row) heatmap panel
            (45° by default).
        annotation_fontsize: Font size for top annotation labels.
        annotation_rotation: Rotation of top annotation labels in degrees.
        save: If set, save the figure to this path (in addition to returning it when
            ``show=False``).
        show: Whether to call ``plt.show()`` and return ``None``. If ``False``, returns
            the ``Figure`` so it can be saved or further customized.

    Returns:
        ``Figure`` if ``show`` is ``False``, else ``None``.
    """
    if subset_obs_key not in model.adata.obs.columns:
        raise KeyError(f"{subset_obs_key} not found in adata.obs.")
    if group_obs_key not in model.adata.obs.columns:
        raise KeyError(f"{group_obs_key} not found in adata.obs.")
    if layer_idx < 0 or layer_idx >= model.n_layers:
        raise ValueError(f"layer_idx must be in [0, {model.n_layers - 1}].")
    if values not in ("score", "prob"):
        raise ValueError("values must be 'score' or 'prob'.")
    if group_separator_linewidth < 0:
        raise ValueError("group_separator_linewidth must be >= 0.")
    if merge_batch_technical and layer_idx != 0:
        raise ValueError(
            "merge_batch_technical only applies to layer_idx=0, where the "
            f"batch-technical splits live; got layer_idx={layer_idx}."
        )

    layer_name = model.layer_names[layer_idx]
    if values == "score":
        matrix_key = f"X_{layer_name}"
        default_cbar = "Cell factor score"
    else:
        matrix_key = f"X_{layer_name}_probs"
        default_cbar = "Cell factor probability"
    # When merging, probabilities are re-derived from the merged scores rather
    # than read from X_<layer>_probs, so only the score matrix is required.
    required_key = f"X_{layer_name}" if merge_batch_technical else matrix_key
    if required_key not in model.adata.obsm:
        raise KeyError(
            f"{required_key} not found in adata.obsm. "
            "Run model.annotate() (or model.normalize_cellscores() for probabilities) first."
        )

    if isinstance(subset_obs, str):
        subset_vals = [subset_obs]
    else:
        subset_vals = [str(v) for v in subset_obs]
    if len(subset_vals) == 0:
        raise ValueError("subset_obs must contain at least one value.")

    if merge_batch_technical:
        # Merged columns have no counterpart in model.factor_names, so the
        # normal layer-column resolution is bypassed and the corrected labels
        # are used directly. The representation is READ, never built here: run
        # scdef.tl.factor_batch_correction to (re)build it.
        from ..tools.factor import _batch_technical_l0_slots

        corrected_key = "X_L0_batch_corrected"
        cached_labels = model.adata.uns.get(f"{corrected_key}_factors")
        cached_merged_on = model.adata.uns.get(f"{corrected_key}_batch_technical")
        if (
            corrected_key not in model.adata.obsm
            or cached_labels is None
            or cached_merged_on is None
            or model.adata.uns.get(f"{corrected_key}_members") is None
        ):
            raise KeyError(
                f"No corrected factor representation in adata.obsm['{corrected_key}']. "
                "Run scdef.tl.factor_batch_correction(model) first."
            )
        # The stored matrix must reflect the *current* flags: flagging or
        # unflagging between plots would otherwise silently show the previous
        # merging. Report rather than silently rebuilding.
        currently_flagged = {
            str(model.factor_names[0][slot])
            for slot in _batch_technical_l0_slots(model)
        }
        if {str(name) for name in cached_merged_on} != currently_flagged or len(
            cached_labels
        ) != np.asarray(model.adata.obsm[corrected_key]).shape[1]:
            raise ValueError(
                f"adata.obsm['{corrected_key}'] is stale: it was built for a "
                f"different set of batch-technical factors than the model "
                "currently has. Re-run "
                "scdef.tl.factor_batch_correction(model)."
            )
        full_matrix = np.asarray(model.adata.obsm[corrected_key], dtype=float)
        if values == "prob":
            # Same normalization as scDEF.normalize_cellscores, applied *after*
            # merging: each merged column carries the probability mass of the
            # whole group. With reduce='sum' that is exactly the sum of its
            # members' probabilities; with reduce='max' the row is renormalized
            # over the retained peaks.
            den = np.clip(np.sum(full_matrix, axis=1, keepdims=True), 1e-12, None)
            full_matrix = full_matrix / den
        corrected_labels = [
            str(label) for label in model.adata.uns[f"{corrected_key}_factors"]
        ]
        column_members = [
            [str(name) for name in members]
            for members in model.adata.uns[f"{corrected_key}_members"]
        ]
        factor_order, factor_labels = _resolve_corrected_factor_columns(
            corrected_labels,
            factors,
            model=model,
            column_members=column_members,
            sort_layer_factors=sort_layer_factors,
        )
        full_matrix = full_matrix[:, factor_order]
    else:
        full_matrix = np.asarray(model.adata.obsm[matrix_key], dtype=float)
        factor_order, factor_labels = _resolve_layer_factor_columns(
            model,
            layer_idx,
            full_matrix.shape[1],
            factors,
            sort_layer_factors,
        )
        full_matrix = full_matrix[:, factor_order]
    n_cols = len(factor_labels)

    top_annotation_labels: Optional[List[str]] = None
    if show_annotations:
        from ..tools.factor import get_factor_annotations

        ann = get_factor_annotations(model, [str(f) for f in factor_labels])
        top_annotation_labels = [
            a if a is not None else str(f) for a, f in zip(ann, factor_labels)
        ]

    panels: List[Dict[str, Any]] = []
    obs_str = model.adata.obs[subset_obs_key].astype(str)
    for subset_val in subset_vals:
        subset_mask = obs_str == str(subset_val)
        if not np.any(subset_mask):
            raise ValueError(f"No cells found for {subset_obs_key}={subset_val!r}.")
        group_labels = model.adata.obs.loc[subset_mask, group_obs_key].astype(str)
        ordered_groups = _ordered_group_labels(group_labels, group_order, group_obs_key)
        cat_to_color = _group_obs_colors(model, group_obs_key, ordered_groups)
        heatmap, group_rgb, boundaries = _build_obs_cell_factor_panel(
            full_matrix[subset_mask],
            group_labels,
            ordered_groups,
            cat_to_color,
            cluster_cells,
        )
        panels.append(
            {
                "subset_val": str(subset_val),
                "heatmap": heatmap,
                "group_rgb": group_rgb,
                "boundaries": boundaries,
                "ordered_groups": ordered_groups,
                "present_groups": [
                    g for g in ordered_groups if bool((group_labels == g).any())
                ],
                "cat_to_color": cat_to_color,
                "n_rows": heatmap.shape[0],
            }
        )

    n_panels = len(panels)
    if figsize is None:
        total_rows = sum(p["n_rows"] for p in panels)
        panel_pad = 0.35 * n_panels
        fig_height = max(total_rows * row_height + panel_pad + 0.8, 2.0)
        figsize = (figwidth, fig_height)

    height_ratios = [max(p["n_rows"], 1) for p in panels]
    cbar_width = 0.05
    if show_group_track:
        width_ratios = [group_track_width, 1.0, cbar_width]
        n_gs_cols = 3
    else:
        width_ratios = [1.0, cbar_width]
        n_gs_cols = 2

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        n_panels,
        n_gs_cols,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        wspace=0.06,
        hspace=0.12 if n_panels > 1 else 0.0,
    )

    ax_hm_first = None
    im_ref = None
    for row_idx, panel in enumerate(panels):
        hm_col = 1 if show_group_track else 0
        cb_col = n_gs_cols - 1

        if ax_hm_first is None:
            ax_hm = fig.add_subplot(gs[row_idx, hm_col])
            ax_hm_first = ax_hm
        else:
            ax_hm = fig.add_subplot(gs[row_idx, hm_col], sharex=ax_hm_first)

        if show_group_track:
            ax_grp = fig.add_subplot(gs[row_idx, 0], sharey=ax_hm)

        imshow_kwargs: Dict[str, Any] = {
            "aspect": "auto",
            "cmap": cmap,
            "interpolation": "nearest",
            "origin": "upper",
        }
        if norm is not None:
            imshow_kwargs["norm"] = norm
        else:
            imshow_kwargs["vmin"] = vmin
            imshow_kwargs["vmax"] = vmax
        im_ref = ax_hm.imshow(panel["heatmap"], **imshow_kwargs)
        if show_group_track:
            ax_grp.imshow(
                panel["group_rgb"][:, np.newaxis, :],
                aspect="auto",
                interpolation="nearest",
                origin="upper",
            )
            ax_grp.set_xticks([])
            ax_grp.set_yticks([])
            # name each group beside its block of the track (as text: the y axis is
            # shared with the heatmap, whose ticks are cleared below)
            ends = [int(e) for e in panel["boundaries"]]
            starts = [0] + ends[:-1]
            to_track = mtransforms.blended_transform_factory(
                ax_grp.transAxes, ax_grp.transData
            )
            for grp, st, en in zip(panel["present_groups"], starts, ends):
                ax_grp.text(
                    -0.25,
                    (st + en) / 2.0 - 0.5,
                    str(grp),
                    transform=to_track,
                    ha="right",
                    va="center",
                    fontsize=label_fontsize,
                )
            for spine in ax_grp.spines.values():
                spine.set_visible(False)

        ax_hm.set_yticks([])
        if row_idx == 0 and show_annotations and top_annotation_labels is not None:
            secax = ax_hm.secondary_xaxis("top")
            secax.set_xticks(np.arange(n_cols))
            secax.set_xticklabels(
                top_annotation_labels,
                rotation=annotation_rotation,
                ha="left",
                fontsize=annotation_fontsize,
            )
            secax.tick_params(length=0)
            secax.set_xlabel("")
        if row_idx < n_panels - 1:
            ax_hm.set_xlabel("")
            plt.setp(ax_hm.get_xticklabels(), visible=False)
        else:
            ax_hm.set_xticks(np.arange(n_cols))
            ax_hm.set_xticklabels(
                factor_labels,
                rotation=factor_label_rotation,
                fontsize=factor_fontsize,
            )
            ax_hm.set_xlabel(xlabel, fontsize=label_fontsize)

        sep_kwargs = {
            "color": group_separator_color,
            "linewidth": group_separator_linewidth,
            "alpha": group_separator_alpha,
        }
        for boundary in panel["boundaries"][:-1]:
            ax_hm.axhline(boundary - 0.5, **sep_kwargs)
            if show_group_track:
                ax_grp.axhline(boundary - 0.5, **sep_kwargs)

    ax_cb = fig.add_subplot(gs[:, cb_col])
    cbar = fig.colorbar(im_ref, cax=ax_cb)
    cbar.set_label(colorbar_label or default_cbar, fontsize=colorbar_label_fontsize)
    cbar.ax.tick_params(labelsize=colorbar_tick_fontsize)

    if save is not None:
        fig.savefig(save, bbox_inches="tight")
    if show:
        plt.show()
        return None
    return fig


from .trajectory import multilevel_paga  # noqa: E402,F401


def layers_continuous_obs(
    model: "scDEF",
    obs_keys: Union[str, List[str]],
    obs_mats: Dict[str, Dict[int, np.ndarray]],
    sort_layer_factors: bool = True,
    orders: Optional[List[np.ndarray]] = None,
    layers: Optional[List[int]] = None,
    vmax: Optional[float] = None,
    vmin: Optional[float] = None,
    cb_title: str = "",
    cb_title_fontsize: int = 10,
    fontsize: int = 12,
    title_fontsize: int = 12,
    pad: float = 0.1,
    shrink: float = 0.7,
    figsize: Tuple[float, float] = (10, 4),
    xticks_rotation: float = 90.0,
    cmap: Optional[str] = None,
    show: bool = True,
    rasterized: bool = False,
    **kwargs: Any,
) -> None:
    """Plot continuous observation matrices across layers.

    Args:
        model: scDEF model instance
        obs_keys: observation keys to plot
        obs_mats: observation matrices dictionary
        sort_layer_factors: whether to sort factors by layer
        orders: custom factor orders
        layers: which layers to plot
        vmax: maximum value for colormap
        vmin: minimum value for colormap
        cb_title: colorbar title
        cb_title_fontsize: colorbar title font size
        fontsize: font size for labels
        title_fontsize: title font size
        pad: padding for colorbar
        shrink: shrink factor for colorbar
        figsize: figure size
        xticks_rotation: rotation angle for x-axis ticks
        cmap: colormap name
        show: whether to show the plot
        rasterized: whether to rasterize the plot
        **kwargs: additional plotting keyword arguments
    """
    if not isinstance(obs_keys, list):
        obs_keys = [obs_keys]

    if layers is None:
        layers = [i for i in range(0, model.n_layers) if len(model.factor_lists[i]) > 1]

    n_layers = len(layers)

    if sort_layer_factors:
        layer_factor_orders = model.get_layer_factor_orders()
    else:
        if orders is not None:
            layer_factor_orders = orders
        else:
            layer_factor_orders = [
                np.arange(len(model.factor_lists[i])) for i in range(model.n_layers)
            ]

    n_factors = [len(model.factor_lists[idx]) for idx in layers]
    n_obs = len(obs_keys)
    fig, axs = plt.subplots(
        n_obs,
        n_layers,
        figsize=figsize,
        gridspec_kw={"width_ratios": n_factors},
    )
    # Ensure axs is always 2D for later indexing
    if n_obs == 1 and n_layers == 1:
        axs = np.array([[axs]])
    elif n_obs == 1 or n_layers == 1:
        axs = np.atleast_2d(axs)
    else:
        axs = axs.reshape((n_obs, n_layers))
    for i in layers:
        axs[0][i].set_title(f"Layer {i}", fontsize=title_fontsize)
        for j, obs_key in enumerate(obs_keys):
            ax = axs[j][i]
            mat = obs_mats[obs_key][i]
            mat = mat[:, layer_factor_orders[i]]
            axplt = ax.pcolormesh(
                mat, vmax=vmax, vmin=vmin, cmap=cmap, rasterized=rasterized
            )

            if j == len(obs_keys) - 1:
                xlabels = model.factor_names[i]
                xlabels = np.array(xlabels)[layer_factor_orders[i]]
                ax.set_xticks(
                    np.arange(len(xlabels)) + 0.5,
                    xlabels,
                    rotation=xticks_rotation,
                    fontsize=fontsize,
                )
            else:
                ax.set(xticks=[])

            if i == 0:
                ax.set_yticks(
                    [0.5],
                    [obs_key],
                )
            else:
                ax.set(yticks=[])

    plt.subplots_adjust(wspace=0.05)
    plt.subplots_adjust(hspace=0.05)

    cb = fig.colorbar(axplt, ax=axs.ravel().tolist(), pad=pad, shrink=shrink)
    cb.ax.set_title(cb_title, fontsize=cb_title_fontsize)
    if show:
        plt.show()


def _shorten_overlapping_titles(
    fig: Figure, title_axes: List[Axes], short_titles: List[str]
) -> None:
    """Replace every panel title with its short form when two neighboring titles overlap.

    Panels are as wide as their number of factors, so a layer with few factors can be
    narrower than the title "Layer i".
    """
    try:
        renderer = fig.canvas.get_renderer()
        boxes = [ax.title.get_window_extent(renderer) for ax in title_axes]
    except Exception:  # a backend without a renderer: leave the titles as they are
        return
    if any(left.x1 > right.x0 for left, right in zip(boxes, boxes[1:])):
        for ax, title in zip(title_axes, short_titles):
            ax.title.set_text(title)


def layers_obs(
    model: "scDEF",
    obs_keys: Union[str, List[str]],
    obs_mats: Dict[str, Dict[int, np.ndarray]],
    obs_clusters: Dict[str, np.ndarray],
    obs_vals_dict: Dict[str, List[str]],
    sort_layer_factors: bool = True,
    orders: Optional[List[np.ndarray]] = None,
    layers: Optional[List[int]] = None,
    vmax: Optional[float] = None,
    vmin: Optional[float] = None,
    cb_title: str = "",
    cb_title_fontsize: int = 10,
    fontsize: int = 12,
    title_fontsize: int = 12,
    pad: float = 0.1,
    shrink: float = 0.7,
    figsize: Tuple[float, float] = (10, 4),
    xticks_rotation: float = 90.0,
    cmap: Optional[str] = None,
    show: bool = True,
    rasterized: bool = False,
    **kwargs: Any,
) -> None:
    """Plot observation matrices across layers.

    Args:
        model: scDEF model instance
        obs_keys: observation keys to plot
        obs_mats: observation matrices dictionary
        sort_layer_factors: whether to sort factors by layer
        orders: custom factor orders
        layers: which layers to plot
        vmax: maximum value for colormap
        vmin: minimum value for colormap
        cb_title: colorbar title
        cb_title_fontsize: colorbar title font size
        fontsize: font size for labels
        title_fontsize: title font size
        pad: padding for colorbar
        shrink: shrink factor for colorbar
        figsize: figure size
        xticks_rotation: rotation angle for x-axis ticks
        cmap: colormap name
        show: whether to show the plot
        rasterized: whether to rasterize the plot
        **kwargs: additional plotting keyword arguments
    """
    if not isinstance(obs_keys, list):
        obs_keys = [obs_keys]

    if layers is None:
        layers = [i for i in range(0, model.n_layers) if len(model.factor_lists[i]) > 1]

    n_layers = len(layers)

    if sort_layer_factors:
        layer_factor_orders = model.get_layer_factor_orders()
    else:
        if orders is not None:
            layer_factor_orders = orders
        else:
            layer_factor_orders = [
                np.arange(len(model.factor_lists[i])) for i in range(model.n_layers)
            ]

    n_factors = [len(model.factor_lists[idx]) for idx in layers]
    n_obs = [len(obs_clusters[obs_key]) for obs_key in obs_keys]
    fig, axs = plt.subplots(
        len(obs_keys),
        n_layers,
        figsize=figsize,
        gridspec_kw={"width_ratios": n_factors, "height_ratios": n_obs},
    )
    axs = axs.reshape((len(obs_keys), n_layers))
    for col, i in enumerate(layers):
        axs[0][col].set_title(f"Layer {i}", fontsize=title_fontsize)
        for j, obs_key in enumerate(obs_keys):
            ax = axs[j][col]
            mat = obs_mats[obs_key][i]
            mat = mat[obs_clusters[obs_key]][:, layer_factor_orders[i]]
            axplt = ax.pcolormesh(
                mat, vmax=vmax, vmin=vmin, cmap=cmap, rasterized=rasterized
            )

            if j == len(obs_keys) - 1:
                xlabels = model.factor_names[i]
                xlabels = np.array(xlabels)[layer_factor_orders[i]]
                ax.set_xticks(
                    np.arange(len(xlabels)) + 0.5,
                    xlabels,
                    rotation=xticks_rotation,
                    fontsize=fontsize,
                )
            else:
                ax.set(xticks=[])

            if col == 0:
                ylabels = np.array(obs_vals_dict[obs_keys[j]])[
                    obs_clusters[obs_keys[j]]
                ]
                ax.set_yticks(
                    np.arange(len(ylabels)) + 0.5,
                    ylabels,
                )
            else:
                ax.set(yticks=[])

            if col == n_layers - 1:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(obs_key, rotation=270, labelpad=20.0, fontsize=fontsize)

    plt.subplots_adjust(wspace=0.05)
    plt.subplots_adjust(hspace=0.05)

    cb = fig.colorbar(axplt, ax=axs.ravel().tolist(), pad=pad, shrink=shrink)
    cb.ax.set_title(cb_title, fontsize=cb_title_fontsize)
    layer_names = getattr(model, "layer_names", None) or []
    _shorten_overlapping_titles(
        fig,
        list(axs[0]),
        [layer_names[i] if i < len(layer_names) else f"L{i}" for i in layers],
    )
    if show:
        plt.show()


def pathway_scores(
    model: "scDEF",
    pathways: pd.DataFrame,
    top_genes: Optional[int] = 20,
    **kwargs: Any,
) -> None:
    """Plot the association between the factors and a set of pathways.

    The pathway counterpart of [`signatures_scores`][scdef.pl.signatures_scores]: it
    scores each factor's signature against PROGENy pathway gene weights rather than
    against per-annotation marker lists.

    Args:
        model: scDEF model instance
        pathways: a pandas DataFrame containing PROGENy pathways
        top_genes: number of top genes to consider
        **kwargs: plotting keyword arguments
    """
    (
        obs_mats,
        obs_clusters,
        obs_vals_dict,
        joined_mats,
    ) = data_utils.prepare_pathway_factor_scores(
        model,
        pathways,
        top_genes=top_genes,
        **kwargs,
    )

    if "vmax" not in kwargs:
        kwargs["vmax"] = joined_mats.max()
    if "vmin" not in kwargs:
        kwargs["vmin"] = joined_mats.min()

    layers_obs(
        model,
        ["Pathway"],
        obs_mats,
        obs_clusters,
        obs_vals_dict,
        **kwargs,
    )


def signatures_scores(
    model: "scDEF",
    obs_keys: Sequence[str],
    markers: Mapping[str, Sequence[str]],
    top_genes: Optional[int] = 10,
    hierarchy: Optional[Dict[str, Sequence[str]]] = None,
    **kwargs: Any,
) -> None:
    """Plot the association between a set of cell annotations and a set of gene signatures.

    Args:
        model: scDEF model instance
        obs_keys: the keys in model.adata.obs to use
        markers: a dictionary with keys corresponding to model.adata.obs[obs_keys] and values to gene lists
        top_genes: number of genes to consider in the score computations
        hierarchy: the polytree to restrict the associations to
        **kwargs: plotting keyword arguments
    """
    obs_mats, obs_clusters, obs_vals_dict = data_utils.prepare_obs_factor_scores(
        model,
        obs_keys,
        data_utils.get_signature_scores,
        markers=markers,
        top_genes=top_genes,
        hierarchy=hierarchy,
    )
    layers_obs(model, obs_keys, obs_mats, obs_clusters, obs_vals_dict, **kwargs)


def obs_scores(
    model: "scDEF",
    obs_keys: Sequence[str],
    hierarchy: Optional[Dict[str, Sequence[str]]] = None,
    mode: Literal["f1", "fracs", "weights", "prob", "soft_prec", "score"] = "fracs",
    vmax: Optional[float] = None,
    vmin: Optional[float] = None,
    **kwargs: Any,
) -> None:
    """Plot the association between a set of cell annotations and factors.

    Args:
        model: scDEF model instance
        obs_keys: the keys in model.adata.obs to use
        hierarchy: the polytree to restrict the associations to
        mode: scoring method:

            - ``"f1"``: hard F1 score (argmax assignments).
            - ``"fracs"``: hard precision / factor purity (P(obs=V | assigned to F)).
            - ``"weights"``: soft F1 score (harmonic mean of soft precision and
              soft recall, using ``X_<layer>_probs``).
            - ``"prob"``: soft mean membership / soft recall (E[p(F) | obs=V]).
            - ``"soft_prec"``: soft precision (fraction of each factor's total
              soft mass in the obs category).
            - ``"score"``: mean raw cell-factor score (``X_<layer>``) per obs
              category — the obs-averaged analogue of
              ``obs_cell_factor_heatmap(values="score")``. Values are not
              bounded to [0, 1].

        **kwargs: plotting keyword arguments
    """
    if mode == "f1":
        f = data_utils.get_assignment_scores
    elif mode == "fracs":
        f = data_utils.get_assignment_fracs
    elif mode == "weights":
        f = data_utils.get_weight_scores
    elif mode == "prob":
        f = data_utils.get_prob_scores
    elif mode == "soft_prec":
        f = data_utils.get_soft_prec_scores
    elif mode == "score":
        f = data_utils.get_score_means
    else:
        raise ValueError(
            "`mode` must be one of ['f1', 'fracs', 'weights', 'prob', 'soft_prec', 'score']"
        )

    obs_mats, obs_clusters, obs_vals_dict = data_utils.prepare_obs_factor_scores(
        model,
        obs_keys,
        f,
        hierarchy=hierarchy,
    )
    data_utils.cache_obs_factor_scores(
        model=model,
        obs_keys=obs_keys,
        mode=mode,
        obs_mats=obs_mats,
        obs_clusters=obs_clusters,
        obs_vals_dict=obs_vals_dict,
    )

    layers_obs(
        model,
        obs_keys,
        obs_mats,
        obs_clusters,
        obs_vals_dict,
        vmax=vmax,
        vmin=vmin,
        **kwargs,
    )


def continuous_obs_scores(
    model: "scDEF",
    obs_keys: Sequence[str],
    mode: Literal["correlations"] = "correlations",
    vmax: Optional[float] = None,
    vmin: Optional[float] = None,
    **kwargs: Any,
) -> None:
    """Plot the correlations between a set of cell annotations and factors.

    Args:
        model: scDEF model instance
        obs_keys: the keys in model.adata.obs to use
        mode: how to compute scores
        **kwargs: plotting keyword arguments
    """
    if mode == "correlations":
        f = data_utils.get_correlations
    else:
        raise ValueError("`mode` must be one of ['correlations']")

    obs_mats = data_utils.prepare_continuous_factor_scores(
        model,
        obs_keys,
        f,
    )

    layers_continuous_obs(
        model,
        obs_keys,
        obs_mats,
        vmax=vmax,
        vmin=vmin,
        **kwargs,
    )


def umap(
    model: "scDEF",
    color: Union[str, List[str]] = [],
    layers: Optional[List[Union[int, str]]] = None,
    figsize: Tuple[float, float] = (16, 4),
    fontsize: int = 12,
    legend_fontsize: int = 10,
    rasterized: bool = True,
    n_legend_cols: int = 1,
    factor_subset: Optional[List[str]] = None,
    cmap: Optional[str] = None,
    shuffle: bool = False,
    show: bool = True,
) -> None:
    """Plot pre-computed UMAPs for different layers.

    UMAP embeddings must have been computed first via ``scdef.tl.umap``. Each
    panel temporarily points ``adata.obsm['X_umap']`` at ``X_umap_{layer_name}``;
    the original ``X_umap`` is restored afterward. When ``layers`` is None,
    panels follow ascending layer index (L0, L1, ...); otherwise the given
    ``layers`` order is used.

    Args:
        model: scDEF model instance
        color: color key(s) to use for coloring
        layers: which layers to plot, in panel order. Entries are layer indices;
            a string entry is used as an embedding name directly, so
            ``layers=['L0_corrected']`` plots
            ``adata.obsm['X_umap_L0_corrected']``. ``scdef.tl.umap`` writes that
            embedding whenever a corrected representation is already present in
            ``adata.obsm['X_L0_batch_corrected']``; it never builds the correction
            itself, so run the correction first. Indices and names can be mixed,
            e.g. ``layers=[0, 'L0_corrected']`` for a before/after pair.
        figsize: figure size
        fontsize: font size for labels
        legend_fontsize: legend font size
        rasterized: whether to rasterize the plot
        n_legend_cols: number of columns in legend
        factor_subset: subset of factors to plot
        cmap: colormap for continuous keys; by default ``scdef.plotting.FACTOR_CMAP`` for a factor name and
            ``scdef.plotting.GENE_CMAP`` for a gene
        shuffle: draw the cells in a random order (fixed seed) instead of the order of ``adata``, such that
            no category is drawn on top of another, for example one batch over the other when the cells
            are sorted by batch. Continuous keys are drawn by value either way.
        show: whether to show the plot
    """
    from scdef.tools.factor import _restore_scanpy_umap_obsm, _snapshot_scanpy_umap_obsm

    if layers is None:
        layers = [i for i in range(model.n_layers) if len(model.factor_lists[i]) > 1]
    else:
        layers = list(layers)

    umap_snapshot = _snapshot_scanpy_umap_obsm(model.adata)
    n_layers = len(layers)

    if not isinstance(color, list):
        color = [color]

    n_rows = len(color)
    if n_rows == 0:
        n_rows = 1

    order = np.random.default_rng(0).permutation(model.adata.n_obs) if shuffle else None

    fig, axes = plt.subplots(n_rows, n_layers, figsize=figsize)
    axes = np.atleast_2d(axes)
    if n_rows == 1 and n_layers > 1:
        axes = axes.reshape(1, n_layers)
    elif n_layers == 1 and n_rows > 1:
        axes = axes.reshape(n_rows, 1)

    for col, layer in enumerate(layers):
        # A string entry names an embedding directly (e.g. 'L0_corrected');
        # ints are layer indices.
        if isinstance(layer, str):
            layer_name = layer
            panel_title = layer
            hint = (
                "Compute the corrected representation first, then run "
                "scdef.tl.umap(model), which embeds it when it is present in "
                "adata.obsm."
                if layer.endswith("_corrected")
                else "Run scdef.tl.umap(model) first."
            )
        else:
            layer_name = model.layer_names[layer]
            panel_title = f"Layer {layer}"
            hint = "Run scdef.tl.umap(model) first."
        umap_key = f"X_umap_{layer_name}"
        if umap_key not in model.adata.obsm:
            raise KeyError(
                f"UMAP embedding '{umap_key}' not found in model.adata.obsm. {hint}"
            )
        is_last_col = col == n_layers - 1
        for row in range(len(color)):
            ax = axes[row, col]
            legend_loc = "right margin" if is_last_col else None
            model.adata.obsm["X_umap"] = model.adata.obsm[umap_key]
            plot_adata = model.adata if order is None else model.adata[order]
            ax = sc.pl.umap(
                plot_adata,
                color=[color[row]],
                color_map=cmap or continuous_cmap(model, color[row]),
                frameon=False,
                show=False,
                ax=ax,
                legend_loc=legend_loc,
            )
            if row == 0:
                ax.set_title(panel_title, fontsize=fontsize)
            else:
                ax.set_title("")

            if is_last_col:
                leg = ax.legend(
                    loc="center left",
                    bbox_to_anchor=(1, 0.5),
                    frameon=False,
                    title_fontsize=legend_fontsize,
                    fontsize=legend_fontsize,
                    title=color[row],
                    ncols=n_legend_cols,
                )
                leg._legend_box.align = "left"

    _restore_scanpy_umap_obsm(model.adata, umap_snapshot)

    if show:
        plt.show()


def factors_bars(
    model: "scDEF",
    obs_keys: Union[str, List[str]],
    sort_layer_factors: bool = True,
    orders: Optional[List[np.ndarray]] = None,
    sharey: bool = True,
    layers: Optional[List[int]] = None,
    vmax: Optional[float] = None,
    vmin: Optional[float] = None,
    fontsize: int = 12,
    title_fontsize: int = 12,
    legend_fontsize: int = 8,
    figsize: Tuple[float, float] = (10, 4),
    total: bool = False,
    show: bool = True,
) -> None:
    """Plot factor scores as bar charts.

    Args:
        model: scDEF model instance
        obs_keys: observation keys to plot
        sort_layer_factors: whether to sort factors by layer
        orders: custom factor orders
        sharey: whether to share y-axis across subplots
        layers: which layers to plot
        vmax: maximum value for y-axis
        vmin: minimum value for y-axis
        fontsize: font size for labels
        title_fontsize: title font size
        legend_fontsize: legend font size
        figsize: figure size
        total: whether to plot total scores
        show: whether to show the plot
    """
    if not isinstance(obs_keys, list):
        obs_keys = [obs_keys]

    if layers is None:
        layers = [i for i in range(0, model.n_layers) if len(model.factor_lists[i]) > 1]

    n_layers = len(layers)

    if sort_layer_factors:
        layer_factor_orders = model.get_layer_factor_orders()
    else:
        if orders is not None:
            layer_factor_orders = orders
        else:
            layer_factor_orders = [
                np.arange(len(model.factor_lists[i])) for i in range(model.n_layers)
            ]

    n_factors = [len(model.factor_lists[idx]) for idx in layers]
    fig, axs = plt.subplots(
        len(obs_keys),
        n_layers,
        figsize=figsize,
        gridspec_kw={"width_ratios": n_factors},
        sharey=sharey,
    )
    # Ensure axs is always 2D for later indexing
    if len(obs_keys) == 1 and n_layers == 1:
        axs = np.array([[axs]])
    elif len(obs_keys) == 1 or n_layers == 1:
        axs = np.atleast_2d(axs)
    else:
        axs = axs.reshape((len(obs_keys), n_layers))
    # Get data using the new utility functions
    obs_mats, obs_clusters, obs_vals_dict = data_utils.prepare_obs_factor_scores(
        model,
        obs_keys,
        data_utils.get_assignment_fracs,
        total=total,
    )

    for i in layers:
        axs[0][i].set_title(f"Layer {i}", fontsize=title_fontsize)
        for j, obs_key in enumerate(obs_keys):
            ax = axs[j][i]
            mat = obs_mats[obs_key][i]
            mat = mat[:, layer_factor_orders[i]]

            # Plot bars for each observation
            for idx, obs in enumerate(obs_vals_dict[obs_key]):
                obs_idx = np.where(model.adata.obs[obs_key].cat.categories == obs)[0][0]
                color = model.adata.uns[f"{obs_key}_colors"][obs_idx]
                y = mat[idx]
                if idx == 0:
                    ax.bar(np.arange(len(y)), y, color=color, label=obs)
                else:
                    ax.bar(
                        np.arange(len(y)),
                        y,
                        bottom=mat[:idx].sum(axis=0),
                        color=color,
                        label=obs,
                    )

            ax.set_xticks(np.arange(len(model.factor_names[i])))
            ax.set_xticklabels(
                np.array(model.factor_names[i])[layer_factor_orders[i]],
                rotation=90,
                fontsize=fontsize,
            )
            if i == 0:
                ax.set_ylabel(obs_key, fontsize=fontsize)
            if vmax is not None:
                ax.set_ylim(0, vmax)
            if vmin is not None:
                ax.set_ylim(vmin, ax.get_ylim()[1])
            # Remove top and right axis frame
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if show:
        plt.show()


def cell_entropies(
    model: "scDEF",
    thres: float = 0.9,
    entropy_suffix: str = "entropy",
    effective_suffix: str = "effective_n_factors",
    show: bool = True,
) -> Optional[Figure]:
    """Plot cell entropies and factor numbers across layers.

    Args:
        model: scDEF model instance
        thres: Threshold for cumulative sum calculation
        entropy_suffix: suffix used by per-layer entropy columns in ``adata.obs``
        effective_suffix: suffix used by per-layer effective-factor columns
        show: Whether to show the plot
    """
    entropy_cols = [
        f"{layer_name}_{entropy_suffix}" for layer_name in model.layer_names
    ]
    effective_cols = [
        f"{layer_name}_{effective_suffix}" for layer_name in model.layer_names
    ]
    missing_cols = [
        c for c in entropy_cols + effective_cols if c not in model.adata.obs.columns
    ]
    if len(missing_cols) > 0:
        from ..tools.factor import set_cell_entropies

        set_cell_entropies(
            model,
            layers=model.layer_names,
            key_suffix=entropy_suffix,
            effective_suffix=effective_suffix,
        )

    entropies = []
    factor_ns = []
    for layer_idx in range(model.n_layers):
        layer_name = model.layer_names[layer_idx]
        factor_ns.append(
            np.asarray(model.adata.obs[f"{layer_name}_{effective_suffix}"])
        )
        entropies.append(np.asarray(model.adata.obs[f"{layer_name}_{entropy_suffix}"]))
    fig, axes = plt.subplots(1, 2)
    plt.sca(axes[0])
    plt.boxplot(entropies)
    axes[0].set_title("Cell entropy per layer")
    axes[0].set_ylabel("Normalized entropy")
    axes[0].set_xticks(np.arange(1, model.n_layers + 1))
    axes[0].set_xticklabels(model.layer_names, rotation=45, ha="right")
    plt.sca(axes[1])
    plt.boxplot(factor_ns)
    axes[1].set_title("Effective # factors per cell (exp(H))")
    axes[1].set_ylabel("Effective # factors")
    axes[1].set_xticks(np.arange(1, model.n_layers + 1))
    axes[1].set_xticklabels(model.layer_names, rotation=45, ha="right")
    fig.tight_layout()
    if show:
        plt.show()
    else:
        return fig


def within_group_pairwise_dissimilarity(
    model: "scDEF",
    layer: Union[int, str],
    obs_key: str,
    metric: Literal["jsd", "euclidean", "cosine"] = "jsd",
    kind: Literal["box", "violin"] = "box",
    showfliers: bool = False,
    figsize: Tuple[float, float] = (8, 4),
    show: bool = True,
) -> Optional[Figure]:
    """Plot within-group pairwise dissimilarity distributions.

    Uses cached results from
    ``model.adata.uns['within_group_pairwise_dissimilarity']`` when available,
    otherwise computes them with
    [`scdef.tl.compute_within_group_pairwise_dissimilarity`][scdef.tl.compute_within_group_pairwise_dissimilarity].

    A group with cells far apart in factor space is heterogeneous at that
    resolution, which is a reason to look for structure inside it at a finer layer.

    Args:
        model: fitted scDEF model.
        layer: layer whose factor memberships represent each cell, as an index or a
            name from ``model.layer_names``.
        obs_key: ``adata.obs`` column defining the groups.
        metric: distance between the membership vectors of two cells: ``"jsd"``
            (Jensen-Shannon, the default), ``"euclidean"`` or ``"cosine"``.
        kind: draw each group's distribution as a box or a violin.
        showfliers: draw outlier points beyond the whiskers. Only affects ``"box"``.
        figsize: figure size in inches.
        show: call ``plt.show()``. Set False to get the figure back instead.

    Returns:
        The figure when ``show`` is False, otherwise None.
    """
    from ..tools.factor import compute_within_group_pairwise_dissimilarity

    if isinstance(layer, str):
        if layer not in model.layer_names:
            raise ValueError(f"Unknown layer '{layer}'. Valid: {model.layer_names}.")
        layer_name = layer
    else:
        layer_idx = int(layer)
        if layer_idx < 0 or layer_idx >= model.n_layers:
            raise ValueError(f"layer must be in [0, {model.n_layers - 1}].")
        layer_name = model.layer_names[layer_idx]

    cache_root = model.adata.uns.get("within_group_pairwise_dissimilarity", {})
    cache_key = f"{layer_name}::{obs_key}::{metric}"
    cached = cache_root.get(cache_key, None)
    current_fit_rev = int(getattr(model, "_fit_revision", 0))
    if cached is None or int(cached.get("fit_revision", -1)) != current_fit_rev:
        summary_df = compute_within_group_pairwise_dissimilarity(
            model, layer=layer_name, obs_key=obs_key, metric=metric
        )
        cache_root = model.adata.uns.get("within_group_pairwise_dissimilarity", {})
        cached = cache_root.get(cache_key, None)
    else:
        summary_df = pd.DataFrame(cached.get("summary", []))

    if cached is None:
        raise RuntimeError(
            "Could not load or compute within-group dissimilarity cache."
        )

    distributions = cached.get("distributions", {})
    if len(summary_df) == 0:
        raise ValueError("No groups found to plot.")

    group_order = summary_df["obs_value"].astype(str).tolist()
    data = [np.asarray(distributions.get(g, []), dtype=float) for g in group_order]
    data = [d for d in data if d.size > 0]
    group_order = [g for g in group_order if len(distributions.get(g, [])) > 0]

    if len(data) == 0:
        raise ValueError(
            f"No within-group pairwise distances available for obs_key='{obs_key}'."
        )

    fig, ax = plt.subplots(figsize=figsize)
    if kind == "box":
        try:  # matplotlib >= 3.9 names it tick_labels; 3.11 removed labels
            ax.boxplot(data, tick_labels=group_order, showfliers=showfliers)
        except TypeError:
            ax.boxplot(data, labels=group_order, showfliers=showfliers)
    elif kind == "violin":
        vp = ax.violinplot(data, showmeans=True, showmedians=False)
        for body in vp["bodies"]:
            body.set_alpha(0.6)
        ax.set_xticks(np.arange(1, len(group_order) + 1))
        ax.set_xticklabels(group_order)
    else:
        raise ValueError("kind must be one of ['box', 'violin'].")

    ax.set_title(f"Within-group {metric.upper()} dissimilarity ({layer_name})")
    ax.set_xlabel(obs_key)
    ax.set_ylabel("Pairwise distance")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    if show:
        plt.show()
    else:
        return fig


def factor_genes(
    model: "scDEF",
    thres: float = 0.9,
    show: bool = True,
) -> Optional[Figure]:
    """Plot number of genes in factors across layers.

    Args:
        model: scDEF model instance
        thres: threshold for cumulative sum calculation
        show: whether to show the plot

    Returns:
        Figure object if show is False, None otherwise
    """
    layer_kept_n_genes = []
    layer_removed_n_genes = []
    factor_n_kept_genes = dict()
    for layer_idx in range(len(model.layer_sizes)):
        layer_name = f"{model.layer_names[layer_idx]}"

        term_scores = model.pmeans[f"{model.layer_names[0]}W"]

        if layer_idx > 0:
            term_scores = model.pmeans[f"{model.layer_names[layer_idx]}W"]
            for layer in range(layer_idx - 1, 0, -1):
                lower_mat = model.pmeans[f"{model.layer_names[layer]}W"]
                term_scores = term_scores.dot(lower_mat)
            term_scores = term_scores.dot(model.pmeans[f"{model.layer_names[0]}W"])

        kept_factors_n_genes = []
        removed_factors_n_genes = []
        f_idx = 0
        for factor in range(model.layer_sizes[layer_idx]):
            vals = term_scores[factor] / np.sum(term_scores[factor])
            # sort
            vals_sorted = vals[np.argsort(vals)[::-1]]
            if factor in model.factor_lists[layer_idx]:
                kept_factors_n_genes.append(
                    np.where(np.cumsum(vals_sorted) > thres)[0][0]
                )
                factor_n_kept_genes[f"{layer_name}{f_idx}"] = kept_factors_n_genes[-1]
                f_idx += 1
            else:
                removed_factors_n_genes.append(
                    np.where(np.cumsum(vals_sorted) > thres)[0][0]
                )

        layer_kept_n_genes.append(kept_factors_n_genes)
        layer_removed_n_genes.append(removed_factors_n_genes)

    m = np.max(list(factor_n_kept_genes.values()))
    for f in factor_n_kept_genes:
        factor_n_kept_genes[f] = factor_n_kept_genes[f] / m

    fig, axes = plt.subplots(1, 4, figsize=(6, 3), sharey=True)
    for i in range(4):
        plt.sca(axes[i])
        plt.boxplot(
            [layer_kept_n_genes[i], layer_removed_n_genes[i]],
            tick_labels=["Kept", "Removed"],
        )
    plt.suptitle("Number of genes in factors")
    if show:
        plt.show()
    else:
        return fig


def factor_gini(
    model: "scDEF",
    idx: int,
    thres: float = 0.9,
    show: bool = True,
) -> Optional[Axes]:
    """Plot Gini coefficient for a specific factor.

    Args:
        model: scDEF model instance
        idx: Factor index to plot
        thres: Threshold for cumulative sum calculation
        show: Whether to show the plot
    """
    a = model.pmeans[f"{model.layer_names[0]}W"][idx]
    norm_a = a / np.sum(a)
    vals_sorted = norm_a[np.argsort(norm_a)[::-1]]
    plt.plot(np.cumsum(vals_sorted))
    plt.axvline(np.where(np.cumsum(vals_sorted) > thres)[0][0], color="gray")
    plt.title(model.pmeans["brd"][idx])
    if show:
        plt.show()
    else:
        return plt.gca()


def factor_gene_uncertainty_boxplot(
    model: "scDEF",
    factor: Union[int, str],
    layer_idx: int = 0,
    max_genes: Optional[int] = 50,
    mc_samples: int = 100,
    random_seed: int = 0,
    whisker_quantiles: Tuple[float, float] = (0.05, 0.95),
    sort_by: Literal["mean", "confidence"] = "mean",
    color_by_confidence: bool = False,
    confidence_tau_quantile: float = 0.99,
    confidence_cmap: str = "viridis",
    confidence_vmin: float = 0.0,
    confidence_vmax: float = 1.0,
    add_confidence_colorbar: bool = True,
    show_confidence_cutoff_line: bool = False,
    confidence_include_threshold: float = 0.9,
    confidence_cutoff_line_kwargs: Optional[Dict[str, Any]] = None,
    show_tau_quantile_line: bool = False,
    tau_quantile_line_kwargs: Optional[Dict[str, Any]] = None,
    xtick_rotation: float = 90.0,
    figsize: Tuple[float, float] = (12, 4),
    ax: Optional[Axes] = None,
    show: bool = True,
) -> Optional[Axes]:
    """Plot per-gene uncertainty boxes for a factor using posterior mean/variance.

    Genes are sorted by posterior mean loading or confidence for the selected factor.
    For each gene, a box is drawn from an approximated posterior distribution of
    ``W`` using the stored posterior mean and variance:
      - box: 25th to 75th percentile
      - median: 50th percentile
      - whiskers: configurable quantiles (default 5th/95th)

    Args:
        model: scDEF model instance
        factor: factor index (within kept factors of the layer) or factor name
        layer_idx: layer index to visualize
        max_genes: maximum number of genes to plot; if None, plot all genes
        mc_samples: number of posterior samples for ``layer_idx > 0``
        random_seed: random seed for upper-layer posterior sampling
        whisker_quantiles: lower/upper quantiles for whiskers
        sort_by: sorting criterion for genes; ``"mean"`` (default) sorts by
            posterior mean loading, ``"confidence"`` sorts by posterior
            confidence ``P(score > tau)``
        color_by_confidence: whether to color each box by posterior confidence
            ``P(W > tau)``
        confidence_tau_quantile: factor-wise quantile used to define ``tau`` for
            confidence coloring
        confidence_cmap: matplotlib colormap name for confidence coloring
        confidence_vmin: lower bound of confidence colormap normalization
        confidence_vmax: upper bound of confidence colormap normalization
        add_confidence_colorbar: whether to add a confidence colorbar when
            ``color_by_confidence`` is True
        show_confidence_cutoff_line: whether to draw a vertical line marking the
            last plotted gene with confidence >= ``confidence_include_threshold``
        confidence_include_threshold: confidence threshold used for the cutoff
            line (default 0.9)
        confidence_cutoff_line_kwargs: optional kwargs passed to ``ax.axvline``
            for styling the cutoff line
        show_tau_quantile_line: whether to draw a horizontal line at ``tau``,
            where ``tau`` is the quantile threshold set by
            ``confidence_tau_quantile``
        tau_quantile_line_kwargs: optional kwargs passed to ``ax.axhline`` for
            styling the tau quantile line
        xtick_rotation: x tick label rotation in degrees
        figsize: figure size if ax is None
        ax: matplotlib axis to draw on
        show: whether to show the plot

    Returns:
        Axes object if show is False, None otherwise.
    """
    if layer_idx < 0 or layer_idx >= model.n_layers:
        raise ValueError(f"layer_idx must be in [0, {model.n_layers - 1}].")
    if mc_samples <= 0:
        raise ValueError("mc_samples must be > 0.")
    q_lo, q_hi = whisker_quantiles
    if not (0.0 < q_lo < 0.5 and 0.5 < q_hi < 1.0):
        raise ValueError("whisker_quantiles must satisfy 0 < q_lo < 0.5 < q_hi < 1.")
    if not (0.0 < confidence_tau_quantile < 1.0):
        raise ValueError("confidence_tau_quantile must be in (0, 1).")
    if sort_by not in {"mean", "confidence"}:
        raise ValueError("sort_by must be one of {'mean', 'confidence'}.")
    if not (0.0 < confidence_include_threshold < 1.0):
        raise ValueError("confidence_include_threshold must be in (0, 1).")
    if show_confidence_cutoff_line and sort_by != "confidence":
        raise ValueError("show_confidence_cutoff_line requires sort_by='confidence'.")

    if isinstance(factor, str):
        if factor not in model.factor_names[layer_idx]:
            raise ValueError(
                f"Factor '{factor}' not found in layer {layer_idx} factor names."
            )
        factor_idx = model.factor_names[layer_idx].index(factor)
    else:
        factor_idx = int(factor)
    if factor_idx < 0 or factor_idx >= len(model.factor_lists[layer_idx]):
        raise IndexError("factor index out of bounds for kept factors in this layer.")

    abs_factor_idx = int(model.factor_lists[layer_idx][factor_idx])
    layer_name = model.layer_names[layer_idx]
    genes = np.asarray(model.adata.var_names)
    eps = 1e-12

    if layer_idx == 0:
        all_means = np.asarray(model.pmeans[f"{layer_name}W"], dtype=float)[
            abs_factor_idx
        ]
        all_variances = np.asarray(model.pvars[f"{layer_name}W"], dtype=float)[
            abs_factor_idx
        ]
        all_variances = np.maximum(all_variances, 0.0)
        tau = float(np.quantile(all_means, confidence_tau_quantile))
        all_confidences = norm.cdf((all_means - tau) / np.sqrt(all_variances + eps))
        if sort_by == "confidence":
            order = np.lexsort((-all_means, -all_confidences))
        else:
            order = np.argsort(all_means)[::-1]
        if max_genes is not None:
            order = order[: int(max_genes)]
        means = all_means[order]
        variances = all_variances[order]
        genes = genes[order]
        confidences = all_confidences[order]

        mean_safe = np.maximum(means, eps)
        sigma2 = np.log1p(variances / np.maximum(mean_safe**2, eps))
        sigma = np.sqrt(np.maximum(sigma2, 0.0))
        mu_log = np.log(mean_safe) - 0.5 * sigma2

        def _q(p):
            return np.exp(mu_log + sigma * norm.ppf(p))

        q1 = _q(0.25)
        med = _q(0.50)
        q3 = _q(0.75)
        whislo = _q(q_lo)
        whishi = _q(q_hi)
    else:
        from jax import random

        if hasattr(model, "logger"):
            model.logger.info(
                "Computing upper-layer uncertainty boxplot with Monte Carlo "
                "(layer=%s, samples=%s).",
                layer_idx,
                mc_samples,
            )

        _, mean_scores = model.get_rankings(
            layer_idx=layer_idx,
            top_genes=len(genes),
            genes=True,
            return_scores=True,
            sorted_scores=False,
        )
        all_means = np.asarray(mean_scores[factor_idx], dtype=float)

        base_rng = random.PRNGKey(int(random_seed))
        sample_scores_all = np.empty((int(mc_samples), len(genes)), dtype=float)
        for s_idx in range(int(mc_samples)):
            rng = random.fold_in(base_rng, factor_idx * int(mc_samples) + s_idx)
            _, sampled = model.get_signature_sample(
                rng,
                factor_idx=factor_idx,
                layer_idx=layer_idx,
                top_genes=len(model.adata.var_names),
                return_scores=True,
            )
            sample_scores_all[s_idx, :] = np.asarray(sampled, dtype=float)

        tau = float(np.quantile(all_means, confidence_tau_quantile))
        all_confidences = np.mean(sample_scores_all > tau, axis=0)
        if sort_by == "confidence":
            order = np.lexsort((-all_means, -all_confidences))
        else:
            order = np.argsort(all_means)[::-1]
        if max_genes is not None:
            order = order[: int(max_genes)]

        means = all_means[order]
        genes = genes[order]
        confidences = all_confidences[order]
        sample_scores = sample_scores_all[:, order]

        q1 = np.quantile(sample_scores, 0.25, axis=0)
        med = np.quantile(sample_scores, 0.50, axis=0)
        q3 = np.quantile(sample_scores, 0.75, axis=0)
        whislo = np.quantile(sample_scores, q_lo, axis=0)
        whishi = np.quantile(sample_scores, q_hi, axis=0)

    box_stats = [
        {
            "label": str(gene),
            "med": float(med[i]),
            "q1": float(q1[i]),
            "q3": float(q3[i]),
            "whislo": float(whislo[i]),
            "whishi": float(whishi[i]),
            "fliers": [],
        }
        for i, gene in enumerate(genes)
    ]

    if ax is None:
        fig_w = max(figsize[0], 0.2 * len(box_stats))
        _, ax = plt.subplots(1, 1, figsize=(fig_w, figsize[1]))
    artists = ax.bxp(box_stats, showfliers=False, patch_artist=color_by_confidence)

    if color_by_confidence:
        cmap = plt.get_cmap(confidence_cmap)
        conf_norm = mcolors.Normalize(
            vmin=confidence_vmin, vmax=confidence_vmax, clip=True
        )
        for i, box in enumerate(artists["boxes"]):
            box.set_facecolor(cmap(conf_norm(confidences[i])))
            box.set_alpha(0.85)
        if add_confidence_colorbar:
            sm = plt.cm.ScalarMappable(norm=conf_norm, cmap=cmap)
            sm.set_array([])
            cbar = ax.figure.colorbar(sm, ax=ax, pad=0.01)
            cbar.set_label(f"P(W > tau), tau=q{confidence_tau_quantile:.2f}")

    if show_confidence_cutoff_line:
        included = np.where(confidences >= confidence_include_threshold)[0]
        if len(included) > 0:
            line_kwargs: Dict[str, Any] = {
                "color": "black",
                "linestyle": "--",
                "linewidth": 1.0,
                "alpha": 0.9,
            }
            if confidence_cutoff_line_kwargs is not None:
                line_kwargs.update(confidence_cutoff_line_kwargs)
            # Draw after the last included gene position.
            ax.axvline(float(included[-1]) + 0.5, **line_kwargs)

    if show_tau_quantile_line:
        q_label = np.format_float_positional(
            confidence_tau_quantile, precision=6, fractional=True, trim="-"
        )
        tau_line_kwargs_final: Dict[str, Any] = {
            "color": "gray",
            "linestyle": ":",
            "linewidth": 1.0,
            "alpha": 0.9,
            "label": f"tau (q={q_label})",
        }
        if tau_quantile_line_kwargs is not None:
            tau_line_kwargs_final.update(tau_quantile_line_kwargs)
        ax.axhline(float(tau), **tau_line_kwargs_final)
        ax.legend(frameon=False, fontsize=8, loc="upper right")

    factor_name = model.factor_names[layer_idx][factor_idx]
    ax.set_title(f"{factor_name}: posterior loading uncertainty")
    ax.set_ylabel("W loading")
    ax.tick_params(axis="x", labelrotation=xtick_rotation)
    ax.grid(axis="y", alpha=0.2)
    if show:
        plt.show()
        return None
    return ax
