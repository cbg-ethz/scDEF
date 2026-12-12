"""Lineage-specific vs global (shared) factor selection from hierarchy diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from scdef.tools.factor import original_key_of_factor

if TYPE_CHECKING:
    from scdef.models._scdef import scDEF


def _require_factor_obs(model: "scDEF") -> pd.DataFrame:
    if "factor_obs" not in model.adata.uns:
        raise KeyError(
            "model.adata.uns['factor_obs'] is missing. "
            "Run scd.tl.factor_diagnostics(model) first."
        )
    factor_obs = model.adata.uns["factor_obs"]
    required = {
        "child_layer",
        "original_factor_idx",
        "best_parent",
        "best_parent_prob",
        "n_eff_parents",
        "parent_layer",
    }
    missing = required - set(factor_obs.columns)
    if missing:
        raise KeyError(
            "factor_obs is missing required columns: "
            + ", ".join(sorted(missing))
            + ". Recompute with scd.tl.factor_diagnostics(model)."
        )
    return factor_obs


def _validate_layer_idx(model: "scDEF", layer_idx: int) -> None:
    layer_idx = int(layer_idx)
    if layer_idx < 0 or layer_idx >= model.n_layers - 1:
        raise ValueError(
            f"layer_idx must be in [0, {model.n_layers - 2}] "
            f"(child layers with parents); got {layer_idx}."
        )


FactorKey = Tuple[int, int]  # (layer_idx, original_factor_idx)


def _row_key(model: "scDEF", row: pd.Series) -> Optional[FactorKey]:
    """``(layer_idx, original_factor_idx)`` of the factor a ``factor_obs`` row describes."""
    layer_name = str(row["child_layer"])
    if layer_name not in model.layer_names or pd.isna(row["original_factor_idx"]):
        return None
    return model.layer_names.index(layer_name), int(row["original_factor_idx"])


def _best_parent_key(model: "scDEF", row: pd.Series) -> Optional[FactorKey]:
    """``(layer_idx, original_factor_idx)`` of a ``factor_obs`` row's best parent.

    Read from ``best_parent_original_idx``, which ``factor_diagnostics`` writes. A
    frame without it (older, or built by hand) is taken to hold a current model name
    in ``best_parent``.
    """
    parent_layer = str(row["parent_layer"])
    if parent_layer not in model.layer_names:
        return None
    parent_layer_idx = model.layer_names.index(parent_layer)
    if "best_parent_original_idx" in row.index:
        orig = row["best_parent_original_idx"]
        if pd.isna(orig):
            return None
        return parent_layer_idx, int(orig)
    if pd.isna(row["best_parent"]):
        return None
    key = original_key_of_factor(model, str(row["best_parent"]))
    if key is None or key[0] != parent_layer_idx:
        return None
    return key


def _build_factor_obs_lookup(
    model: "scDEF", factor_obs: pd.DataFrame
) -> Dict[FactorKey, int]:
    """Map ``(layer_idx, original_factor_idx)`` to the row position in ``factor_obs``."""
    lookup: Dict[FactorKey, int] = {}
    for idx in range(len(factor_obs)):
        key = _row_key(model, factor_obs.iloc[idx])
        if key is not None:
            lookup[key] = idx
    return lookup


def _current_name_for_row(model: "scDEF", row: pd.Series) -> Optional[str]:
    layer_name = str(row["child_layer"])
    if layer_name not in model.layer_names:
        return None
    layer_idx = model.layer_names.index(layer_name)
    orig = int(row["original_factor_idx"])
    for slot, fidx in enumerate(model.factor_lists[layer_idx]):
        if int(fidx) == orig:
            return model.factor_names[layer_idx][slot]
    return None


def _resolve_factor_label(model: "scDEF", factor_label: str) -> FactorKey:
    """Resolve a factor label to ``(layer_idx, original_factor_idx)``.

    A current model name (``model.factor_names``, any layer including the top,
    which has no ``factor_obs`` row) is tried first, then a ``factor_obs`` row
    label. The order matters after a filter: the current name ``L2_3`` and the
    row label ``L2_3`` (original factor 3) can be two different factors.
    """
    label = str(factor_label)
    key = original_key_of_factor(model, label)
    if key is not None:
        return key
    factor_obs = model.adata.uns["factor_obs"]
    if label in factor_obs.index:
        key = _row_key(model, factor_obs.loc[label])
        if key is not None:
            return key
    raise ValueError(
        f"Unknown factor label `{factor_label}`. "
        "Expected a name in model.factor_names or factor_obs.index."
    )


def _path_to_ancestor(
    model: "scDEF",
    factor_obs: pd.DataFrame,
    lookup: Dict[FactorKey, int],
    start_key: FactorKey,
    ancestor_key: FactorKey,
) -> Optional[List[int]]:
    """Row positions on the ``best_parent`` path from ``start_key`` up to ``ancestor_key``.

    Factors are compared by ``(layer_idx, original_factor_idx)``, never by name, so
    the walk is unaffected by the renaming that ``filter_factors`` performs.
    Returns ``None`` if the upward walk does not reach the ancestor.
    """
    start_layer_idx, ancestor_layer_idx = int(start_key[0]), int(ancestor_key[0])
    if start_layer_idx >= ancestor_layer_idx:
        return None

    path: List[int] = []
    cur = start_key
    for layer_idx in range(start_layer_idx, ancestor_layer_idx):
        if cur not in lookup:
            return None
        ridx = lookup[cur]
        path.append(ridx)
        parent = _best_parent_key(model, factor_obs.iloc[ridx])
        if parent is None:
            return None
        if layer_idx == ancestor_layer_idx - 1:
            return path if parent == ancestor_key else None
        cur = parent

    return None


def _path_passes_thresholds(
    factor_obs: pd.DataFrame,
    path: Sequence[int],
    n_eff_parents_max: float,
    prob_min: float,
    exclude_technical: bool,
) -> bool:
    for ridx in path:
        row = factor_obs.iloc[ridx]
        if exclude_technical and bool(row.get("technical", False)):
            return False
        if float(row["n_eff_parents"]) > float(n_eff_parents_max):
            return False
        if float(row["best_parent_prob"]) < float(prob_min):
            return False
    return True


def _hierarchy_ambiguity_score(row: pd.Series, layer_idx: int) -> float:
    if layer_idx == 0 and "avg_n_eff_parents" in row.index:
        val = row["avg_n_eff_parents"]
        if pd.notna(val):
            return float(val)
    return float(row["n_eff_parents"])


def get_lineage_factors(
    model: "scDEF",
    top_factor_label: str,
    layer_idx: int = 0,
    n_eff_parents_max: float = 1.5,
    prob_min: float = 0.5,
    exclude_technical: bool = True,
) -> List[str]:
    """Return factors at ``layer_idx`` that are clear descendants of ``top_factor_label``.

    ``top_factor_label`` may name a factor at any layer (including the top). Factors
    at ``layer_idx`` are included when the upward ``best_parent`` chain reaches that
    ancestor and each step on the path is unambiguous
    (``n_eff_parents <= n_eff_parents_max``, ``best_parent_prob >= prob_min``).

    When ``layer_idx == ancestor_layer - 1``, these are the direct children of the
    ancestor; for lower ``layer_idx``, they are deeper descendants with the same
    clarity constraints on every step up to the ancestor.

    Args:
        model: fitted scDEF / iscDEF / sscDEF model with ``factor_obs`` stored.
        top_factor_label: ancestor factor name (any layer): a current
            ``model.factor_names`` entry, or else a ``factor_obs`` row label.
        layer_idx: child layer to query (default 0 = L0).
        n_eff_parents_max: maximum effective parents on each step toward the ancestor.
        prob_min: minimum ``best_parent_prob`` on each step toward the ancestor.
        exclude_technical: drop factors marked technical in ``factor_obs``.

    Returns:
        List of factor names in the current model view at ``layer_idx``.
    """
    _validate_layer_idx(model, layer_idx)
    layer_idx = int(layer_idx)
    factor_obs = _require_factor_obs(model)

    ancestor_key = _resolve_factor_label(model, top_factor_label)
    ancestor_layer_idx = int(ancestor_key[0])
    if layer_idx >= ancestor_layer_idx:
        raise ValueError(
            f"layer_idx ({layer_idx}) must be below the ancestor layer "
            f"({ancestor_layer_idx}) for `{top_factor_label}`."
        )

    # factor_obs rows are keyed by original factor index and the model's names are
    # renumbered by every filter, so the walk compares (layer, original index) keys
    lookup = _build_factor_obs_lookup(model, factor_obs)
    candidates = [
        (key, ridx) for key, ridx in lookup.items() if int(key[0]) == layer_idx
    ]

    out: List[str] = []
    for start_key, ridx in sorted(candidates, key=lambda item: item[1]):
        path = _path_to_ancestor(model, factor_obs, lookup, start_key, ancestor_key)
        if path is None:
            continue
        if not _path_passes_thresholds(
            factor_obs,
            path,
            n_eff_parents_max=n_eff_parents_max,
            prob_min=prob_min,
            exclude_technical=exclude_technical,
        ):
            continue
        current = _current_name_for_row(model, factor_obs.iloc[ridx])
        if current is not None:
            out.append(current)
    return out


def get_global_factors(
    model: "scDEF",
    layer_idx: int = 0,
    n_eff_parents_min: float = 1.5,
    exclude_technical: bool = True,
) -> List[str]:
    """Return the factors at ``layer_idx`` shared across lineages (high effective parents).

    Uses ``avg_n_eff_parents`` for layer 0 when available; otherwise local
    ``n_eff_parents``. Factors with score >= ``n_eff_parents_min`` are returned.

    Args:
        model: fitted scDEF model with ``factor_obs`` stored.
        layer_idx: child layer to query (default 0 = L0).
        n_eff_parents_min: minimum effective-parent score for a global factor.
        exclude_technical: drop factors marked technical in ``factor_obs``.

    Returns:
        List of factor names in the current model view at ``layer_idx``.
    """
    _validate_layer_idx(model, layer_idx)
    factor_obs = _require_factor_obs(model)
    layer_idx = int(layer_idx)

    child_layer = model.layer_names[layer_idx]
    mask = factor_obs["child_layer"] == child_layer
    out: List[str] = []
    for name in factor_obs.index[mask]:
        row = factor_obs.loc[name]
        if exclude_technical and bool(row.get("technical", False)):
            continue
        score = _hierarchy_ambiguity_score(row, layer_idx)
        if score < float(n_eff_parents_min):
            continue
        current = _current_name_for_row(model, row)
        if current is not None:
            out.append(current)
    return out
