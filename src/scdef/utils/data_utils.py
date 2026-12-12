"""Data preparation utilities for scDEF.

This module contains helper functions for data preparation and processing
that are used by the scDEF model.
"""

import numpy as np
import scanpy as sc
import decoupler
from scipy.cluster.hierarchy import ward, leaves_list
from scipy.spatial.distance import pdist
from typing import Any, Dict, Sequence, Literal
from . import score_utils


def get_assignment_fracs(model, obs_key, obs_vals, total=False):
    """Get assignment fractions for observations and factors."""
    signatures_dict = model.get_signatures_dict()  # noqa: F841
    n_obs = len(obs_vals)
    mats = [
        np.zeros((n_obs, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    for i, obs in enumerate(obs_vals):
        from .factor_utils import get_factor_obs_assignment_fracs

        scores, factors, layers = get_factor_obs_assignment_fracs(
            model, obs_key, obs, total=total
        )
        for j in range(model.n_layers):
            indices = np.where(np.array(layers) == j)[0]
            mats[j][i] = np.array(scores)[indices]
    return mats


def get_assignment_scores(model, obs_key, obs_vals):
    """Get assignment scores for observations and factors."""
    signatures_dict = model.get_signatures_dict()  # noqa: F841
    n_obs = len(obs_vals)
    mats = [
        np.zeros((n_obs, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    for i, obs in enumerate(obs_vals):
        from .factor_utils import get_factor_obs_association_scores

        scores, factors, layers = get_factor_obs_association_scores(model, obs_key, obs)
        for j in range(model.n_layers):
            indices = np.where(np.array(layers) == j)[0]
            mats[j][i] = np.array(scores)[indices]
    return mats


def get_weight_scores(model, obs_key, obs_vals, top_layer=None):
    """Get weight scores for observations and factors."""
    signatures_dict = model.get_signatures_dict()  # noqa: F841
    if top_layer is None:
        top_layer = model.n_layers - 1
    n_obs = len(obs_vals)
    mats = [
        np.zeros((n_obs, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    for i, obs in enumerate(obs_vals):
        from .factor_utils import get_factor_obs_weight_scores

        scores, factors, layers = get_factor_obs_weight_scores(model, obs_key, obs)
        for j in range(model.n_layers):
            indices = np.where(np.array(layers) == j)[0]
            mats[j][i] = np.array(scores)[indices]
    return mats


def get_prob_scores(model, obs_key, obs_vals):
    """Mean per-cell factor probability per observation category.

    Uses ``adata.obsm['X_<layer_name>_probs']`` (from [`annotate_adata`][scdef.scDEF.annotate_adata] /
    [`normalize_cellscores`][scdef.scDEF.normalize_cellscores]). Rows of each matrix are cells, columns align
    with ``model.factor_names[layer]``.
    """
    n_obs = len(obs_vals)
    mats = [
        np.zeros((n_obs, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    for layer_idx in range(model.n_layers):
        layer_name = model.layer_names[layer_idx]
        key = f"X_{layer_name}_probs"
        if key not in model.adata.obsm:
            raise KeyError(
                f"Missing {key} in adata.obsm. Run model.annotate_adata() (or "
                "model.fit with annotate=True) so per-cell factor probabilities exist."
            )
        arr = np.asarray(model.adata.obsm[key], dtype=float)
        n_fac = len(model.factor_names[layer_idx])
        if arr.shape[1] != n_fac:
            raise ValueError(
                f"{key} has {arr.shape[1]} columns but layer {layer_idx} has {n_fac} factors."
            )

    obs_arr = model.adata.obs[obs_key].to_numpy()
    for i, obs_val in enumerate(obs_vals):
        mask = obs_arr == obs_val
        if not np.any(mask):
            continue
        for layer_idx in range(model.n_layers):
            layer_name = model.layer_names[layer_idx]
            probs = np.asarray(model.adata.obsm[f"X_{layer_name}_probs"], dtype=float)
            mats[layer_idx][i, :] = np.mean(probs[mask], axis=0)
    return mats


def get_score_means(model, obs_key, obs_vals):
    """Mean raw cell-factor score per observation category.

    Uses ``adata.obsm['X_<layer>']`` (unnormalised cell-factor scores from
    [`annotate_adata`][scdef.scDEF.annotate_adata]).  This is the obs-averaged analogue of
    ``obs_cell_factor_heatmap(values="score")``.

    Values are *not* bounded to [0, 1].
    """
    n_obs = len(obs_vals)
    mats = [
        np.zeros((n_obs, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    for layer_idx in range(model.n_layers):
        layer_name = model.layer_names[layer_idx]
        key = f"X_{layer_name}"
        if key not in model.adata.obsm:
            raise KeyError(
                f"Missing {key} in adata.obsm. Run model.annotate_adata() (or "
                "model.fit with annotate=True) so per-cell factor scores exist."
            )
        arr = np.asarray(model.adata.obsm[key], dtype=float)
        n_fac = len(model.factor_names[layer_idx])
        if arr.shape[1] != n_fac:
            raise ValueError(
                f"{key} has {arr.shape[1]} columns but layer {layer_idx} has {n_fac} factors."
            )

    obs_arr = model.adata.obs[obs_key].to_numpy()
    for i, obs_val in enumerate(obs_vals):
        mask = obs_arr == obs_val
        if not np.any(mask):
            continue
        for layer_idx in range(model.n_layers):
            layer_name = model.layer_names[layer_idx]
            scores = np.asarray(model.adata.obsm[f"X_{layer_name}"], dtype=float)
            mats[layer_idx][i, :] = np.mean(scores[mask], axis=0)
    return mats


def get_soft_prec_scores(model, obs_key, obs_vals, eps=1e-12):
    """Soft precision: fraction of each factor's total soft mass in an obs category.

    For factor *F* and obs value *V*:

        soft_prec(F, V) = sum(p_{iF} for i in V) / sum(p_{iF} for all i)

    where ``p`` is the row-normalised ``X_<layer>_probs``.  A value of 0.5
    means the factor's soft mass is evenly split; values near 1.0 mean the
    factor is almost exclusively used by *V*-cells.  Unlike ``weights``
    (soft F1), this is **not** penalised by low recall, so even a low-ARD
    background factor that is biased towards one batch will score high.
    """
    n_obs = len(obs_vals)
    mats = [
        np.zeros((n_obs, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    for layer_idx in range(model.n_layers):
        layer_name = model.layer_names[layer_idx]
        key = f"X_{layer_name}_probs"
        if key not in model.adata.obsm:
            raise KeyError(
                f"Missing {key} in adata.obsm. Run model.annotate_adata() (or "
                "model.fit with annotate=True) so per-cell factor probabilities exist."
            )
        probs = np.asarray(model.adata.obsm[key], dtype=float)
        n_fac = len(model.factor_names[layer_idx])
        if probs.shape[1] != n_fac:
            raise ValueError(
                f"{key} has {probs.shape[1]} columns but layer {layer_idx} has {n_fac} factors."
            )
        total_mass = probs.sum(axis=0)  # (n_factors,)
        obs_arr = model.adata.obs[obs_key].to_numpy()
        for i, obs_val in enumerate(obs_vals):
            mask = obs_arr == obs_val
            if not np.any(mask):
                continue
            obs_mass = probs[mask].sum(axis=0)
            mats[layer_idx][i, :] = obs_mass / np.clip(total_mass, eps, None)
    return mats


def get_signature_scores(model, obs_key, obs_vals, markers, top_genes=10):
    """Get signature scores for observations and factors.

    For each annotation value and factor, the F1 score of the factor's top ``top_genes``
    signature genes against the value's marker genes (``score_utils.score_signature``):
    true positives are its markers in the signature, false positives are signature genes
    that are markers of another value but not of this one, and false negatives are its
    markers missing from the signature. Signature genes that mark no value do not count.
    """
    from ..tools.factor import get_stored_confident_signatures

    signatures_by_layer = {
        layer_idx: get_stored_confident_signatures(
            model, layer_idx=layer_idx, max_genes=top_genes
        )
        for layer_idx in range(model.n_layers)
    }
    n_obs = len(obs_vals)
    mats = [
        np.zeros((n_obs, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    for i, obs in enumerate(obs_vals):
        # An annotation value with no marker list -- a NaN from unannotated cells,
        # or simply a category the user did not supply markers for -- leaves this
        # row at zero rather than raising KeyError.
        if obs not in markers:
            continue
        markers_type = markers[obs]
        # The marker genes of the other annotation values, less those that also mark this
        # one: a signature gene among them is a false positive.
        nonmarkers_type = sorted(
            {gene for other, genes in markers.items() if other != obs for gene in genes}
            - set(markers_type)
        )
        for layer_idx in range(model.n_layers):
            for j, factor_name in enumerate(model.factor_names[layer_idx]):
                signature = signatures_by_layer[layer_idx].get(factor_name, [])[
                    :top_genes
                ]
                mats[layer_idx][i, j] = score_utils.score_signature(
                    signature, markers_type, nonmarkers_type
                )
    return mats


def get_correlations(model, obs_key, top_layer=None):
    """Get correlations between factors and observation values."""
    if top_layer is None:
        top_layer = model.n_layers - 1
    mats = [
        np.zeros((1, len(model.factor_names[idx]))) for idx in range(model.n_layers)
    ]
    from .factor_utils import get_factor_obs_correlations

    corrs, factors, layers = get_factor_obs_correlations(model, obs_key)
    for j in range(model.n_layers):
        indices = np.where(np.array(layers) == j)[0]
        mats[j][0] = np.array(corrs)[indices]
    return mats


def prepare_obs_factor_scores(
    model, obs_keys, get_scores_func, hierarchy=None, normalize=True, **kwargs
):
    """Prepare observation-factor scores for plotting."""
    if not isinstance(obs_keys, list):
        obs_keys = [obs_keys]

    factors = [model.factor_names[idx] for idx in range(model.n_layers)]
    flat_list = [item for sublist in factors for item in sublist]
    n_factors = len(flat_list)  # noqa: F841

    obs_mats = dict()
    obs_joined_mats = dict()
    obs_clusters = dict()
    obs_vals_dict = dict()
    for idx, obs_key in enumerate(obs_keys):
        obs_vals = model.adata.obs[obs_key].unique().tolist()

        # Don't keep non-hierarchical levels
        if idx > 0 and hierarchy is not None:
            obs_vals = [val for val in obs_vals if len(hierarchy[val]) > 0]

        obs_vals_dict[obs_key] = obs_vals
        n_obs = len(obs_vals)  # noqa: F841

        mats = get_scores_func(model, obs_key, obs_vals, **kwargs)

        if "total" in kwargs:
            if kwargs["total"]:
                normalize = False

        if np.max(mats[-1]) > 1.0 and normalize:
            for i in range(len(mats)):
                # A layer where no factor scores against any annotation is all
                # zeros; dividing by its max would fill the matrix with NaN.
                layer_max = np.max(mats[i])
                if layer_max > 0:
                    mats[i] = mats[i] / layer_max

        # Cluster rows across columns in all mats
        joined_mats = np.hstack(mats)
        # `pdist` raises on non-finite input, which unannotated cells and empty
        # layers can produce upstream. Ward also needs at least two rows to build
        # a linkage, so a single annotation value keeps its natural order.
        finite_mats = np.nan_to_num(joined_mats, nan=0.0, posinf=0.0, neginf=0.0)
        if finite_mats.shape[0] < 2:
            hclust_index = np.arange(finite_mats.shape[0])
        else:
            Z = ward(pdist(finite_mats))
            hclust_index = leaves_list(Z)

        obs_mats[obs_key] = mats
        obs_joined_mats[obs_key] = joined_mats
        obs_clusters[obs_key] = hclust_index
    return obs_mats, obs_clusters, obs_vals_dict


def cache_obs_factor_scores(
    model,
    obs_keys: Sequence[str],
    mode: Literal["f1", "fracs", "weights", "prob", "soft_prec", "score"],
    obs_mats: Dict[str, list],
    obs_clusters: Dict[str, np.ndarray],
    obs_vals_dict: Dict[str, list],
) -> None:
    """Store obs-factor score matrices in ``model.adata.uns``.

    Cached payload schema:
    ``model.adata.uns["obs_scores"][mode]["obs_keys"][obs_key]`` with
    per-layer score matrices (rows=obs values, cols=factors), row clusters,
    factor names and metadata.
    """
    if not isinstance(obs_keys, list):
        obs_keys = list(obs_keys)

    fit_rev = int(getattr(model, "_fit_revision", 0))
    root = model.adata.uns.setdefault("obs_scores", {})
    mode_cache: Dict[str, Any] = root.get(mode, {})
    if int(mode_cache.get("fit_revision", -1)) != fit_rev:
        mode_cache = {"fit_revision": fit_rev, "obs_keys": {}}

    for obs_key in obs_keys:
        layer_payload: Dict[str, Any] = {}
        mats = obs_mats[obs_key]
        for layer_idx, mat in enumerate(mats):
            layer_payload[str(int(layer_idx))] = {
                "layer_name": model.layer_names[layer_idx],
                "factor_names": list(model.factor_names[layer_idx]),
                "scores": np.asarray(mat, dtype=float).tolist(),
            }
        mode_cache["obs_keys"][obs_key] = {
            "obs_values": list(obs_vals_dict[obs_key]),
            "cluster_order": np.asarray(obs_clusters[obs_key], dtype=int).tolist(),
            "layers": layer_payload,
        }

    root[mode] = mode_cache
    model.adata.uns["obs_scores"] = root


def prepare_continuous_factor_scores(model, obs_keys, get_scores_func, **kwargs):
    """Prepare continuous observation-factor scores for plotting."""
    if not isinstance(obs_keys, list):
        obs_keys = [obs_keys]

    obs_mats = dict()
    for idx, obs_key in enumerate(obs_keys):
        mats = get_scores_func(model, obs_key, **kwargs)
        obs_mats[obs_key] = mats
    return obs_mats


def prepare_pathway_factor_scores(
    model,
    pathways,
    top_genes=20,
    source="source",
    target="target",
    method="ora",  # or gsea
    z_score=True,
    **kwargs,
):
    """Prepare pathway-factor scores for plotting."""
    factors = [model.factor_names[idx] for idx in range(model.n_layers)]
    flat_list = [item for sublist in factors for item in sublist]
    n_factors = len(flat_list)  # noqa: F841

    obs_mats = dict()
    obs_joined_mats = dict()
    obs_clusters = dict()
    obs_vals_dict = dict()
    obs_vals_dict["Pathway"] = pathways[source].unique().tolist()

    n_pathways = len(obs_vals_dict["Pathway"])

    mats = []
    for layer in range(len(model.factor_names)):
        _n_factors = len(model.factor_names[layer])
        factor_vals = np.zeros((n_pathways, _n_factors))
        for i, factor in enumerate(model.factor_names[layer]):
            df = sc.get.rank_genes_groups_df(
                model.adata,
                group=factor,
                key=f"{model.layer_names[layer]}_signatures",
            )
            df = df.set_index("names")
            df = df.iloc[:top_genes]
            if method == "ora":
                res = decoupler.get_ora_df(
                    df, net=pathways, source=source, target=target, verbose=False
                )
                score = "Combined score"
                for term in res["Term"]:
                    term_idx = np.where(np.array(obs_vals_dict["Pathway"]) == term)[0]
                    factor_vals[term_idx, i] = res.loc[res["Term"] == term][
                        score
                    ].values[0]
            elif method == "gsea":
                res = decoupler.get_gsea_df(
                    df,
                    "scores",
                    net=pathways,
                    source=source,
                    target=target,
                    verbose=False,
                )
                score = "FDR p-value"
                for term in res["Term"]:
                    term_idx = np.where(np.array(obs_vals_dict["Pathway"]) == term)[0]
                    factor_vals[term_idx, i] = -np.log10(
                        res.loc[res["Term"] == term][score].values[0] + 1e-10
                    )

            if z_score:
                # Compute z-scores
                den = np.std(factor_vals, axis=0)
                den[den == 0] = 1e6
                factor_vals = (factor_vals - np.mean(factor_vals, axis=0)) / den[
                    None, :
                ]
        mats.append(factor_vals)

    # Cluster rows across columns in all mats
    joined_mats = np.hstack(mats)
    Z = ward(pdist(joined_mats))
    hclust_index = leaves_list(Z)

    obs_mats["Pathway"] = mats
    obs_joined_mats["Pathway"] = joined_mats
    obs_clusters["Pathway"] = hclust_index
    return obs_mats, obs_clusters, obs_vals_dict, joined_mats
