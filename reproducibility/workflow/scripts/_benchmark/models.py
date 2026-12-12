"""Loading a fitted scDEF model with the data it was fitted on."""
import json
import os

import anndata as ad

from . import data

DECOMPOSITION_TOP_LAYER = 2   # the anchor of every decomposition in the paper (config: decomposition.top_layer)


def read_prepared(path):
    return data.dense_counts(ad.read_h5ad(path))


def load(model_dir, prepared, kind=None, top_layer=DECOMPOSITION_TOP_LAYER):
    """The model in ``model_dir`` with the prepared AnnData attached (a path or an AnnData).

    Decompositions saved before models recorded their anchor layer get it here, as the figure scripts of the paper
    did.
    """
    import scdef as scd
    a = read_prepared(prepared) if isinstance(prepared, str) else prepared
    m = scd.scDEF.load(model_dir, adata=a.copy())
    is_decomposed = kind == "decomposed" or os.path.basename(os.path.dirname(os.path.dirname(
        os.path.abspath(model_dir)))) == "decomposed"
    if is_decomposed and getattr(m, "decomposition_top_layer", None) is None:
        m.decomposition_top_layer = int(top_layer)
        m.annotate_adata()
    elif "L0" not in m.adata.obs:
        m.annotate_adata()
    return m


def fit_log(model_dir):
    """The fits.json next to a kept model (results/fits/<data>/<kind>/best/)."""
    return json.load(open(os.path.join(os.path.dirname(os.path.abspath(model_dir)), "fits.json")))
