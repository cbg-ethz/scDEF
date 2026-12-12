"""Paths in the hierarchy (Methods, "Paths in the hierarchy"):
diffusion pseudotime on the cells of a path, against which a path's positions are compared."""
import numpy as np


def dpt(m, mask, src_mask, n_top_genes=2000, n_comps=30, n_neighbors=15):
    """Diffusion pseudotime of the cells in ``mask``, rooted at the source cell at the source end of the first
    diffusion component."""
    import scanpy as sc
    a = m.adata[mask].copy()
    if "counts" in a.layers:
        a.X = a.layers["counts"].copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=min(n_top_genes, a.n_vars))
    a = a[:, a.var["highly_variable"]].copy()
    sc.pp.pca(a, n_comps=n_comps)
    sc.pp.neighbors(a, n_neighbors=n_neighbors, n_pcs=n_comps)
    sc.tl.diffmap(a)
    dc1 = a.obsm["X_diffmap"][:, 1]
    s = src_mask[mask]
    src_low = np.median(dc1[s]) < np.median(dc1[~s])
    idx = np.where(s)[0]
    a.uns["iroot"] = int(idx[np.argmin(dc1[idx])] if src_low else idx[np.argmax(dc1[idx])])
    sc.tl.dpt(a)
    return a.obs["dpt_pseudotime"].to_numpy()


def ancestor_covers_all(m, apex):
    """Whether ``apex`` is the strongest-parent ancestor of every layer-0 factor, and of how many.

    Private package API (scdef.tools.trajectory._ancestor_slot, _strongest_parent_maps)."""
    from scdef.tools.trajectory import _ancestor_slot, _strongest_parent_maps
    layer = int(next(k for k in range(m.n_layers) if apex in m.factor_names[k]))
    slot = m.factor_names[layer].index(apex)
    pm = _strongest_parent_maps(m)
    below = [_ancestor_slot(pm, 0, i, layer) == slot for i in range(len(m.factor_names[0]))]
    return bool(all(below)), int(sum(below))
