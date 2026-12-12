"""Transition-path scoring follows the drawn tree.

A transition path goes up from one layer-0 factor to a shared ancestor and down to
another. Its affinity is the fraction of the layer-0 weight of a cell below that ancestor
(strongest-parent chains, as ``make_graph`` draws them), and its position uses only the
two layer-0 endpoints, such that the ancestor does not pull every position to the middle.

Hand-built hierarchy: L0_0, L0_1 and L0_2 under L1_0; L0_3 under L1_1; both under L2_0.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from anndata import AnnData

import scdef as scd


def _model():
    l0 = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # source
            [0.0, 0.0, 1.0, 0.0],  # target
            [0.5, 0.0, 0.5, 0.0],  # halfway
            [0.1, 0.8, 0.1, 0.0],  # intermediate state below the same ancestor
            [0.0, 0.0, 0.0, 1.0],  # other branch
        ]
    )
    l1 = np.array([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1], [0.9, 0.1], [0.1, 0.9]])
    l2 = np.ones((5, 1))
    adata = AnnData(np.zeros((5, 3)))
    adata.obsm["X_L0"], adata.obsm["X_L1"], adata.obsm["X_L2"] = l0, l1, l2
    # (L1, L0). L0_2 also links strongly to L1_1 (2.9, below its 3.0 to L1_0), so the route
    # L0_0-L1_0-L2_0-L1_1-L0_2 has a weight product of 78 against 9 for the direct one.
    w1 = np.array([[3.0, 3.0, 3.0, 0.1], [0.1, 0.1, 2.9, 3.0]])
    w2 = np.array([[3.0, 3.0]])
    return SimpleNamespace(
        n_layers=3,
        layer_names=["L0", "L1", "L2"],
        factor_names=[["L0_0", "L0_1", "L0_2", "L0_3"], ["L1_0", "L1_1"], ["L2_0"]],
        factor_lists=[np.arange(4), np.arange(2), np.arange(1)],
        pmeans={"L1W": w1, "L2W": w2},
        adata=adata,
    )


def test_shortest_path_comes_first():
    m = _model()
    paths = scd.tl.build_transition_paths(
        m, sources=["L0_0"], targets=["L0_2"], max_path_len=7, rel_parent_weight=0.0
    )
    assert [
        "L0_0",
        "L1_0",
        "L2_0",
        "L1_1",
        "L0_2",
    ] in paths  # the higher-product route exists
    assert paths[0] == ["L0_0", "L1_0", "L0_2"]  # but the direct one comes first


def test_paths_rise_then_fall():
    """A transition path never passes through another layer-0 factor: with the default edge
    threshold, L0_2 links to both L1_0 and L1_1, and the undirected route
    L0_0-L1_0-L0_2-L1_1-L0_3 is not returned."""
    m = _model()
    paths = scd.tl.build_transition_paths(
        m, sources=["L0_0"], targets=["L0_3"], max_path_len=7
    )
    assert ["L0_0", "L1_0", "L0_2", "L1_1", "L0_3"] not in paths
    assert paths == [["L0_0", "L1_0", "L2_0", "L1_1", "L0_3"]]
    for p in scd.tl.build_transition_paths(m, max_path_len=7, rel_parent_weight=0.0):
        ls = [int(f.split("_")[0][1:]) for f in p]
        top = int(np.argmax(ls))
        assert all(np.diff(ls[: top + 1]) == 1) and all(np.diff(ls[top:]) == -1)


def test_affinity_and_position_follow_the_tree():
    m = _model()
    scd.tl.build_transition_paths(m, sources=["L0_0"], targets=["L0_2"], max_path_len=3)
    scd.tl.score_paths(m, paths_key="transition_paths")
    aff = m.adata.obsm["transition_paths_affinities"][:, 0]
    pos = m.adata.obsm["transition_paths_positions"][:, 0]
    # every cell below L1_0 belongs to the path, including the intermediate state
    np.testing.assert_allclose(aff[:4], 1.0)
    assert aff[4] == pytest.approx(0.0)
    np.testing.assert_allclose(pos[:3], [0.0, 1.0, 0.5])
    assert pos[3] == pytest.approx(0.5)  # placed by its remaining source/target weight
    assert np.all((aff >= 0) & (aff <= 1))


def test_differentiation_affinity_is_unchanged():
    """The affinity of a differentiation path is the fraction of the total score of the cell on the path."""
    m = _model()
    nodes = ["L2_0", "L1_0", "L0_0"]
    m.adata.uns["dp"] = {
        "paths": [{"path_id": 0, "nodes": nodes, "type": "differentiation"}]
    }
    scd.tl.score_paths(m, paths_key="dp")
    mats = [
        m.adata.obsm[k] / m.adata.obsm[k].sum(1, keepdims=True)
        for k in ("X_L0", "X_L1", "X_L2")
    ]
    s = np.vstack([mats[2][:, 0], mats[1][:, 0], mats[0][:, 0]]).T
    expected_aff = s.sum(1) / sum(x.sum(1) for x in mats)
    np.testing.assert_allclose(m.adata.obsm["dp_affinities"][:, 0], expected_aff)


def test_differentiation_position_leaves_out_the_single_root():
    """On a differentiation path (top to leaf), the position is the mean normalized weight of the cell on the path's
    nodes over the layers with more than one factor (a single root has the same weight for every cell): 1 for a cell entirely on the path, 0 for a cell on another branch, and in between for a cell that leaves
    the path lower down."""
    m = _model()
    m.adata.uns["differentiation_paths"] = {
        "paths": [
            {"path_id": 0, "nodes": ["L2_0", "L1_0", "L0_0"], "type": "differentiation"}
        ]
    }
    scd.tl.score_paths(m, paths_key="differentiation_paths")
    pos = m.adata.obsm["differentiation_paths_positions"][:, 0]
    l0 = m.adata.obsm["X_L0"] / m.adata.obsm["X_L0"].sum(1, keepdims=True)
    l1 = m.adata.obsm["X_L1"] / m.adata.obsm["X_L1"].sum(1, keepdims=True)
    np.testing.assert_allclose(
        pos, (l0[:, 0] + l1[:, 0]) / 2
    )  # L2 (one factor) left out
    assert pos[0] == pytest.approx(
        0.95
    )  # on the path at both layers (L1_0 0.9, L0_0 1.0)
    assert pos[4] == pytest.approx(0.05)  # other branch
    assert (
        pos[0] > pos[2] > pos[1]
    )  # halfway at layer 0, then the target, which leaves the path there
