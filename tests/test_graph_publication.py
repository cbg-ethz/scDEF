"""make_graph and get_hierarchy options for publication trees.

- every edge of a ``hierarchy`` is drawn, at least ``min_edge_width`` wide; its width is the
  child's fraction of its weight to the parent's layer;
- ``drop_factors`` leaves the factors and their edges out of the graph;
- ``get_hierarchy(drop_factors=...)`` accepts dropping whole layers;
- labels use ``fontname`` (default DejaVu Sans; Graphviz otherwise falls back to Times), and the
  genes of node signatures are italic;
- ``edge_color`` colors the edges when ``color_edges=False``, such that a ``path`` stands out;
- ``show_confidences`` prints "stability 0.87" instead of a bare "(0.873)".
"""
import re

import numpy as np
import pytest

scanpy = pytest.importorskip("scanpy")
scd = pytest.importorskip("scdef")


@pytest.fixture(scope="module")
def model():
    """A tiny fitted model with four layers."""
    adata = scanpy.datasets.pbmc3k()[:80].copy()
    adata.X = adata.X.toarray()
    scanpy.pp.filter_genes(adata, min_cells=3)
    adata = adata[:, :120].copy()
    m = scd.scDEF(adata, layer_sizes=[6, 4, 2, 1], seed=1)
    m.fit(n_epoch=5, n_rounds=1)
    scd.tl.factor_diagnostics(
        m
    )  # also builds the confident signatures that node labels read
    return m


def _upper_layers(m, first):
    return [str(f) for i in range(first, m.n_layers) for f in m.factor_names[i]]


def _edges(source):
    """(parent, child, attributes) of every edge statement of a Graphviz source."""
    out = []
    for line in source.splitlines():
        mm = re.match(r'\s*"?([^"\s]+)"?\s*--\s*"?([^"\s\[]+)"?\s*(\[.*\])?', line)
        if mm:
            out.append((mm.group(1), mm.group(2), mm.group(3) or ""))
    return out


def _nodes(source):
    names = set()
    for line in source.splitlines():
        mm = re.match(r'\s*"?([A-Za-z0-9_]+)"?\s*\[', line)
        if mm and "--" not in line and mm.group(1) not in ("graph", "node", "edge"):
            names.add(mm.group(1))
    return names


def test_get_hierarchy_accepts_dropping_whole_layers(model):
    drop = _upper_layers(model, 2)
    h = scd.tl.get_hierarchy(model, simplified=False, drop_factors=drop)
    named = set(h) | {c for kids in h.values() for c in kids}
    assert not named & set(drop)
    # every layer-0 factor still has a parent in layer 1
    children = {c for p in model.factor_names[1] for c in h.get(str(p), [])}
    assert children == {str(f) for f in model.factor_names[0]}


def test_drop_factors_removes_nodes_and_edges(model):
    drop = _upper_layers(model, 2)
    g = scd.pl.make_graph(model, drop_factors=drop, show_signatures=False)
    assert not _nodes(g.source) & set(drop)
    for p, c, _ in _edges(g.source):
        assert p not in drop and c not in drop
    # the kept factors are all there
    assert {str(f) for i in (0, 1) for f in model.factor_names[i]} <= _nodes(g.source)


def test_every_hierarchy_edge_is_drawn_visibly(model):
    h = scd.tl.get_hierarchy(model, simplified=False)
    g = scd.pl.make_graph(model, hierarchy=h, show_signatures=False, min_edge_width=0.5)
    edges = _edges(g.source)
    pairs = {(p, c) for p, kids in h.items() for c in kids}
    assert {(p, c) for p, c, _ in edges} == pairs
    widths = [
        float(re.search(r'penwidth="?([\d.eE+-]+)', a).group(1)) for _, _, a in edges
    ]
    assert min(widths) >= 0.5
    assert max(widths) <= 4.0 + 1e-9


def test_fontname_and_italic_genes(model):
    from scdef.plotting.graph import _format_signature_gene_label

    # the toy fit has no confident genes to show, so the formatter is checked directly
    assert (
        _format_signature_gene_label("CD3E", 10, None)
        == '<FONT POINT-SIZE="10"><I>CD3E</I></FONT>'
    )
    assert "<B><I>CD3E</I></B>" in _format_signature_gene_label("CD3E", 10, {"CD3E"})
    g = scd.pl.make_graph(model, show_signatures=True, top_genes=2)
    assert 'fontname="DejaVu Sans"' in g.source
    g2 = scd.pl.make_graph(model, show_signatures=False, fontname="Helvetica")
    assert "fontname=Helvetica" in g2.source or 'fontname="Helvetica"' in g2.source


def test_edge_color_lets_a_path_stand_out(model):
    h = scd.tl.get_hierarchy(model, simplified=False)
    parent = next(str(p) for p in model.factor_names[1] if h.get(str(p)))
    child = h[parent][0]
    g = scd.pl.make_graph(
        model,
        hierarchy=h,
        show_signatures=False,
        color_edges=False,
        edge_color="#b0b0b0",
        path=[child, parent],
        path_color="black",
    )
    colours = {
        (p, c): (re.search(r'color="?([#\w]+)', a) or [None, None])[1]
        for p, c, a in _edges(g.source)
    }
    assert colours[(parent, child)] in ("#000000", "black")
    others = [v for k, v in colours.items() if k != (parent, child)]
    assert others and all(v == "#b0b0b0" for v in others)


def test_show_confidences_labels_the_stability(model):
    """``show_confidences`` prints each signature's posterior stability as a named value, not a bare number
    in parentheses."""
    # the five-epoch model has no gene above the default confidence of 0.9; admit every strong gene
    scd.tl.set_confident_signatures(model, confidence_threshold=0.01)
    try:
        g = scd.pl.make_graph(
            model, show_signatures=True, top_genes=3, show_confidences=True
        )
        labels = re.findall(r"stability (\d\.\d\d)", g.source)
        assert labels, "no stability printed"
        assert all(0.0 <= float(v) <= 1.0 for v in labels)
        assert not re.search(r"\(\d\.\d{3}\)", g.source)
        plain = scd.pl.make_graph(model, show_signatures=True, top_genes=3)
        assert "stability" not in plain.source
    finally:
        scd.tl.set_confident_signatures(model)


def test_thin_weight_edges_fade_with_their_width():
    """make_graph(edge_opacity=True): an edge thinner than 1 pt is drawn with opacity equal to its width, such that a
    near-zero weight, which viewers draw one pixel wide, does not look like a visible edge.
    """
    from scdef.plotting.graph import _faded_edge_color

    assert _faded_edge_color("#1f77b4", 4.0) == "#1f77b4"  # 1 pt and wider: unchanged
    assert _faded_edge_color("#1f77b4", 0.5) == "#1f77b480"  # half opacity at 0.5 pt
    assert (
        _faded_edge_color(None, 0.0) == "#00000000"
    )  # no color given: black, transparent at 0 pt
    assert _faded_edge_color("not-a-colour", 0.1) == "not-a-colour"
