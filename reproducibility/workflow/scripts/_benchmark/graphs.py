"""Hierarchy drawings, all made by the package (``scd.pl.make_graph``) and rendered with Graphviz.

Graphviz is the system ``dot`` (2.43.0 made the paper's trees); the conda environment has none.
"""
import os
import re
import tempfile

import matplotlib.pyplot as plt


def render_into(ax, g, size, dpi="300", anchor="N"):
    """Render a graph to PNG at a fixed size and draw it into ``ax``, on a transparent background, so
    that no box shows around the graph in a PDF."""
    g.format = "png"
    g.graph_attr.update(dpi=dpi, ratio="fill", size=size, bgcolor="transparent")
    with tempfile.TemporaryDirectory() as d:
        ax.imshow(plt.imread(g.render(os.path.join(d, "g"), cleanup=True)))
    if anchor:
        ax.set_anchor(anchor)
    ax.axis("off")


def render_pdf(g, pdf_path):
    """Render a graph to the declared PDF output."""
    g.format = "pdf"
    stem = pdf_path[:-4] if pdf_path.endswith(".pdf") else pdf_path
    return g.render(stem, cleanup=True)


def radial(g, m, root_point=True):
    """Lay a graph out radially around the root (Graphviz twopi). The root is drawn as a small black point, not as a
    node of the hierarchy with every cell."""
    root = str(m.factor_names[-1][0])
    g.engine = "twopi"
    g.graph_attr.update(root=root, ranksep="0.9", overlap="false")
    if root_point:
        # a later node statement overrides the attributes that make_graph gave the root (pie wedges, size, label)
        g.node(root, label="", xlabel="", shape="point", width="0.12", height="0.12", fixedsize="true",
               style="filled", fillcolor="black", color="black")
    return g


def radial_tree(m, **kw):
    """The extracted tree (strongest parent, single-child chains merged; Methods), drawn radially."""
    import scdef as scd
    g = scd.pl.make_graph(m, hierarchy=scd.tl.get_hierarchy(m, simplified=True), show_signatures=False,
                          n_cells=True, show_label=False, **kw)
    return radial(g, m)


_LABEL = re.compile(r'\[label=("([^"]*)"|[^ \]]+)')


def _two_lines(name, width=6):
    """A factor name longer than ``width`` on two lines: at its first space ('Memory', 'CD4 T') or before its layer
    ('Mono_', 'L0_2'); other names unchanged."""
    if len(name) <= width:
        return name
    if " " in name:
        a, b = name.split(" ", 1)
        return f"{a}\\n{b}"
    mm = re.match(r"(.+_)(L\d+_\d+)$", name)
    return f"{mm.group(1)}\\n{mm.group(2)}" if mm else name


def _wrap_label(line):
    mm = _LABEL.search(line)
    if not mm:
        return line
    name = mm.group(2) if mm.group(2) is not None else mm.group(1)
    return line[:mm.start()] + f'[label="{_two_lines(name)}"' + line[mm.end():]


def hierarchy_panel(ax, m, wedged="Cell types", size="14,4.2!", fontsize="14", pad=None, wrap=False, tree=False):
    """The hierarchy at page width: factor names only, node size by number of cells, wedges by type. ``pad`` (inches)
    keeps labels wider than their node inside the drawing, and ``wrap`` puts long names on two lines such that the
    names of neighboring nodes do not overlap. With ``tree``, only the edges of the tree are drawn,
    each factor to its strongest parent with a width by its own weight on that parent, as in the other trees of the
    paper; otherwise every weight between layers is drawn as a fraction of the parent's weight, and the edges to the other
    children of a parent that gives most of its weight to one child are almost invisible."""
    import scdef as scd
    hierarchy = scd.tl.get_hierarchy(m, simplified=False) if tree else None
    g = scd.pl.make_graph(m, hierarchy=hierarchy, wedged=wedged, show_signatures=False, n_cells=True)
    g.format = "png"
    g.graph_attr.update(dpi="300", ratio="fill", size=size, nodesep="0.08")
    if pad is not None:
        g.graph_attr.update(pad=str(pad))
    g.node_attr.update(fontsize=fontsize)
    if wrap:
        g.body = [_wrap_label(line) for line in g.body]
    with tempfile.TemporaryDirectory() as d:
        ax.imshow(plt.imread(g.render(os.path.join(d, "hierarchy"), cleanup=True)))
    ax.axis("off")


def separate_branches(g, hierarchy, tops, margin="10"):
    """Put the factors under each of ``tops`` in an invisible Graphviz cluster, such that dot leaves a gap of about
    ``margin`` points on each side of every branch while the nodes within a branch keep the graph's ``nodesep``."""
    def below(f):
        out = [f]
        for c in hierarchy.get(f, []):
            out += below(c)
        return out
    for top in tops:
        with g.subgraph(name=f"cluster_{top}") as c:
            c.attr(style="invis", margin=str(margin))
            for n in below(top):
                c.node(n)
    return g


def factor_labels(m, key="cell_type", min_share=0.5):
    """'L0_3: CD14+ Mono' where at least ``min_share`` of a factor's cells share one annotation."""
    obs, out = m.adata.obs, {}
    for k, names in enumerate(m.factor_names):
        col = m.layer_names[k]
        if col not in obs:
            continue
        for f in names:
            mk = (obs[col].astype(str) == f).to_numpy()
            if mk.any():
                t = obs.loc[mk, key].value_counts(normalize=True)
                out[f] = f"{f}: {t.index[0]}" if t.iloc[0] >= min_share else f
    return out


def tree_numbers(m, model=None, annotations=None):
    """What a full tree drawing shows, for its numbers file: layer sizes, the cells assigned to each factor, each
    factor's strongest parent and, where drawn, its annotation."""
    import scdef as scd
    obs = m.adata.obs
    cells = {}
    for k, names in enumerate(m.factor_names):
        col = m.layer_names[k]
        if col in obs:
            vc = obs[col].astype(str).value_counts()
            cells.update({str(f): int(vc.get(str(f), 0)) for f in names})
    out = dict(layer_sizes=[len(f) for f in m.factor_lists], n_cells=cells,
               hierarchy={k: list(map(str, v)) for k, v in scd.tl.get_hierarchy(m, simplified=False).items()})
    if model:
        out["model"] = model
    if annotations:
        out["annotations"] = annotations
    return out


def png_of_pdf(pdf, png, dpi=150):
    """A PNG of a one-page PDF (for viewing the full trees), with pdftoppm when available."""
    import shutil
    import subprocess
    if shutil.which("pdftoppm"):
        stem = png[:-4]
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", pdf, stem], check=True)
        return png
    return None

