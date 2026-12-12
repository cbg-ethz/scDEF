"""Supplementary figure pbmcs3k_iscdef: informed scDEF (iscDEF) on the 3k PBMCs.

A, B: marker sets for the nine annotated cell types at layer 0; iscDEF learns the hierarchy above.
C, D: marker sets for T cells, monocytes and B cells at layer 2; iscDEF learns the states below.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from scdef.utils import data_utils  # noqa: E402

from _benchmark import figures_pbmc, graphs  # noqa: E402

TYPES = list(sm.params.cfg["types"])
KINDS = (("resolved", "iscdef_resolved", sm.input.resolved,
          "Marker sets for the nine annotated cell types, at layer 0"),
         ("coarse", "iscdef_coarse", sm.input.coarse, "Marker sets for T cells, monocytes and B cells, at layer 2"))
fc.apply_batch_style()

fig = plt.figure(figsize=(7.2, 6.6))
G = GridSpec(2, 2, figure=fig, width_ratios=[1.3, 1], hspace=0.5, wspace=0.12, left=0.12, right=0.99, top=0.95,
             bottom=0.08)
numbers, letters = {}, []
for r, (name, kind, token, title) in enumerate(KINDS):
    m = figures_pbmc.annotate_3k(fc.load(token, sm.input.data, kind), TYPES)
    f1 = data_utils.get_assignment_scores(m, "Cell types", TYPES)
    ax = figures_pbmc.score_blocks(fig, G[r, 0], m, f1, "F1", "viridis", TYPES)
    letters.append((ax, "AC"[r]))
    # no row titles; the caption describes A, B and C, D
    axg = fig.add_subplot(G[r, 1])
    graphs.hierarchy_panel(axg, m, size="6,5.5!", fontsize="10", pad=0.3, wrap=True, tree=True)   # tree edges, as supp_pbmcs3k A
    letters.append((axg, "BD"[r]))
    numbers[name] = dict(layer_names=list(m.layer_names), layer_sizes=[len(f) for f in m.factor_lists],
                         best_f1_per_type={m.layer_names[k]: dict(zip(TYPES, np.round(np.nanmax(f1[k], axis=1),
                                                                                       2).tolist()))
                                           for k in figures_pbmc.shown_layers(m)})
for a, letter in letters:
    bb = a.get_position()
    fig.text(max(bb.x0 - 0.1, 0.005) if letter in "AC" else bb.x0, bb.y1 + 0.01, letter,
             fontsize=10, fontweight="bold", va="bottom")
fc.save(fig, sm.output.pdf, sm.output.png, dpi=400)
fc.write_json(numbers, sm.output.numbers)
print("wrote", sm.output.pdf)
