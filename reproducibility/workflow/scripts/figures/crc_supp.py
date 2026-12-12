"""Supplementary figures supp_crc_programmes and supp_crc_nontumour: the decomposition of the colorectal data with
layer 2 fixed, drawn by scd.pl.programmes up to layer 2.

supp_crc_programmes: the tumour cells, grouped by patient. supp_crc_nontumour: the T, B, myeloid and stromal cells,
grouped by cell type and balanced over the patients, ordered by hierarchical clustering within a cell type, with a
patient strip in the colours of supp_crc_programmes and each node of the hierarchy split by patient.
The numbers: the factors of the tumour branch and the patients of their tumour cells, the rows of supp_crc_nontumour,
and which factors are patient-specific (the rule of the HGSOC data, counted over the tumour cells for the factors of
the tumour branch and over the shared cell types for the others).
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import re  # noqa: E402

import matplotlib.legend  # noqa: E402
import matplotlib.patches  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scdef as scd  # noqa: E402
from _benchmark import figures_crc as crc  # noqa: E402
from _benchmark import style  # noqa: E402

cfg, pcfg = sm.params.cfg, sm.params.cfg["programmes"]
TUMOUR_PATIENT = "Tumour cells of patient"
SHARED_TYPE = "cell type"
TYPE_COLORS = ["#3a3a3a", "#7a7a7a", "#b0b0b0", "#dcdcdc"]
CBAR = "normalized L0 weight"


def strip_counts(fig):
    """The legends without the number of cells of each group ("SMC15 (200)" -> "SMC15")."""
    for ax in fig.axes:
        for leg in [ax.get_legend()] + [a for a in ax.artists if isinstance(a, matplotlib.legend.Legend)]:
            for t in (leg.get_texts() if leg is not None else []):
                t.set_text(re.sub(r" \([\d,]+\)$", "", t.get_text()))


def tumour_programmes(dec, tumour, names, pcol):
    obs = dec.adata.obs
    obs[TUMOUR_PATIENT] = pd.Categorical(np.where(tumour, obs[crc.PATIENT].astype(str).to_numpy(), None),
                                         categories=names)
    dec.adata.uns[f"{TUMOUR_PATIENT}_colors"] = [pcol[p] for p in names]
    fig = scd.pl.programmes(dec, TUMOUR_PATIENT, top_layer=int(pcfg["top_layer"]), n_genes=int(pcfg["n_genes"]),
                            show=False, colorbar_label=CBAR)
    strip_counts(fig)
    return fig


def shared_programmes(dec, ctype, names, pcol):
    obs = dec.adata.obs
    types = list(cfg["shared_types"].values())
    obs[SHARED_TYPE] = pd.Categorical(ctype, categories=types)
    dec.adata.uns[f"{SHARED_TYPE}_colors"] = TYPE_COLORS
    obs["patient"] = pd.Categorical(obs[crc.PATIENT].astype(str).to_numpy(), categories=names)
    dec.adata.uns["patient_colors"] = [pcol[p] for p in names]
    fig = scd.pl.programmes(dec, SHARED_TYPE, groups=types, top_layer=int(pcfg["top_layer"]),
                            n_genes=int(pcfg["n_genes"]), show=False, balance_by="patient", annotate=["patient"],
                            cell_order="cluster", pie_by="patient", max_cells_per_group=int(pcfg["max_cells_per_type"]),
                            strip_labels=[SHARED_TYPE, "patient"], colorbar_label=CBAR, legend=False)
    # the cell types above the strips, the patients below the colour bar
    strip = next(ax for ax in fig.axes if any(t.get_text() == SHARED_TYPE for t in ax.texts))
    bb = strip.get_position()
    fig.legend(handles=[matplotlib.patches.Patch(color=c, label=t) for t, c in zip(types, TYPE_COLORS)],
               loc="lower center", bbox_to_anchor=((bb.x0 + bb.x1) / 2, bb.y1 + 0.005), ncol=len(types),
               frameon=False, fontsize=6.5, handlelength=1.0, handleheight=0.8, columnspacing=1.2)
    cbb = next(ax for ax in fig.axes if ax.get_xlabel() == CBAR).get_position()
    fig.legend(handles=[matplotlib.patches.Patch(color=pcol[p], label=p) for p in names], title="patient",
               title_fontsize=6.0, loc="upper center", bbox_to_anchor=((bb.x0 + bb.x1) / 2, cbb.y0 - 0.06), ncol=12,
               frameon=False, fontsize=5.6, handlelength=1.0, handleheight=0.8, columnspacing=0.8)
    return fig


def shown_rows(fig, dec, shared):
    """Per L0 factor drawn as a row: its shared cells, their most common cell type and patient."""
    obs = dec.adata.obs
    rows = [t.get_text().split()[0] for ax in fig.axes for t in ax.get_yticklabels() if t.get_text().startswith("L0_")]
    l0 = crc.layer_groups(dec, 0)
    out = dict(n_cells=int(shared.sum()), n_cells_by_type=obs[SHARED_TYPE].value_counts().astype(int).to_dict(),
               rows=[])
    for f in dict.fromkeys(rows):
        m = (l0 == f) & shared
        share = obs[crc.PATIENT][m].astype(str).value_counts(normalize=True)
        typ = obs[SHARED_TYPE][m].astype(str).value_counts(normalize=True)
        out["rows"].append(dict(factor=f, n_cells=int(m.sum()), top_type=typ.index[0] if len(typ) else None,
                                top_type_fraction=round(float(typ.iloc[0]), 3) if len(typ) else None,
                                top_patient_fraction=round(float(share.iloc[0]), 3) if len(share) else None,
                                patients_over_5pct=int((share > 0.05).sum()),
                                patients_with_cells=int((share > 0).sum())))
    return out


def branch_rows(dec, tumour, branch):
    """Per layer of the tumour branch, each factor's tumour cells and their most common patient."""
    obs = dec.adata.obs
    out = {}
    for k in (2, 1, 0):
        col = crc.layer_groups(dec, k)
        rows = []
        for f in branch[k]:
            m = (col == f) & tumour
            if m.sum() == 0:
                rows.append(dict(factor=f, n_tumour_cells=0))
                continue
            share = obs[crc.PATIENT][m].astype(str).value_counts(normalize=True)
            rows.append(dict(factor=f, n_tumour_cells=int(m.sum()), top_patient=share.index[0],
                             top_patient_fraction=round(float(share.iloc[0]), 3),
                             patients_over_5pct=int((share > 0.05).sum())))
        out[dec.layer_names[k]] = rows
    return out


style.apply()
a = crc.load_data(sm.input.benchmark_input, sm.input.data)
dec = fc.load(sm.input.decomposed, None, "decomposed", adata=a)
obs = dec.adata.obs
tumour = crc.tumour_mask(obs, cfg["tumour_types"])
ctype = crc.shared_type(obs, cfg["shared_types"])
shared = pd.notna(ctype)
names = sorted(pd.unique(obs[crc.PATIENT].astype(str)))
pcol = crc.patient_colors(names)
obs[crc.PATIENT] = pd.Categorical(obs[crc.PATIENT].astype(str).to_numpy(), categories=names)
dec.adata.uns[f"{crc.PATIENT}_colors"] = [pcol[p] for p in names]
scd.tl.set_confident_signatures(dec)
branch = crc.tumour_branch(dec, tumour)
rule = sm.params.patient_rule

fig = tumour_programmes(dec, tumour, names, pcol)
fc.save(fig, sm.output.programmes_pdf, sm.output.programmes_png, dpi=300, bbox_inches="tight")
fc.write_json(dict(tumour_l2=branch[2][0], n_tumour_cells=int(tumour.sum()), layers=branch_rows(dec, tumour, branch),
                   patient_specific={dec.layer_names[k]: crc.patient_specific(dec, tumour, branch[k], rule, k)
                                     for k in (1, 0)}),
              sm.output.programmes_numbers)

fig = shared_programmes(dec, ctype, names, pcol)
fc.save(fig, sm.output.nontumour_pdf, sm.output.nontumour_png, dpi=300, bbox_inches="tight")
other = {k: [f for f in dec.factor_names[k] if f not in set(branch[k])] for k in (1, 0)}
fc.write_json(dict(shown_rows(fig, dec, shared),
                   patient_specific={dec.layer_names[k]: crc.patient_specific(dec, shared, other[k], rule, k)
                                     for k in (1, 0)}),
              sm.output.nontumour_numbers)
print("wrote", sm.output.programmes_pdf, sm.output.nontumour_pdf)
