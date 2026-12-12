"""How each method mixes the patients of the colorectal data, within the tumour cells and within the shared cell types.

two_views: per method, the adjusted Rand index between the patients and the Leiden clusters of its representation
(nSBM: its finest level) within the tumour cells and within each shared cell type; scDEF is the model with batch
annotations and its decomposition.
levels: the patient purity of the groups of tumour cells at the finest level of each method and at its level with the
number of groups closest to layer 1 of the decomposition; for the decomposition, its layers 0 and 1.
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402

from _benchmark import figures_crc as crc  # noqa: E402

cfg, scoring = sm.params.cfg, sm.params.scoring
a = crc.load_data(sm.input.benchmark_input, sm.input.data)
obs_names = list(a.obs_names.astype(str))
tumour = crc.tumour_mask(a.obs, cfg["tumour_types"])
ctype = crc.shared_type(a.obs, cfg["shared_types"])
types = list(cfg["shared_types"].values())
pat = crc.patients(a.obs)
res = float(cfg["resolution"])

two_views, levels = {}, {}
for meth, d in sm.params.method_dirs.items():
    lv = crc.method_levels(d, obs_names)
    if meth == "nSBM":
        cl = lv[0]
    else:
        cl = crc.leiden(meth, np.load(os.path.join(d, "latent0.npy")), scoring, res)
    two_views[meth] = crc.patient_ari(cl, pat, tumour, ctype, types)
    print(meth, two_views[meth], flush=True)

scdef_models = dict(scDEF=fc.load(sm.input.batch, None, None, adata=a),
                    scDEF_decomposed=fc.load(sm.input.decomposed, None, "decomposed", adata=a))
for label, m in scdef_models.items():
    two_views[label] = crc.patient_ari(crc.leiden(label, m.adata.obsm["X_L0"], scoring, res), pat, tumour, ctype, types)
    two_views[label]["layer_sizes"] = [len(f) for f in m.factor_names]
    print(label, two_views[label], flush=True)

dec = scdef_models["scDEF_decomposed"]
target = len(dec.factor_names[1])
for meth in cfg["purity_methods"]:
    lv = crc.method_levels(sm.params.method_dirs[meth], obs_names)
    sizes = [len(np.unique(g)) for g in lv]
    fine, coarse = crc.fine_coarse(sizes, target)
    levels[meth] = dict(n_groups=[sizes[fine], sizes[coarse]],
                        patient_purity=[crc.purity(lv[i][tumour], pat[tumour]) for i in (fine, coarse)])
levels["scDEF_decomposed"] = dict(n_groups=[len(dec.factor_names[0]), target],
                                  patient_purity=[crc.purity(crc.layer_groups(dec, k)[tumour], pat[tumour])
                                                  for k in (0, 1)])

fc.write_json(dict(two_views=two_views, levels=levels,
                   cells=dict(tumour=int(tumour.sum()), shared={t: int((ctype == t).sum()) for t in types}),
                   resolution=res), sm.output.measures)
print("wrote", sm.output.measures)
