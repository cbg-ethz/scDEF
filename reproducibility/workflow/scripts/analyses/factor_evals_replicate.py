"""Replication readout of the programmes (Spectra, Kunes et al. 2024, Figs 4c, 6c): in the 3k, two-donor and interferon PBMCs, does each programme (its top genes
among the genes the two data sets share) have a counterpart in another data set (overlap coefficient), and, for scDEF,
do matched layer-0 factors have matched parents."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402

from _benchmark import analyses_factors as af  # noqa: E402
from _benchmark import models  # noqa: E402

cfg = sm.params.cfg
readout = sm.wildcards.readout
n_top, taus = int(cfg["n_top"]), [float(t) for t in cfg["taus"]]
datas = list(cfg["datasets"])
comps, parents, varsets = {}, {}, {}
for i, data in enumerate(datas):
    inp = ad.read_h5ad(sm.input.benchmark_inputs[i], backed="r")
    obs = list(inp.obs_names)
    a = models.read_prepared(sm.input.data[i])
    if list(a.obs_names) != obs or list(a.var_names) != list(inp.var_names):
        raise RuntimeError(f"{data}: the prepared cells and genes are not the benchmark input's")
    varsets[data] = set(map(str, inp.var_names))
    m = models.load(fc.model_dir(sm.input.models[i]), a, cfg["datasets"][data])
    layers, par = af.scdef_components(m, readout, n_rank=int(sm.params.n_rank))
    del m
    parents[data] = par
    for ln, v in layers.items():
        comps[(data, f"scDEF {ln}")] = v
    for meth, d in zip(cfg["methods"], sm.params.method_dirs[data]):
        comps[(data, af.CLUSTER_METHODS.get(meth, meth))] = af.method_components(d, meth, obs)

methods = sorted({m for _, m in comps})
family = lambda m: "scDEF" if m.startswith("scDEF") else m  # noqa: E731
ovl = lambda x, y: len(x & y) / max(1, min(len(x), len(y)))  # noqa: E731
rows, tree = [], []
for a_ in datas:
    for b in datas:
        if a_ == b:
            continue
        U = varsets[a_] & varsets[b]
        top = lambda gl: [g for g in gl if g in U][:n_top]  # noqa: E731
        for m in methods:
            if (a_, m) not in comps:
                continue
            pool = [c for mm in methods if family(mm) == family(m) and (b, mm) in comps for c in comps[(b, mm)]]
            pool_top = [(lab, set(top(g))) for lab, g, _ in pool]
            for lab, g, _ in comps[(a_, m)]:
                ga = set(top(g))
                ov = [(len(ga & gb) / max(1, min(len(ga), len(gb))), lb) for lb, gb in pool_top]
                o, lb = max(ov)
                rows.append(dict(a=a_, b=b, method=m, component=lab, best_overlap=o, match=lb))
        # hierarchy: matched layer-0 factors with matched parents
        la = {lab: set(top(g)) for lab, g, _ in comps.get((a_, "scDEF L0"), [])}
        lb0 = {lab: set(top(g)) for lab, g, _ in comps.get((b, "scDEF L0"), [])}
        pa = {lab: set(top(g)) for lab, g, _ in comps.get((a_, "scDEF L1"), [])}
        pb = {lab: set(top(g)) for lab, g, _ in comps.get((b, "scDEF L1"), [])}
        for ca, ga in la.items():
            o, cb = max((ovl(ga, gb), cb) for cb, gb in lb0.items())
            if o < float(cfg["child_overlap"]) or ca not in parents[a_] or cb not in parents[b]:
                continue
            par_a, par_b = parents[a_][ca], parents[b][cb]
            best_par = max((ovl(pa[par_a], gp), lab) for lab, gp in pb.items())[1]
            tree.append(dict(a=a_, b=b, child=ca, child_match=cb, child_overlap=o, parent=par_a,
                             parent_of_match=par_b, parent_best_match=best_par, parents_match=best_par == par_b))
df = pd.DataFrame(rows)
df.to_csv(sm.output.components, index=False)
pd.DataFrame(tree).to_csv(sm.output.tree, index=False)
n_pairs = len(datas) * (len(datas) - 1)
g = df.groupby("method")
summ = pd.DataFrame({"components (per data set, mean)": g.size() / n_pairs,
                     "median best overlap": g.best_overlap.median(),
                     **{f"share >= {t}": g.best_overlap.apply(lambda x, t=t: (x >= t).mean()) for t in taus},
                     **{f"replicated >= {t} (per data set, mean)": g.best_overlap.apply(lambda x, t=t: (x >= t).sum()
                                                                                         / n_pairs) for t in taus}})
summ.round(3).to_csv(sm.output.summary)
pd.set_option("display.width", 250)
print(summ.round(2).to_string())
