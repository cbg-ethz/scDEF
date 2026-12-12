"""How much each other method of a real-data benchmark depends on its seed, next to scDEF (rule seed_robustness_score).

Per method and seed: the cell-type ARI as the benchmark computes it (_benchmark.evaluation.protocol_values: KMeans at
k = number of types on the method's representation; nSBM: its level closest to k), and the ARI of each level's
clusters with the cell types. Between every pair of seeds: the ARI of the clusters at every level of the method (the
position in its sweep; nSBM: the index of its saved levels). The level matched to a scDEF layer is the one whose number
of clusters is closest to the layer's (config benchmarks.real.seed_robustness).

scDEF is not refitted: its seeds are those of the kept fit (the per-cell assignments of every seed, as Supplementary
Figure seeds C, and the fit log's layer-0 ARI). Only the kept seed's model is saved, so scDEF's cell-type ARI as the
benchmark computes it exists for the kept seed only (the benchmark's own record).

Methods named in `check_benchmark_seed` are also rerun at the benchmark's seed and compared with the benchmark's run.
"""
import os
import sys

sm = snakemake  # noqa: F821
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = str(int(sm.params.threads))
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, evaluation as E, methods as M  # noqa: E402

io.to_log(sm)
import itertools  # noqa: E402
import re  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score as ari  # noqa: E402

p = sm.params
seeds, bseed, methods, mcfg, scoring = list(p.seeds), int(p.benchmark_seed), list(p.methods), p.methods_cfg, p.scoring
inp = ad.read_h5ad(sm.input.h5ad)
keys = list(p.spec["hierarchy_obs"])
y = inp.obs[keys[0]].astype(str).to_numpy()
pairs_of_seeds = list(itertools.combinations(seeds, 2))
sweeps = {m: mcfg["leiden_sweep"] if s == "leiden" else mcfg["factor_sweep"] for m, s in mcfg["sweep"].items()}
leiden = {m for m, s in mcfg["sweep"].items() if s == "leiden"}
PER_RUN_LEVELS = {"nSBM"}       # levels that are the run's own (no sweep): matched per seed


def closest(sizes, target):
    """Index of the size closest to the target; ties: the finer (first) level."""
    return int(np.argmin([abs(s - target) for s in sizes]))


def summary(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), n=int(len(v)))


def load_run(d):
    run = io.read_json(os.path.join(d, "run.json"))
    if run.get("status") != "ok":
        raise RuntimeError(f"{d}: run status {run.get('status')}: {run.get('error')}")
    raw, _, lat = M.read_outputs(d)
    if list(raw["obs_names"]) != list(inp.obs_names):
        raise ValueError(f"{d}: cells differ from the benchmark input")
    return run, raw, lat


def protocol_ari(method, raw, lat):
    kw = {"levels": raw["assignments"]} if method == "nSBM" else {"latent": lat}
    vals, _, how = E.protocol_values(inp.obs, keys[0], None, method, scoring, **kw)
    return float(vals["Cell Type ARI"]), how


# --------------------------------------------------------------------------- scDEF: the kept fit's seeds
A = pd.read_csv(sm.input.scdef_assignments, index_col=0).astype(str)
A.columns = [re.sub(r"^.*?(seed\d+_)", r"\1", c) for c in A.columns]
A = A.reindex(inp.obs_names)
if A.isna().any().any():
    raise ValueError("scDEF's seed assignments do not cover the benchmark's cells")
sd_seeds = sorted({int(c.split("seed")[1].split("_")[0]) for c in A.columns})
if sorted(sd_seeds) != sorted(seeds):
    raise ValueError(f"scDEF's seeds {sd_seeds} are not the configured seeds {seeds}")
layers = sorted({c.rsplit("_", 1)[1] for c in A.columns}, key=lambda s: int(s[1:]))
# as Supplementary Figure seeds C: the layers every seed has with more than one factor
layers = [ln for ln in layers if all(f"seed{s}_{ln}" in A and A[f"seed{s}_{ln}"].nunique() > 1 for s in seeds)]
fitlog = io.read_json(sm.input.scdef_log)
scores = pd.read_csv(sm.input.scores)
kept_ari = scores.query("method == 'scDEF' and metric == 'Cell Type ARI'")["value"]
scdef = dict(chosen_seed=int(fitlog["chosen_seed"]), layers={},
             ARI_L0_fit_log={int(r["seed"]): float(r["ARI_L0"]) for r in fitlog["seeds"]},
             cell_type_ari_kept_seed=float(kept_ari.iloc[0]) if len(kept_ari) else None,
             note="not refitted; per-seed assignments of the kept fit; the benchmark's cell-type ARI (KMeans on the "
                  "layer-0 weight proportions) exists for the kept seed only, as only its model is saved")
for ln in layers:
    lab = {s: A[f"seed{s}_{ln}"].to_numpy() for s in seeds}
    scdef["layers"][ln] = dict(
        n_clusters={s: int(len(np.unique(lab[s]))) for s in seeds},
        pairs=[float(ari(lab[s], lab[t])) for s, t in pairs_of_seeds],
        vs_cell_types={s: float(ari(y, lab[s])) for s in seeds})
    scdef["layers"][ln]["pairs_summary"] = summary(scdef["layers"][ln]["pairs"])
    scdef["layers"][ln]["target_size"] = float(np.median(list(scdef["layers"][ln]["n_clusters"].values())))

# --------------------------------------------------------------------------- the other methods
out = dict(dataset=sm.wildcards.dataset, seeds=seeds, benchmark_seed=bseed, pairs_of_seeds=pairs_of_seeds,
           cell_types=keys[0], n_types=int(len(np.unique(y))), rerun_threads=int(p.cfg["threads"]),
           matching=("level whose number of clusters is closest to the scDEF layer's (median over seeds; ties: the "
                     "finer level), by sweep position; nSBM per seed"),
           scDEF=scdef, methods={}, check={})
pair_rows, seed_rows = [], []
for ln, r in scdef["layers"].items():
    for (s, t), v in zip(pairs_of_seeds, r["pairs"]):
        pair_rows.append(dict(method="scDEF", level=ln, level_name=f"layer {ln[1:]}", seed_a=s, seed_b=t, ari=v))
    for s in seeds:
        seed_rows.append(dict(method="scDEF", seed=s, readout="ARI vs cell types", level=ln, value=r["vs_cell_types"][s],
                              n_clusters=r["n_clusters"][s]))
for s, v in scdef["ARI_L0_fit_log"].items():
    seed_rows.append(dict(method="scDEF", seed=s, readout="ARI layer 0 vs cell types (fit log)", level="L0", value=v))
seed_rows.append(dict(method="scDEF", seed=scdef["chosen_seed"], readout="Cell Type ARI (benchmark)", level=None,
                      value=scdef["cell_type_ari_kept_seed"]))

for m in methods:
    runs = {s: load_run(p.run_dirs[m][s]) for s in seeds}
    n_levels = {len(raw["assignments"]) for _, raw, _ in runs.values()}
    names = [n for n, _ in E.comparator_levels(m, runs[bseed][1], sweeps, leiden)]
    rec = dict(cell_type_ari={}, levels=[], run_dirs={s: p.run_dirs[m][s] for s in seeds},
               runtime_s={s: runs[s][0].get("runtime_s") for s in seeds},
               threads={s: runs[s][0].get("threads") for s in seeds})
    for s, (_, raw, lat) in runs.items():
        rec["cell_type_ari"][s], how = protocol_ari(m, raw, lat)
        seed_rows.append(dict(method=m, seed=s, readout="Cell Type ARI (benchmark)", level=None,
                              value=rec["cell_type_ari"][s], n_clusters=how["cell_type_clusters"]))
    rec["cell_type_ari_how"] = how["cell_type"] + ", " + how["representation"]
    rec["cell_type_ari_summary"] = summary(list(rec["cell_type_ari"].values()))
    lab = {s: [np.asarray(x).astype(str) for x in raw["assignments"]] for s, (_, raw, _) in runs.items()}
    rec["identical_every_level"] = all(len(lab[s]) == len(lab[bseed]) and all(np.array_equal(a, b) for a, b in
                                                                           zip(lab[s], lab[bseed])) for s in seeds)
    rec["identical_latent"] = all(runs[s][2].shape == runs[bseed][2].shape and np.array_equal(runs[s][2], runs[bseed][2])
                                  for s in seeds)
    for i in range(min(n_levels)):
        lv = dict(index=i, name=names[i] if i < len(names) else f"level {i}",
                  n_clusters={s: int(len(np.unique(lab[s][i]))) for s in seeds},
                  pairs=[float(ari(lab[s][i], lab[t][i])) for s, t in pairs_of_seeds],
                  vs_cell_types={s: float(ari(y, lab[s][i])) for s in seeds})
        lv["pairs_summary"] = summary(lv["pairs"])
        rec["levels"].append(lv)
        for (s, t), v in zip(pairs_of_seeds, lv["pairs"]):
            pair_rows.append(dict(method=m, level=f"position {i}", level_name=lv["name"], seed_a=s, seed_b=t, ari=v,
                                  n_a=lv["n_clusters"][s], n_b=lv["n_clusters"][t]))
        for s in seeds:
            seed_rows.append(dict(method=m, seed=s, readout="ARI vs cell types", level=lv["name"],
                                  value=lv["vs_cell_types"][s], n_clusters=lv["n_clusters"][s]))
    rec["n_levels"] = {s: len(lab[s]) for s in seeds}
    rec["finest"] = dict(level=rec["levels"][0]["name"], pairs=rec["levels"][0]["pairs"],
                         pairs_summary=rec["levels"][0]["pairs_summary"],
                         n_clusters=rec["levels"][0]["n_clusters"])
    # levels matched to scDEF's layers
    rec["matched"] = {}
    for ln, r in scdef["layers"].items():
        target = r["target_size"]
        if m in PER_RUN_LEVELS:
            idx = {s: closest([len(np.unique(x)) for x in lab[s]], target) for s in seeds}
            cl = {s: lab[s][idx[s]] for s in seeds}
            name = "per seed: level " + ", ".join(str(idx[s]) for s in seeds)
        else:
            med = [np.median([len(np.unique(lab[s][i])) for s in seeds]) for i in range(min(n_levels))]
            i = closest(med, target)
            idx = {s: i for s in seeds}
            cl = {s: lab[s][i] for s in seeds}
            name = rec["levels"][i]["name"]
        pr = [float(ari(cl[s], cl[t])) for s, t in pairs_of_seeds]
        rec["matched"][ln] = dict(target_size=target, level=name, index=idx,
                                  n_clusters={s: int(len(np.unique(cl[s]))) for s in seeds}, pairs=pr,
                                  pairs_summary=summary(pr),
                                  vs_cell_types={s: float(ari(y, cl[s])) for s in seeds})
        for (s, t), v in zip(pairs_of_seeds, pr):
            pair_rows.append(dict(method=m, level=f"matched {ln}", level_name=name, seed_a=s, seed_b=t, ari=v,
                                  n_a=len(np.unique(cl[s])), n_b=len(np.unique(cl[t]))))
    out["methods"][m] = rec
    print(f"{m}: cell-type ARI {rec['cell_type_ari']}; identical at every level: {rec['identical_every_level']}; "
          f"finest pairs median {rec['finest']['pairs_summary']['median']:.3f}")

# --------------------------------------------------------------------------- the benchmark's seed, rerun
for m, d in p.check_dirs.items():
    run_b, raw_b, lat_b = load_run(p.run_dirs[m][bseed])
    run_r, raw_r, lat_r = load_run(d)
    la = [np.asarray(x).astype(str) for x in raw_b["assignments"]]
    lb = [np.asarray(x).astype(str) for x in raw_r["assignments"]]
    same_shape = lat_b.shape == lat_r.shape
    out["check"][m] = dict(
        benchmark_run=p.run_dirs[m][bseed], rerun=d, benchmark_threads=run_b.get("threads"),
        rerun_threads=run_r.get("threads"), levels_benchmark=[len(np.unique(x)) for x in la],
        levels_rerun=[len(np.unique(x)) for x in lb],
        identical_every_level=len(la) == len(lb) and all(np.array_equal(a, b) for a, b in zip(la, lb)),
        ari_per_level=[float(ari(a, b)) for a, b in zip(la, lb)],
        latent_max_abs_diff=float(np.max(np.abs(lat_b - lat_r))) if same_shape else None,
        cell_type_ari_benchmark=protocol_ari(m, raw_b, lat_b)[0], cell_type_ari_rerun=protocol_ari(m, raw_r, lat_r)[0])
    print(f"check {m} at seed {bseed}: {out['check'][m]}")

# --------------------------------------------------------------------------- summary
fl = int(p.cfg["figure_layer"])
lname = f"L{fl}"
out["summary"] = {"scDEF": dict(
    ARI_L0_vs_cell_types=summary(list(scdef["ARI_L0_fit_log"].values())),
    cell_type_ari_kept_seed=scdef["cell_type_ari_kept_seed"],
    finest_pairs=scdef["layers"]["L0"]["pairs_summary"],
    **({f"{lname}_pairs": scdef["layers"][lname]["pairs_summary"]} if lname in scdef["layers"] else {}))}
for m, rec in out["methods"].items():
    out["summary"][m] = dict(cell_type_ari=rec["cell_type_ari_summary"], deterministic=rec["identical_every_level"],
                             finest_level=rec["finest"]["level"], finest_pairs=rec["finest"]["pairs_summary"],
                             finest_vs_cell_types=summary(list(rec["levels"][0]["vs_cell_types"].values())))
    if lname in rec["matched"]:
        out["summary"][m][f"{lname}_level"] = rec["matched"][lname]["level"]
        out["summary"][m][f"{lname}_pairs"] = rec["matched"][lname]["pairs_summary"]
io.write_json(io.roundtrip(out), sm.output.json)
pd.DataFrame(pair_rows).to_csv(sm.output.pairs, index=False)
pd.DataFrame(seed_rows).to_csv(sm.output.per_seed, index=False)
print("wrote", sm.output.json)
