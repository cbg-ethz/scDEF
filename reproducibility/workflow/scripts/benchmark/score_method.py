"""Score one method of one data set: an other method or Ward baseline from its saved outputs, or a kept scDEF model
(rules bench_real_score, bench_sim_score). Writes the method's record, scores/<label>.json."""
import os
import sys

sm = snakemake  # noqa: F821
# The protocol's exact kNN on embeddings with duplicated rows (Scanorama) breaks ties by BLAS rounding, which depends on
# the thread count: fixed per benchmark (config benchmarks.{real,sim}.score_threads), before numpy is imported.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = str(int(sm.params.threads))
os.environ.setdefault("JAX_PLATFORMS", "cpu")          # scoring loads the models on the CPU
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, benchmark_scoring as S  # noqa: E402

io.to_log(sm)
import logging  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402

p = sm.params
bench, kind, label = p.bench, p.kind, p.label
t0 = time.time()
inp = ad.read_h5ad(sm.input.h5ad)
markers = io.read_json(sm.input.markers)["markers"]
truth = io.read_json(sm.input.truth)["up"] if bench == "sim" else None
groups = pd.read_csv(sm.input.groups) if (bench == "sim" and p.multi) else None
rec = dict(label=label, kind=kind)
# The genes on which every method of a real data set is scored: the intersection of the
# genes of the other methods (the Ward baselines and scDEF use every gene of the input, which contains them all).
common = None
if bench == "real" and getattr(sm.input, "gene_sets", None):
    common = set.intersection(*[set(map(str, io.read_json(f)["var_names"])) for f in sm.input.gene_sets])
    rec["signature_genes"] = len(common)

if kind == "method":
    from _benchmark import methods as M
    run = io.read_json(sm.input.run)
    rec["runtime_record"] = S.method_runtime_record(label, run)
    if run.get("status") != "ok":
        rec.update(status=run.get("status", "not run"), result=None)
    else:
        raw, gsc, lat = M.read_outputs(os.path.dirname(sm.input.run))
        if bench == "real":
            res = S.real_clusters(label, inp, markers, raw, gsc, lat, p.spec, p.metrics, p.scoring, common)
            rec["runtime"] = dict(runtime_s=run["runtime_s"])
        else:
            res = S.sim_clusters(label, inp, markers, truth, groups, p.multi, raw, gsc, lat, p.metrics, p.scoring,
                                 p.sim, p.methods)
            rows = [("Runtime", run["runtime_s"])] + ([("Runtime (tree step)", run["tree_s"])] if "tree_s" in run
                                                      else [])
            rec["runtime_rows"] = rows
            rec["runtime_record"] = dict(method=label, status="ok", runtime_s=run["runtime_s"],
                                         device=rec["runtime_record"]["device"],
                                         torch_device=run.get("torch_device"), levels=run.get("levels"))
        rec.update(status="ok", result=res)
else:
    from _benchmark import models
    fit = io.read_json(sm.input.fit)
    model_dir = os.path.join(os.path.dirname(sm.input.fit), "model")
    a = models.read_prepared(sm.input.data)
    if list(a.obs_names.astype(str)) != list(inp.obs_names) or list(a.var_names.astype(str)) != list(inp.var_names):
        raise ValueError("the scDEF input does not match the benchmark input")
    if bench == "real":
        spec = p.spec
        for k in list(spec["hierarchy_obs"]) + (["Batch"] if spec.get("batch") else []):
            a.obs[k] = inp.obs[k].to_numpy()
        m = models.load(model_dir, a, kind=p.fit_kind)
        res = S.real_scdef(label, m, inp, markers, spec, p.metrics, p.scoring, common)
        rt = S.real_scdef_runtime(io.read_json(sm.input.runtime_fit),
                                  fit if p.fit_kind == "decomposed" else None)
        rec["runtime"] = rt
        rec["runtime_record"] = dict(method=label, status="ok", model=os.path.realpath(model_dir),
                                     layer_sizes=res["layer_sizes"], **rt)
    else:
        m = models.load(model_dir, a, kind="decomposed" if p.top_layer else None, top_layer=p.top_layer or 2)
        res = S.sim_scdef(label, m, inp, markers, truth, groups, p.multi, p.metrics, p.scoring, p.sim)
        ls = res["layer_sizes"]
        rec["runtime_rows"] = [("Runtime", 60 * fit["kept_seed_minutes"]),
                               ("Runtime (five seeds)", 60 * fit["five_seed_minutes"]),
                               ("Layer sizes: true levels matched", ls["true_levels_matched"]),
                               ("Layer sizes: layer 0 minus 8", ls["l0_minus_8"])]
        rec["runtime_record"] = dict(method=label, status="ok", runtime_s=60 * fit["kept_seed_minutes"],
                                     five_seed_s=60 * fit["five_seed_minutes"], chosen_seed=fit["chosen_seed"],
                                     device=fit.get("device"), layer_sizes=ls["sizes"])
    rec.update(status="ok", result=res)

rec["seconds"] = round(time.time() - t0, 1)
io.write_json(io.roundtrip(rec), sm.output.json)
print(f"scored {label} ({rec['seconds']} s)")
