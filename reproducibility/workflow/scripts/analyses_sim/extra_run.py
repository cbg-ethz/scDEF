"""One extra baseline on one simulated data set (rule analysis_extra_run; env bench, CPU): sparse NMF or PCA without
its leading components over the benchmark's sweep, seed = replicate, with the benchmark's gene selection and saved
outputs (through the benchmark's run_method.main)."""
import os
import sys

sm = snakemake  # noqa: F821
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = str(sm.threads)
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
import platform  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

from _benchmark import methods as M, sim_analyses_methods as X  # noqa: E402

method, seed, batch_key, mcfg = sm.wildcards.method, int(sm.params.seed), sm.params.batch_key, sm.params.methods
base = "NMF" if method.startswith("NMF_sparse_") else "PCA"
d = os.path.dirname(sm.output.run)
info = dict(method=method, data=sm.wildcards.sim, seed=seed, batch_key=batch_key, status="running",
            started=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), cpu_affinity=sorted(os.sched_getaffinity(0)),
            threads=int(sm.threads), n_top_genes=mcfg["n_top_genes"][base], versions=M.versions())
try:
    t0 = time.time()
    a = M.load_input(sm.input.h5ad)
    a, how = M.select_genes(a, mcfg["n_top_genes"][base], batch_key)
    info.update(genes=how, n_cells=int(a.n_obs), n_genes=int(a.n_vars))
    outs, runtime = X.run_extra(method, a, seed, mcfg, sm.params.extra, info)
    info["preprocess_s"] = round(time.time() - t0 - runtime, 2)
    M.save(outs, a.var_names, a.obs_names, d, info, mcfg["signature_genes_saved"])
    info.update(status="ok", runtime_s=round(runtime, 2), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"done {method}: {runtime:.1f} s, levels {info['levels']}")
except Exception as e:
    info.update(status="failed", error=repr(e), traceback=traceback.format_exc(),
                finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    traceback.print_exc()
    io.write_json({}, sm.output.outputs)
    np.savez_compressed(sm.output.scores)
    np.save(sm.output.latent, np.zeros((0, 0)))
io.write_json(info, sm.output.run)
