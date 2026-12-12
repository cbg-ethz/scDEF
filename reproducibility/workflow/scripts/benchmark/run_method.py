"""Run one other method on one benchmark input and save its raw outputs, no scoring (rules bench_real_method,
bench_sim_method). A run that fails or exceeds the time budget is recorded in run.json (status failed / timeout) with
empty outputs, and the scorer leaves it out, as in the paper."""
import os
import sys

sm = snakemake  # noqa: F821
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = str(int(sm.params.threads))
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io, methods as M  # noqa: E402

io.to_log(sm)
import platform  # noqa: E402
import signal  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

method, seed, batch_key, cfg = sm.params.method, int(sm.params.seed), sm.params.batch_key, sm.params.cfg
d = os.path.dirname(sm.output.run)
info = dict(method=method, data=sm.wildcards.get("dataset", sm.wildcards.get("sim")), seed=seed, batch_key=batch_key,
            status="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), host=platform.node(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), cpu_affinity=sorted(os.sched_getaffinity(0)),
            threads=int(sm.params.threads), n_top_genes=cfg["n_top_genes"][method], versions=M.versions(),
            python=sys.executable)


def _timeout(signum, frame):
    raise TimeoutError(f"budget of {cfg['budget_hours']} h exceeded")


signal.signal(signal.SIGALRM, _timeout)
signal.alarm(int(float(cfg["budget_hours"]) * 3600))
try:
    t0 = time.time()
    a = M.load_input(sm.input.h5ad)
    a, how = M.select_genes(a, cfg["n_top_genes"][method], batch_key)
    info.update(genes=how, n_cells=int(a.n_obs), n_genes=int(a.n_vars))
    outs, runtime = M.run(method, a, batch_key, seed, cfg, info, fsclvm_input=sm.params.fsclvm_input)
    signal.alarm(0)
    info["preprocess_s"] = round(time.time() - t0 - runtime, 2)
    M.save(outs, a.var_names, a.obs_names, d, info, cfg["signature_genes_saved"])
    info.update(status="ok", runtime_s=round(runtime, 2), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"done {method}: {runtime:.1f} s, levels {info['levels']}")
except Exception as e:
    signal.alarm(0)
    timeout = isinstance(e, TimeoutError)
    info.update(status="timeout" if timeout else "failed", error=repr(e), traceback=traceback.format_exc(),
                budget_hours=cfg["budget_hours"], finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    traceback.print_exc()
    io.write_json({}, sm.output.outputs)                 # placeholders: the scorer reads run.json first
    np.savez_compressed(sm.output.scores)
    np.save(sm.output.latent, np.zeros((0, 0)))
io.write_json(info, sm.output.run)
