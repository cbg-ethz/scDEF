"""Small helpers shared by the benchmark scripts: JSON in the format of the paper's scripts and the rule log.

Every benchmark script starts with the same preamble, before numpy is imported (thread counts are read at import):

    import os, sys
    sm = snakemake
    for k in ("OMP_NUM_THREADS", ...): os.environ[k] = str(sm.params.threads)     # where the rule fixes them
    sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))   # _benchmark
"""
import json
import os
import sys

import numpy as np


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=jsonable)
    os.replace(tmp, path)


def read_json(path, default=None):
    if path is None or not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def roundtrip(obj):
    """As the paper's scorer returned a fresh result: through JSON (numpy types to Python, NaN kept)."""
    return json.loads(json.dumps(obj, default=jsonable))


THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


def to_log(sm):
    """Send the script's output to the rule's log."""
    if len(sm.log):
        f = open(sm.log[0], "w", buffering=1)
        sys.stdout = sys.stderr = f
