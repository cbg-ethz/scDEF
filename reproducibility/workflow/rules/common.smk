"""Paths, environments and helpers shared by the rule modules."""
import os
import re

import yaml

WORKDIR = os.path.abspath(os.path.join(workflow.basedir, ".."))   # the reproducibility directory
R = config["results"]
MARKERS = yaml.safe_load(open(os.path.join(WORKDIR, "config", "markers.yaml")))
SEEDS = [int(s) for s in config["seeds"]]

# Clean environments must not import packages from the user site (~/.local), which on the machine that ran the
# paper shadowed the environments' own numpy, scipy, pandas, scanpy and others. Named environments are the ones
# that ran the paper, so they are used as they were.
if config["envs"]["mode"] == "files":
    os.environ["PYTHONNOUSERSITE"] = "1"


if config["envs"]["mode"] == "named":
    # On the machine that made the paper, the login shell puts one conda environment's bin first on PATH, ahead of
    # where conda's activation inserts the activated environment, so a rule in another environment ran that first
    # environment's python (nSBM then fails with "No module named 'schist'"). Jobs get PATH without
    # such entries, such that the activation of each rule's environment decides which python runs.
    os.environ["PATH"] = os.pathsep.join(
        p for p in os.environ.get("PATH", "").split(os.pathsep) if not re.search(r"/envs/[^/]+/bin/?$", p))


def env(name):
    """The conda environment of a rule: an existing named environment, or a file in envs/."""
    if config["envs"]["mode"] == "named":
        return config["envs"]["named"][name]
    return f"../envs/{name}.yaml"


def expand_path(p):
    return os.path.abspath(os.path.expanduser(p)) if os.path.isabs(os.path.expanduser(p)) else os.path.join(WORKDIR, p)


def raw_path(key):
    """Where a raw input is read from: the `path` given for it in the configuration, or raw_dir/<file>."""
    e = config["raw"][key]
    if e.get("path"):
        return expand_path(e["path"])
    return os.path.join(expand_path(config["raw_dir"]), e["file"])


# raw inputs of each kind of preparation
RAW_KEYS = {
    "pbmcs3k": ["pbmcs3k_matrix", "pbmcs3k_annotations"],
    "pbmcs2b": ["pbmcsca"],
    "pbmcsifn": ["ifnb", "ifnb_metadata"],
    "planaria": ["planaria"],
    "hgsoc": ["hgsoc"],
    "visium": ["visium"],
    "pancreas": ["pancreas"],
    "crc": ["crc_annotation", "crc_counts"],
    "crc_epithelium": ["crc_annotation", "crc_counts"],
    "crc_epithelium_pair": ["crc_annotation", "crc_counts"],
}


def raw_inputs(wildcards):
    kind = config["datasets"][wildcards.dataset]["prepare"]
    return {k: raw_path(k) for k in RAW_KEYS[kind]}


def prepared(dataset):
    return f"{R}/data/{dataset}/prepared.h5ad"


def fit_targets():
    """The kept model of every data set and kind of fit, and the decompositions (their fit logs)."""
    out = []
    for d, spec in config["fits"].items():
        kinds = list(spec["kinds"]) + (["decomposed"] if spec.get("decompose") else [])
        out += [fitted(d, k) for k in kinds]
    return out


def fitted(dataset, kind):
    """The token of a kept model: its fit log. The model is the directory `model` next to it."""
    return f"{R}/fits/{dataset}/{kind}/best/fits.json"


def model_dir(fits_json):
    return os.path.join(os.path.dirname(fits_json), "model")


def reuse_keys():
    r = config.get("reuse", {})
    return sorted(r.get("models", {})) if r.get("enabled") else []
