"""The scaling run: nested subsets of the full colorectal data, prepared as the benchmark's colorectal input."""
import numpy as np

from . import data


def full_colorectal(raw):
    """Every cell of the colorectal data with the benchmark's annotation columns (no subsampling)."""
    no_subsampling = {"crc": {"max_total": 10 ** 12, "per_patient": 10 ** 12}}
    return data._load_crc(raw, no_subsampling, {})


def size_of(label, n_all):
    return n_all if str(label) == "all" else int(label)


def nested_subset(a, label, seed):
    """The first n cells of one random order of all cells (so every subset contains the smaller ones), kept in the
    original order."""
    n = size_of(label, a.n_obs)
    order = np.random.default_rng(seed).permutation(a.n_obs)
    return a[np.sort(order[:n])].copy()


def prepare(a, preparation):
    """The colorectal benchmark's preparation (_benchmark.data._integration_input) of a subset."""
    return data._integration_input(a, preparation)
