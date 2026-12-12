"""Ids and settings of the simulation-side analyses, for the rule module and the scripts (imports nothing).

- grid ids: ``<scenario>_fs<de_fscale>_r<rep>[_dp<de_prob>]`` (the paper's simcommon.parse_id): the benchmark's
  ids, and the extra simulations of the hyperparameter grid, whose de_prob differs from the benchmark's;
- the hyperparameter grid's jobs and fit directories (hyper_grid.jobs, fdir);
- the true-depth grid's data sets (depth_id).
"""


def similarity(ds, cfg_similarity):
    """'Low' / 'High' from the id's de_fscale ("High" if "fs0.5" in the id)."""
    return cfg_similarity[ds.split("_")[1][2:]]


def parse_grid_id(ds, simcfg):
    parts = ds.split("_")
    if len(parts) == 4 and parts[3].startswith("dp"):
        scenario, fs, rep, dp = parts[0], parts[1], parts[2], float(parts[3][2:])
    elif len(parts) == 3:
        (scenario, fs, rep), dp = parts, float(simcfg["de_prob"])
    else:
        raise ValueError(f"unknown data set {ds!r}")
    sc = simcfg["scenarios"][scenario]
    fs, rep = float(fs[2:]), int(rep[1:])
    return dict(id=ds, scenario=scenario, de_fscale=fs, rep=rep, similarity=simcfg["similarity"][str(fs)],
                de_prob=dp, multi=sc["n_batches"] > 1, **{k: v for k, v in sc.items() if k != "label"})


def is_extra_grid_id(ds, simcfg):
    """An extra simulation of the hyperparameter grid (not one of the benchmark's)."""
    gp = parse_grid_id(ds, simcfg)   # another de_prob, or a scale of the effects that the benchmark does not use
    return gp["de_prob"] != float(simcfg["de_prob"]) or gp["de_fscale"] not in [float(x) for x in simcfg["de_fscales"]]


def hyper_jobs(grids):
    """(grid, id, argument, value, default) in the order of the paper's table (hyper_grid.jobs)."""
    return [(g, ds, spec["arg"], v, spec["default"]) for g, spec in grids.items() for ds in spec["ids"]
            for v in spec["values"]]


def hyper_setting(arg, value, default, fixed=None):
    """The fit directory of a grid point; the default fit of a data set is shared by its grids (hyper_grid.fdir).
    A grid with `fixed` arguments (mu_tau: brd_strength 1e4) names them first, such that its point at the
    default value is the fit of the grid that varies the fixed argument (brd_strength10000)."""
    parts = [f"{k}{float(x):g}" for k, x in (fixed or {}).items()]
    if value != default:
        parts.append(f"{arg}{value:g}")
    return "_".join(parts) or "default"


def hyper_settings(grids):
    """setting -> scDEF keyword arguments, over every grid."""
    out = {}
    for spec in grids.values():
        fixed = spec.get("fixed") or {}
        for v in spec["values"]:
            s = hyper_setting(spec["arg"], v, spec["default"], fixed)
            kw = {k: float(x) for k, x in fixed.items()}
            if v != spec["default"]:
                kw[spec["arg"]] = int(v) if spec["integer"] else float(v)
            out[s] = kw
    return out


def hyper_fits(grids):
    """Every (id, setting) fitted, once each, in job order."""
    seen = []
    for g, ds, arg, v, default in hyper_jobs(grids):
        k = (ds, hyper_setting(arg, v, default, grids[g].get("fixed")))
        if k not in seen:
            seen.append(k)
    return seen


# ---------------------------------------------------------------------------------------- true-depth grid
def depth_id(base, depth):
    """A data set of the true-depth grid: a benchmark id with the number of nested levels."""
    return f"{base}_d{int(depth)}"


def parse_depth_id(ds):
    """(benchmark id, depth) of a data set of the true-depth grid."""
    base, d = ds.rsplit("_d", 1)
    return base, int(d)


def depth_cfg(simcfg, depth):
    """The benchmark's simulation settings with the levels of a hierarchy of `depth` levels: level l = 1..depth (GroupA,
    GroupB, ...) has 2^l groups and genes 1000 / 2^(l-1), in blocks numbered from Gene1 in that order (simulate_depth.R);
    labels are prefixed "", "h", "hh", ... from the finest level up, as the benchmark's."""
    names = [f"Group{chr(ord('A') + i)}" for i in range(int(depth))]
    blocks, start = {}, 1
    for i, n in enumerate(names):
        g = 1000 // 2 ** i
        blocks[n] = [start, start + g - 1]
        start += g
    cfg = dict(simcfg)
    cfg["hierarchy_obs"] = names[::-1]
    cfg["level_prefix"] = {n: "h" * k for k, n in enumerate(names[::-1])}
    cfg["level_block"] = blocks
    return cfg
