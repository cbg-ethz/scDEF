"""Simulation-side analyses: the simulated programmes, the ablation of scDEF's parts, the hierarchy-strength (kappa) and
hyperparameter grids, the true-depth grid and the extra baselines, with their supplementary figures.

Settings: config/analyses_sim.yaml (key `analyses_sim`). The simulated data sets, the other methods and the scoring are
the benchmark's (rules/benchmark_sim.smk, config/benchmarks.yaml); the cell split of the real-data ablation and the
replication of programmes are the real-data analyses' (rules/analyses_real.smk). Every step is a rule: no environment variable, scratch
script or job list decides what is computed. `analyses_sim.reuse` imports the paper's runs in place of the GPU fits and
the long CPU runs (config/local_analyses_sim.yaml); imports copy files and link saved models, never write into them.
"""
import sys

sys.path.insert(0, os.path.join(WORKDIR, "workflow", "scripts"))
from _benchmark import sim_analyses_ids as _sid  # noqa: E402  (imports nothing)

SAC = config["analyses_sim"]
SA = f"{R}/analyses"
LOGS = f"{R}/logs/analyses_sim"
PRG = SAC["programmes"]
ABL = SAC["ablation"]
KAP = SAC["kappa"]
HYP = SAC["hyper"]
XB = SAC["extra_baselines"]
SFIG = SAC["figures"]
RU = SAC["reuse"]

PROG_IDS = list(PRG["ids"])
# the data set of the program example (Supplementary Figure sims_programme_example). Not in the config:
# a new key there changes the params of every programme fit and reruns them.
PROG_EXAMPLE = "single_fs2.0_r3"
PROG_FITS = list(PRG["scdef"]["fits"])
XB_NMF = [f"NMF_sparse_{float(a):g}" for a in XB["alphas"]]
XB_PCA = [f"PCA_drop{int(k)}" for k in XB["drops"]]
XB_NAMES = XB_NMF + XB_PCA
PROG_METHODS = list(PRG["other"]["methods"]) + XB_NMF
ABL_VARIANTS = list(ABL["variants"])
ABL_REAL = list(ABL["real"]["datasets"])
KAP_IDS = list(KAP["ids"])
KAP_W = [f"{float(w):g}" for w in KAP["weights"]]
HGRIDS = HYP["grids"]
HYP_JOBS = _sid.hyper_jobs(HGRIDS)
HYP_FITS = _sid.hyper_fits(HGRIDS)
HYP_SETTINGS = _sid.hyper_settings(HGRIDS)
HYP_IDS = list(dict.fromkeys(ds for ds, _ in HYP_FITS))
GRID_EXTRA_IDS = [ds for ds in HYP_IDS if _sid.is_extra_grid_id(ds, BSIM)]
SIM_FIGS = ["supp_sims_programme_example", "supp_readouts", "supp_ablation", "supp_ablation_real", "brd_grid", "kappa_grid",
            "structure_grid", "supp_prior_shape", "supp_extra_baselines", "supp_depth_grid"]


def wc(values):
    return "|".join(re.escape(str(v)) for v in values)


def grid_dir(ds):
    """The data of a grid data set: the benchmark's, or the hyperparameter grid's extra simulations."""
    return f"{SA}/grid_sims/{ds}" if ds in GRID_EXTRA_IDS else f"{BS}/{ds}"


def prog_dir(ds):
    return f"{SA}/programmes/{ds}"


def prog_files(ds, label):
    return [f"{prog_dir(ds)}/{label}.npz", f"{prog_dir(ds)}/{label}.json"]


def sim_fig(name):
    return [f"{FIG}/{name}.pdf", f"{FIG}/{name}.png", f"{NUM}/{name}.json"]


PROGRAMMES_SCORES = f"{SA}/programmes/programs_scores.csv"   # Figure 2 B, C (rules/benchmark_sim.smk) reads this


rule analyses_sim:
    input:
        PROGRAMMES_SCORES,
        f"{SA}/extra_baselines/programs_scores_extra.csv",
        f"{SA}/ablation/ablation_tests.json",
        f"{SA}/kappa_grid/kappa_grid.csv",
        f"{SA}/hyper_grid/hyper_grid.csv",
        f"{SA}/extra_baselines/scores_extra.csv",
        [f for n in SIM_FIGS for f in sim_fig(n)],


# ============================================================================================== programmes
rule analysis_programmes_make:
    """A one-batch simulated data set with four simulated programmes."""
    input:
        h5ad=f"{BS}/{{sim}}/input.h5ad",
        meta=f"{BS}/{{sim}}/data/meta.csv",
    output:
        h5ad=f"{SA}/programmes/{{sim}}/input.h5ad",
        activity=f"{SA}/programmes/{{sim}}/activity.npy",
        truth=f"{SA}/programmes/{{sim}}/truth.json",
    params:
        cfg=PRG,
        rep=lambda w: sim_p(w.sim)["rep"],
    wildcard_constraints:
        sim=wc(PROG_IDS),
    log:
        f"{LOGS}/programmes_make/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/programmes_make.py"


rule analysis_programmes_scdef_input:
    """The input of the scDEF fits on a programme simulation: counts, log-normalised X and the PCA the hierarchical
    initialisation reads, computed with a fixed number of BLAS threads (the PCA depends on it)."""
    input:
        h5ad=f"{SA}/programmes/{{sim}}/input.h5ad",
    output:
        h5ad=f"{SA}/programmes/{{sim}}/scdef_input.h5ad",
    params:
        sim=BSIM,
    wildcard_constraints:
        sim=wc(PROG_IDS),
    threads: SAC["scdef_input_threads"]
    log:
        f"{LOGS}/programmes_scdef_input/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/sim_scdef_input.py"


rule analysis_programmes_scdef:
    """scDEF with the default layers and with one layer on a programme simulation (GPU)."""
    input:
        h5ad=f"{SA}/programmes/{{sim}}/scdef_input.h5ad",
    output:
        **{f"{lab}_{ext}": f"{SA}/programmes/{{sim}}/{lab}.{ext}" for lab in PROG_FITS for ext in ("npz", "json")},
    params:
        cfg=PRG,
    wildcard_constraints:
        sim=wc(PROG_IDS),
    resources:
        gpu=1,
        mem_mb=24000,
    threads: 4
    log:
        f"{LOGS}/programmes_scdef/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/programmes_scdef.py"


rule analysis_programmes_method:
    """Another method (or a sparse NMF) at one level on a programme simulation (env bench; f-scLVM on the GPU)."""
    input:
        h5ad=f"{SA}/programmes/{{sim}}/input.h5ad",
    output:
        npz=f"{SA}/programmes/{{sim}}/{{method}}.npz",
        json=f"{SA}/programmes/{{sim}}/{{method}}.json",
    params:
        cfg=PRG,
        methods=BC["methods"],
        extra=XB,
    wildcard_constraints:
        sim=wc(PROG_IDS),
        method=wc(PROG_METHODS),
    threads: PRG["other"]["threads"]
    resources:
        gpu=lambda w: int(w.method in BC["methods"]["gpu"]),
        mem_mb=16000,
    log:
        f"{LOGS}/programmes_method/{{sim}}_{{method}}.log",
    conda:
        env("bench")
    script:
        "../scripts/analyses_sim/programmes_method.py"


rule analysis_programme_edges_fit:
    """scDEF with the default layers on a programme simulation, saved as a full model for its edges (GPU;
    Supplementary Figure sims_programme_example)."""
    input:
        h5ad=f"{SA}/programmes/{{sim}}/scdef_input.h5ad",
    output:
        model=directory(f"{SA}/programme_edges/{{sim}}/model"),
        json=f"{SA}/programme_edges/{{sim}}/fit.json",
    params:
        cfg=PRG,
    wildcard_constraints:
        sim=wc(PROG_IDS),
    resources:
        gpu=1,
        mem_mb=24000,
    threads: 4
    log:
        f"{LOGS}/programme_edges_fit/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/programme_edges_fit.py"


rule analysis_programme_edges:
    """The middle groups each simulated programme reaches through the edges of scDEF's graph."""
    input:
        fits=[f"{SA}/programme_edges/{ds}/fit.json" for ds in PROG_IDS],
        inputs=[f"{prog_dir(ds)}/{f}" for ds in PROG_IDS for f in ("scdef_input.h5ad", "activity.npy", "truth.json")],
    output:
        csv=f"{SA}/programme_edges/programme_edges.csv",
    params:
        cfg=PRG,
        ids=PROG_IDS,
        dirs={ds: prog_dir(ds) for ds in PROG_IDS},
        edge_dir=f"{SA}/programme_edges",
        similarity={ds: PRG["similarity"][ds.split("_fs")[1].split("_")[0]] for ds in PROG_IDS},
    resources:
        mem_mb=16000,
    log:
        f"{LOGS}/programme_edges.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/programme_edges.py"


PROG_SCORE_FITS = {ds: {lab: prog_files(ds, lab) for lab in PROG_FITS + PROG_METHODS} for ds in PROG_IDS}


rule analysis_programmes_score:
    """programs_scores.csv (Figure 2 B, C; Supplementary Figures S6, S7, S31) and the sparse NMF runs' table."""
    input:
        inputs=[f"{prog_dir(ds)}/{f}" for ds in PROG_IDS for f in ("input.h5ad", "activity.npy", "truth.json")],
        fits=[f for ds in PROG_IDS for files in PROG_SCORE_FITS[ds].values() for f in files],
    output:
        scores=PROGRAMMES_SCORES,
        extra=f"{SA}/extra_baselines/programs_scores_extra.csv",
    params:
        cfg=PRG,
        inputs={ds: f"{prog_dir(ds)}/input.h5ad" for ds in PROG_IDS},
        fits=PROG_SCORE_FITS,
        extra_methods=XB_NMF,
    log:
        f"{LOGS}/programmes_score.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/programmes_score.py"


# ============================================================================================== ablation
rule analysis_ablation_sim:
    """scDEF with one part removed on a programme simulation (GPU)."""
    input:
        h5ad=f"{SA}/programmes/{{sim}}/scdef_input.h5ad",
    output:
        npz=f"{SA}/ablation/sim/{{sim}}/{{variant}}.npz",
        json=f"{SA}/ablation/sim/{{sim}}/{{variant}}.json",
    params:
        cfg=ABL,
        n_rank=PRG["scdef"]["n_rank"],
    wildcard_constraints:
        sim=wc(PROG_IDS),
        variant=wc(ABL_VARIANTS),
    resources:
        gpu=1,
        mem_mb=24000,
    threads: 4
    log:
        f"{LOGS}/ablation_sim/{{sim}}_{{variant}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/ablation_sim.py"


rule analysis_ablation_real:
    """scDEF with one part removed on the training cells of split 0 of a PBMC data set (GPU)."""
    input:
        data=lambda w: prepared(w.data),
        split=lambda w: coh_split(w.data, ABL["real"]["split_seed"]),
    output:
        json=f"{SA}/ablation/real/{{data}}_{{variant}}.json",
    params:
        cfg=ABL,
    wildcard_constraints:
        data=wc(ABL_REAL),
        variant=wc(ABL_VARIANTS),
    resources:
        gpu=1,
        mem_mb=32000,
    threads: 4
    log:
        f"{LOGS}/ablation_real/{{data}}_{{variant}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/ablation_real.py"


ABL_SIM_FITS = {ds: {v: [f"{SA}/ablation/sim/{ds}/{v}.npz", f"{SA}/ablation/sim/{ds}/{v}.json"]
                     for v in ABL_VARIANTS} for ds in PROG_IDS}
ABL_REAL_VARIANTS = list(ABL["real"].get("variants", ABL_VARIANTS))   # the variants fitted on the PBMCs
ABL_REAL_FITS = {d: {v: f"{SA}/ablation/real/{d}_{v}.json" for v in ABL_REAL_VARIANTS} for d in ABL_REAL}


rule analysis_ablation_score:
    input:
        inputs=[f"{prog_dir(ds)}/{f}" for ds in PROG_IDS for f in ("input.h5ad", "truth.json")],
        sim_fits=[f for ds in PROG_IDS for files in ABL_SIM_FITS[ds].values() for f in files],
        real_fits=[f for d in ABL_REAL for f in ABL_REAL_FITS[d].values()],
        splits=[coh_split(d, ABL["real"]["split_seed"]) for d in ABL_REAL],
        benchmark_inputs=[f"{BR}/{d}/input.h5ad" for d in ABL_REAL],
        defacs=[f"{BS}/{ds}/data/defacs.csv" for ds in PROG_IDS],
    output:
        sim_programmes=f"{SA}/ablation/sim_programmes.csv",
        sim_fits=f"{SA}/ablation/sim_fits.csv",
        real_coherence=f"{SA}/ablation/real_coherence.csv",
        real_fits=f"{SA}/ablation/real_fits.csv",
    params:
        cfg=ABL,
        programmes=PRG,
        sim_inputs={ds: f"{prog_dir(ds)}/input.h5ad" for ds in PROG_IDS},
        sim_fits=ABL_SIM_FITS,
        real_fits=ABL_REAL_FITS,
        splits={d: coh_split(d, ABL["real"]["split_seed"]) for d in ABL_REAL},
        benchmark_inputs={d: f"{BR}/{d}/input.h5ad" for d in ABL_REAL},
        defacs={ds: f"{BS}/{ds}/data/defacs.csv" for ds in PROG_IDS},
    resources:
        mem_mb=16000,
    log:
        f"{LOGS}/ablation_score.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/ablation_score.py"


rule analysis_ablation_tests:
    """The paired tests of the ablation that the text cites."""
    input:
        sim_programmes=f"{SA}/ablation/sim_programmes.csv",
        real_coherence=f"{SA}/ablation/real_coherence.csv",
    output:
        f"{SA}/ablation/ablation_tests.json",
    params:
        tests=ABL["tests"],
        n_programmes=len(PROG_IDS) * len(PRG["programs"]),
    log:
        f"{LOGS}/ablation_tests.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/ablation_tests.py"


# ============================================================================================== the grids' extra simulations
if GRID_EXTRA_IDS:

    rule analysis_grid_sim_simulate:
        """An extra simulation of the hyperparameter grid: the benchmark's generator (scripts/benchmark/simulate.R) at
        another de_prob."""
        input:
            params_rds=f"{BS}/reference/splat_params.rds",
        output:
            counts=f"{SA}/grid_sims/{{gsim}}/data/counts.csv",
            meta=f"{SA}/grid_sims/{{gsim}}/data/meta.csv",
            markers=f"{SA}/grid_sims/{{gsim}}/data/markers.csv",
            defacs=f"{SA}/grid_sims/{{gsim}}/data/defacs.csv",
            groups=f"{SA}/grid_sims/{{gsim}}/data/groups.csv",
        params:
            n_cells=lambda w: _sid.parse_grid_id(w.gsim, BSIM)["n_cells"],
            n_batches=lambda w: _sid.parse_grid_id(w.gsim, BSIM)["n_batches"],
            frac_shared=lambda w: _sid.parse_grid_id(w.gsim, BSIM)["frac_shared"],
            de_fscale=lambda w: _sid.parse_grid_id(w.gsim, BSIM)["de_fscale"],
            de_prob=lambda w: _sid.parse_grid_id(w.gsim, BSIM)["de_prob"],
            batch_facscale=lambda w: _sid.parse_grid_id(w.gsim, BSIM)["batch_facscale"],
            coverage=BSIM["coverage"],
            seed=lambda w: _sid.parse_grid_id(w.gsim, BSIM)["rep"],
        wildcard_constraints:
            gsim=wc(GRID_EXTRA_IDS),
        log:
            f"{LOGS}/grid_sim_simulate/{{gsim}}.log",
        conda:
            env("splatter")
        script:
            "../scripts/benchmark/simulate.R"

    rule analysis_grid_sim_prepare:
        input:
            counts=f"{SA}/grid_sims/{{gsim}}/data/counts.csv",
            meta=f"{SA}/grid_sims/{{gsim}}/data/meta.csv",
            markers=f"{SA}/grid_sims/{{gsim}}/data/markers.csv",
            defacs=f"{SA}/grid_sims/{{gsim}}/data/defacs.csv",
        output:
            h5ad=f"{SA}/grid_sims/{{gsim}}/input.h5ad",
            markers=f"{SA}/grid_sims/{{gsim}}/markers.json",
            truth=f"{SA}/grid_sims/{{gsim}}/truth.json",
            nesting=f"{SA}/grid_sims/{{gsim}}/nesting.json",
            info=f"{SA}/grid_sims/{{gsim}}/input_info.json",
        params:
            sim=BSIM,
        wildcard_constraints:
            gsim=wc(GRID_EXTRA_IDS),
        log:
            f"{LOGS}/grid_sim_prepare/{{gsim}}.log",
        conda:
            env("scdef")
        script:
            "../scripts/analyses_sim/grid_sim_prepare.py"

    rule analysis_grid_sim_scdef_input:
        """The scDEF input of an extra simulation (the benchmark's script)."""
        input:
            h5ad=f"{SA}/grid_sims/{{gsim}}/input.h5ad",
        output:
            h5ad=f"{SA}/grid_sims/{{gsim}}/scdef_input.h5ad",
        params:
            sim=BSIM,
        wildcard_constraints:
            gsim=wc(GRID_EXTRA_IDS),
        log:
            f"{LOGS}/grid_sim_scdef_input/{{gsim}}.log",
        conda:
            env("scdef")
        script:
            "../scripts/benchmark/sim_scdef_input.py"


# ============================================================================================== kappa grid
rule analysis_kappa_fit:
    """scDEF with the batch annotations at one multiplier of the hierarchy's strength (GPU)."""
    input:
        h5ad=f"{BS}/{{sim}}/scdef_input.h5ad",
    output:
        model=directory(f"{SA}/kappa_grid/{{sim}}/w{{w}}/model"),
        log=f"{SA}/kappa_grid/{{sim}}/w{{w}}/fit.json",
    params:
        kwargs=lambda w: dict(hierarchy_weight=float(w.w)),
        record=lambda w: dict(hierarchy_weight=float(w.w)),
        seed=KAP["seed"],
        batch_key=KAP["batch_key"],
    wildcard_constraints:
        sim=wc(KAP_IDS),
        w=wc(KAP_W),
    resources:
        gpu=1,
        mem_mb=24000,
    threads: 4
    log:
        f"{LOGS}/kappa_fit/{{sim}}_w{{w}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_fit.py"


rule analysis_kappa_score:
    input:
        fit=f"{SA}/kappa_grid/{{sim}}/w{{w}}/fit.json",
        h5ad=f"{BS}/{{sim}}/input.h5ad",
        scdef_input=f"{BS}/{{sim}}/scdef_input.h5ad",
        groups=f"{BS}/{{sim}}/data/groups.csv",
        truth=f"{BS}/{{sim}}/truth.json",       # signature AUPRC, as the hyperparameter grid
    output:
        f"{SA}/kappa_grid/{{sim}}/w{{w}}/scores.csv",
    params:
        mode="kappa",
        weight=lambda w: float(w.w),
        sim=BSIM,
        scoring=BC["scoring"],
    wildcard_constraints:
        sim=wc(KAP_IDS),
        w=wc(KAP_W),
    threads: 1
    resources:
        mem_mb=8000,
    log:
        f"{LOGS}/kappa_score/{{sim}}_w{{w}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_score.py"


rule analysis_kappa_grid:
    input:
        scores=[f"{SA}/kappa_grid/{ds}/w{w}/scores.csv" for ds in KAP_IDS for w in KAP_W],
    output:
        f"{SA}/kappa_grid/kappa_grid.csv",
    params:
        mode="kappa",
    log:
        f"{LOGS}/kappa_grid.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_gather.py"


# ============================================================================================== hyperparameter grid
rule analysis_hyper_fit:
    """scDEF with the batch annotations at one setting of one grid (GPU); the default fit is shared by the grids."""
    input:
        h5ad=lambda w: f"{grid_dir(w.hsim)}/scdef_input.h5ad",
    output:
        model=directory(f"{SA}/hyper_grid/{{hsim}}/{{setting}}/model"),
        log=f"{SA}/hyper_grid/{{hsim}}/{{setting}}/fit.json",
    params:
        kwargs=lambda w: HYP_SETTINGS[w.setting],
        record=lambda w: dict(setting=w.setting),
        seed=HYP["seed"],
        batch_key=HYP["batch_key"],
    wildcard_constraints:
        hsim=wc(HYP_IDS),
        setting=wc(HYP_SETTINGS),
    resources:
        gpu=1,
        mem_mb=24000,
    threads: 4
    log:
        f"{LOGS}/hyper_fit/{{hsim}}_{{setting}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_fit.py"


rule analysis_hyper_score:
    input:
        fit=f"{SA}/hyper_grid/{{hsim}}/{{setting}}/fit.json",
        h5ad=lambda w: f"{grid_dir(w.hsim)}/input.h5ad",
        scdef_input=lambda w: f"{grid_dir(w.hsim)}/scdef_input.h5ad",
        groups=lambda w: f"{grid_dir(w.hsim)}/data/groups.csv",
        truth=lambda w: f"{grid_dir(w.hsim)}/truth.json",
    output:
        f"{SA}/hyper_grid/{{hsim}}/{{setting}}/scores.csv",
    params:
        mode="hyper",
        sim=BSIM,
        scoring=BC["scoring"],
    wildcard_constraints:
        hsim=wc(HYP_IDS),
        setting=wc(HYP_SETTINGS),
    threads: 1
    resources:
        mem_mb=8000,
    log:
        f"{LOGS}/hyper_score/{{hsim}}_{{setting}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_score.py"


rule analysis_hyper_grid:
    input:
        scores=[f"{SA}/hyper_grid/{ds}/{s}/scores.csv" for ds, s in HYP_FITS],
    output:
        f"{SA}/hyper_grid/hyper_grid.csv",
    params:
        mode="hyper",
        sim=BSIM,
        jobs=HYP_JOBS,
        score_files=[f"{SA}/hyper_grid/{ds}/{_sid.hyper_setting(arg, v, d, HGRIDS[g].get('fixed'))}/scores.csv"
                     for g, ds, arg, v, d in HYP_JOBS],
    log:
        f"{LOGS}/hyper_grid.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_gather.py"


# ============================================================================================== extra baselines
def xb_dir(s, m):
    return f"{SA}/extra_baselines/{s}/methods/{m}"


def xb_outputs(s, m):
    return {k.split(".")[0].replace("latent0", "latent"): f"{xb_dir(s, m)}/{k}" for k in METHOD_FILES}


# The extra methods are scored as the benchmark's: sparse NMF as NMF (proportions, factor signatures, a K sweep),
# PCA_drop as PCA (Leiden sweep, resolution 1.0 the default), as the paper's run registered them.
XB_SCORING = dict(BC["scoring"],
                  proportion_methods=list(BC["scoring"]["proportion_methods"]) + XB_NMF,
                  factor_signature_methods=list(BC["scoring"]["factor_signature_methods"]) + XB_NMF)
XB_METHODS = dict(BC["methods"],
                  sweep=dict(BC["methods"]["sweep"], **{m: "factor" for m in XB_NMF}, **{m: "leiden" for m in XB_PCA}),
                  n_top_genes=dict(BC["methods"]["n_top_genes"], **{m: BC["methods"]["n_top_genes"]["NMF"]
                                                                    for m in XB_NMF},
                                   **{m: BC["methods"]["n_top_genes"]["PCA"] for m in XB_PCA}))


rule analysis_extra_run:
    """An extra baseline on a simulated data set (env bench, CPU)."""
    input:
        h5ad=f"{BS}/{{sim}}/input.h5ad",
    output:
        **xb_outputs("{sim}", "{method}"),
    params:
        seed=lambda w: sim_p(w.sim)["rep"],
        batch_key=lambda w: "Batch" if sim_multi(w.sim) else None,
        methods=BC["methods"],
        extra=XB,
    wildcard_constraints:
        sim=wc(SIM_IDS),
        method=wc(XB_NAMES),
    threads: XB["threads"]
    resources:
        mem_mb=8000,
    log:
        f"{LOGS}/extra_run/{{sim}}_{{method}}.log",
    conda:
        env("bench")
    script:
        "../scripts/analyses_sim/extra_run.py"


rule analysis_extra_score:
    """The benchmark's record of an extra baseline (the benchmark's scorer, scripts/benchmark/score_method.py)."""
    input:
        h5ad=f"{BS}/{{sim}}/input.h5ad",
        markers=f"{BS}/{{sim}}/markers.json",
        truth=f"{BS}/{{sim}}/truth.json",
        groups=f"{BS}/{{sim}}/data/groups.csv",
        **xb_outputs("{sim}", "{method}"),
    output:
        json=f"{SA}/extra_baselines/{{sim}}/scores/{{method}}.json",
    params:
        bench="sim",
        kind="method",
        label=lambda w: w.method,
        multi=lambda w: sim_multi(w.sim),
        metrics=lambda w: sim_metrics(w.sim),
        scoring=XB_SCORING,
        sim=BSIM,
        methods=XB_METHODS,
        top_layer=None,
        threads=XB["score_threads"],
    wildcard_constraints:
        sim=wc(SIM_IDS),
        method=wc(XB_NAMES),
    threads: XB["score_threads"]
    resources:
        mem_mb=8000,
    log:
        f"{LOGS}/extra_score/{{sim}}_{{method}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/score_method.py"


rule analysis_extra_tables:
    """The tables of the extra baselines of one data set (the benchmark's scripts/benchmark/gather_sim_dataset.py)."""
    input:
        records=[f"{SA}/extra_baselines/{{sim}}/scores/{m}.json" for m in XB_NAMES],
    output:
        scores=f"{SA}/extra_baselines/{{sim}}/scores.csv",
        verbatim=f"{SA}/extra_baselines/{{sim}}/scores_2024_verbatim.csv",
        levels=f"{SA}/extra_baselines/{{sim}}/level_scores.csv",
        sizes=f"{SA}/extra_baselines/{{sim}}/layer_sizes.csv",
        batch_groups=f"{SA}/extra_baselines/{{sim}}/batch_groups.csv",
        runtimes=f"{SA}/extra_baselines/{{sim}}/runtimes.csv",
        details=f"{SA}/extra_baselines/{{sim}}/level_details.json",
        per_type=f"{SA}/extra_baselines/{{sim}}/signature_accuracy_per_type.json",
        settings=f"{SA}/extra_baselines/{{sim}}/settings.json",
    params:
        labels=XB_NAMES,
        base=lambda w: _sim.base(w.sim, BSIM),
        design=lambda w: sim_p(w.sim),
        metrics=lambda w: sim_metrics(w.sim),
        scoring=XB_SCORING,
    wildcard_constraints:
        sim=wc(SIM_IDS),
    log:
        f"{LOGS}/extra_tables/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/gather_sim_dataset.py"


rule analysis_extra_batch_knn:
    """The nearest-neighbour measures of bench_sim_batch_knn for the extra baselines (Supplementary Figure
    extra_baselines A, B)."""
    input:
        h5ad=[f"{BS}/{s}/input.h5ad" for s in SIM_DISTINCT],
        groups=[f"{BS}/{s}/data/groups.csv" for s in SIM_DISTINCT],
        latents=[f"{xb_dir(s, m)}/latent0.npy" for s in SIM_DISTINCT for m in XB_NAMES],
    output:
        csv=f"{SA}/extra_baselines/batch_knn_extra.csv",
    params:
        datasets=batch_knn_datasets(XB_NAMES, xb_dir, False),
        k=BATCH_KNN_K,
        proportion_methods=XB_SCORING["proportion_methods"],
    resources:
        mem_mb=16000,
    log:
        f"{LOGS}/extra_batch_knn.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/batch_knn.py"


rule analysis_extra_gather:
    input:
        scores=[f"{SA}/extra_baselines/{s}/scores.csv" for s in SIM_IDS],
        levels=[f"{SA}/extra_baselines/{s}/level_scores.csv" for s in SIM_IDS],
        batch_groups=[f"{SA}/extra_baselines/{s}/batch_groups.csv" for s in SIM_IDS],
        runs=[f"{xb_dir(s, m)}/run.json" for s in SIM_IDS for m in XB_NMF],
    output:
        scores=f"{SA}/extra_baselines/scores_extra.csv",
        levels=f"{SA}/extra_baselines/level_scores_extra.csv",
        batch_groups=f"{SA}/extra_baselines/batch_groups_extra.csv",
        sparsity=f"{SA}/extra_baselines/sparsity_extra.csv",
    params:
        runs=[(s, m) for s in SIM_IDS for m in XB_NMF],
    log:
        f"{LOGS}/extra_gather.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/extra_gather.py"


# ============================================================================================== figures
SIM_FIG_SPECS = {
    # one programme data set (low similarity; PROG_EXAMPLE), drawn with scd.pl.programmes
    "supp_sims_programme_example": dict(
        input=dict(edges=f"{SA}/programme_edges/programme_edges.csv", fit=f"{SA}/programme_edges/{PROG_EXAMPLE}/fit.json",
                   data=f"{SA}/programmes/{PROG_EXAMPLE}/scdef_input.h5ad", h5ad=f"{SA}/programmes/{PROG_EXAMPLE}/input.h5ad",
                   activity=f"{SA}/programmes/{PROG_EXAMPLE}/activity.npy",
                   truth=f"{SA}/programmes/{PROG_EXAMPLE}/truth.json",
                   defacs=f"{BS}/{PROG_EXAMPLE}/data/defacs.csv",
                   programmes=PROGRAMMES_SCORES),       # D: the activity on every data set
        params=dict(dataset=PROG_EXAMPLE, model=f"{SA}/programme_edges/{PROG_EXAMPLE}/model")),
    "supp_readouts": dict(input=dict(programmes=PROGRAMMES_SCORES), params={}),
    # the simulated and the PBMC ablations are two figures
    "supp_ablation": dict(input=dict(sim_programmes=f"{SA}/ablation/sim_programmes.csv",
                                     sim_fits=f"{SA}/ablation/sim_fits.csv",
                                     tests=f"{SA}/ablation/ablation_tests.json"), params={}),
    "supp_ablation_real": dict(input=dict(real_fits=f"{SA}/ablation/real_fits.csv"), params={}),
    "supp_extra_baselines": dict(input=dict(knn_all=f"{BS}/batch_knn.csv",
                                            knn_extra=f"{SA}/extra_baselines/batch_knn_extra.csv",
                                            programmes_extra=f"{SA}/extra_baselines/programs_scores_extra.csv",
                                            programmes=PROGRAMMES_SCORES),
                                 params={}),
    "kappa_grid": dict(input=dict(table=f"{SA}/kappa_grid/kappa_grid.csv"), params=dict(weights=KAP["weights"])),
    "brd_grid": dict(input=dict(table=f"{SA}/hyper_grid/hyper_grid.csv"),
                     params=dict(grids=HGRIDS, de_probs=HYP["de_probs"])),
    "structure_grid": dict(input=dict(table=f"{SA}/hyper_grid/hyper_grid.csv"), params=dict(grids=HGRIDS)),
    "supp_prior_shape": dict(input=dict(table=f"{SA}/hyper_grid/hyper_grid.csv"), params=dict(grids=HGRIDS)),
}

for _name, _spec in SIM_FIG_SPECS.items():

    rule:
        name:
            f"fig_{_name}"
        input:
            **_spec["input"],
        output:
            pdf=f"{FIG}/{_name}.pdf",
            png=f"{FIG}/{_name}.png",
            numbers=f"{NUM}/{_name}.json",
        params:
            figure=_name,
            cfg=SFIG,
            **_spec["params"],
        log:
            f"{LOGS}/fig/{_name}.log",
        conda:
            env("scdef")
        script:
            "../scripts/analyses_sim/figure.py"


# ============================================================================================== reuse
IMPORT_SCRIPT = "../scripts/benchmark/import_run.py"   # copies files, links a model (never writes into the source)

if RU.get("programmes_root") and RU.get("programmes_scdef"):

    rule analysis_programmes_import_scdef:
        output:
            **{f"{lab}_{ext}": f"{SA}/programmes/{{sim}}/{lab}.{ext}" for lab in PROG_FITS for ext in ("npz", "json")},
        params:
            source=lambda w: os.path.join(expand_path(RU["programmes_root"]), w.sim),
            names={f"{lab}_{ext}": f"{lab}.{ext}" for lab in PROG_FITS for ext in ("npz", "json")},
        wildcard_constraints:
            sim=wc(PROG_IDS),
        script:
            IMPORT_SCRIPT

    ruleorder: analysis_programmes_import_scdef > analysis_programmes_scdef

if RU.get("programmes_root") and RU.get("programmes_methods"):

    rule analysis_programmes_import_method:
        output:
            npz=f"{SA}/programmes/{{sim}}/{{method}}.npz",
            json=f"{SA}/programmes/{{sim}}/{{method}}.json",
        params:
            source=lambda w: os.path.join(expand_path(RU["programmes_root"]), w.sim),
            names=lambda w: dict(npz=f"{w.method}.npz", json=f"{w.method}.json"),
        wildcard_constraints:
            sim=wc(PROG_IDS),
            method=wc(PROG_METHODS),
        script:
            IMPORT_SCRIPT

    ruleorder: analysis_programmes_import_method > analysis_programmes_method

if RU.get("programmes_root") and RU.get("ablation_sim"):

    rule analysis_ablation_import_sim:
        output:
            npz=f"{SA}/ablation/sim/{{sim}}/{{variant}}.npz",
            json=f"{SA}/ablation/sim/{{sim}}/{{variant}}.json",
        params:
            source=lambda w: os.path.join(expand_path(RU["programmes_root"]), w.sim),
            names=lambda w: dict(npz=f"scDEF_ablation_{w.variant}.npz", json=f"scDEF_ablation_{w.variant}.json"),
        wildcard_constraints:
            sim=wc(PROG_IDS),
            variant=wc(ABL_VARIANTS),
        script:
            IMPORT_SCRIPT

    ruleorder: analysis_ablation_import_sim > analysis_ablation_sim

if RU.get("ablation_real_root"):

    rule analysis_ablation_import_real:
        output:
            json=f"{SA}/ablation/real/{{data}}_{{variant}}.json",
        params:
            source=expand_path(RU["ablation_real_root"]) if RU.get("ablation_real_root") else None,
            names=lambda w: dict(json=f"{w.data}_{w.variant}.json"),
        wildcard_constraints:
            data=wc(ABL_REAL),
            variant=wc(ABL_VARIANTS),
        script:
            IMPORT_SCRIPT

    ruleorder: analysis_ablation_import_real > analysis_ablation_real

if RU.get("grids_root") and RU.get("kappa_fits"):

    rule analysis_kappa_import_fit:
        output:
            log=f"{SA}/kappa_grid/{{sim}}/w{{w}}/fit.json",
        params:
            source=lambda w: os.path.join(expand_path(RU["grids_root"]), w.sim, "kappa", f"w{w.w}"),
            names={"log": "fit.json"},
            link_model=True,
        wildcard_constraints:
            sim=wc(KAP_IDS),
            w=wc(KAP_W),
        script:
            IMPORT_SCRIPT

    ruleorder: analysis_kappa_import_fit > analysis_kappa_fit

if RU.get("grids_root") and RU.get("hyper_fits"):

    rule analysis_hyper_import_fit:
        output:
            log=f"{SA}/hyper_grid/{{hsim}}/{{setting}}/fit.json",
        params:
            source=lambda w: os.path.join(expand_path(RU["grids_root"]), w.hsim, "grid", w.setting),
            names={"log": "fit.json"},
            link_model=True,
        wildcard_constraints:
            hsim=wc(HYP_IDS),
            setting=wc(HYP_SETTINGS),
        script:
            IMPORT_SCRIPT

    ruleorder: analysis_hyper_import_fit > analysis_hyper_fit

if RU.get("extra_root") and RU.get("extra_methods"):

    rule analysis_extra_import_run:
        output:
            **xb_outputs("{sim}", "{method}"),
        params:
            source=lambda w: os.path.join(expand_path(RU["extra_root"]), w.sim, "methods", w.method),
            names={k.split(".")[0].replace("latent0", "latent"): k for k in METHOD_FILES},
        wildcard_constraints:
            sim=wc(SIM_IDS),
            method=wc(XB_NAMES),
        script:
            IMPORT_SCRIPT

    ruleorder: analysis_extra_import_run > analysis_extra_run

# ============================================================================================== true-depth grid
# Hierarchies of 2 and 4 nested levels beside the benchmark's 3 (config analyses_sim.depth):
# its own generator, preparation, check and figure, so that no rule of the other grids changes. The fits and scores
# reuse grid_fit.py and grid_score.py (wildcard `hsim`, read by grid_fit.py for the record).
DEP = SAC["depth"]
DEP_IDS = [_sid.depth_id(b, d) for d in DEP["depths"] for b in DEP["bases"]]
DEP_CHECK = _sid.depth_id(DEP["check"], 3)
DEP_SETTINGS = {f"n_layers{int(v)}": dict(n_layers=int(v)) for v in DEP["n_layers"]}
DEP_DIR = f"{SA}/depth_grid"


def dep_p(ds):
    base, d = _sid.parse_depth_id(ds)
    return dict(_sid.parse_grid_id(base, BSIM), depth=d)


rule analysis_depth_simulate:
    """One data set of the true-depth grid (simulate_depth.R): the benchmark's generator with `depth` nested levels."""
    input:
        params_rds=f"{BS}/reference/splat_params.rds",
    output:
        counts=f"{DEP_DIR}/{{dsim}}/data/counts.csv",
        meta=f"{DEP_DIR}/{{dsim}}/data/meta.csv",
        defacs=f"{DEP_DIR}/{{dsim}}/data/defacs.csv",
        groups=f"{DEP_DIR}/{{dsim}}/data/groups.csv",
    params:
        depth=lambda w: dep_p(w.dsim)["depth"],
        n_cells=lambda w: dep_p(w.dsim)["n_cells"],
        n_batches=lambda w: dep_p(w.dsim)["n_batches"],
        frac_shared=lambda w: dep_p(w.dsim)["frac_shared"],
        de_fscale=lambda w: dep_p(w.dsim)["de_fscale"],
        de_prob=lambda w: dep_p(w.dsim)["de_prob"],
        batch_facscale=lambda w: dep_p(w.dsim)["batch_facscale"],
        coverage=BSIM["coverage"],
        seed=lambda w: dep_p(w.dsim)["rep"],
    wildcard_constraints:
        dsim=wc(DEP_IDS + [DEP_CHECK]),
    log:
        f"{LOGS}/depth_simulate/{{dsim}}.log",
    conda:
        env("splatter")
    script:
        "../scripts/analyses_sim/simulate_depth.R"


rule analysis_depth_check:
    """simulate_depth.R with depth 3 makes the benchmark's data set."""
    input:
        new_counts=f"{DEP_DIR}/{DEP_CHECK}/data/counts.csv",
        new_meta=f"{DEP_DIR}/{DEP_CHECK}/data/meta.csv",
        new_defacs=f"{DEP_DIR}/{DEP_CHECK}/data/defacs.csv",
        new_groups=f"{DEP_DIR}/{DEP_CHECK}/data/groups.csv",
        bench_counts=f"{BS}/{DEP['check']}/data/counts.csv",
        bench_meta=f"{BS}/{DEP['check']}/data/meta.csv",
        bench_defacs=f"{BS}/{DEP['check']}/data/defacs.csv",
        bench_groups=f"{BS}/{DEP['check']}/data/groups.csv",
    output:
        f"{DEP_DIR}/check_depth3.json",
    log:
        f"{LOGS}/depth_check.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/depth_check.py"


rule analysis_depth_prepare:
    input:
        counts=f"{DEP_DIR}/{{dsim}}/data/counts.csv",
        meta=f"{DEP_DIR}/{{dsim}}/data/meta.csv",
        defacs=f"{DEP_DIR}/{{dsim}}/data/defacs.csv",
    output:
        h5ad=f"{DEP_DIR}/{{dsim}}/input.h5ad",
        scdef_input=f"{DEP_DIR}/{{dsim}}/scdef_input.h5ad",
        truth=f"{DEP_DIR}/{{dsim}}/truth.json",
        nesting=f"{DEP_DIR}/{{dsim}}/nesting.json",
        info=f"{DEP_DIR}/{{dsim}}/input_info.json",
    params:
        sim=BSIM,
        depth=lambda w: dep_p(w.dsim)["depth"],
    wildcard_constraints:
        dsim=wc(DEP_IDS),
    log:
        f"{LOGS}/depth_prepare/{{dsim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/depth_prepare.py"


rule analysis_depth_fit:
    """scDEF with the batch annotations at one number of layers (GPU), as the layers grid."""
    input:
        h5ad=f"{DEP_DIR}/{{hsim}}/scdef_input.h5ad",
        check=f"{DEP_DIR}/check_depth3.json",
    output:
        model=directory(f"{DEP_DIR}/{{hsim}}/{{setting}}/model"),
        log=f"{DEP_DIR}/{{hsim}}/{{setting}}/fit.json",
    params:
        kwargs=lambda w: DEP_SETTINGS[w.setting],
        record=lambda w: dict(setting=w.setting),
        seed=DEP["seed"],
        batch_key=DEP["batch_key"],
    wildcard_constraints:
        hsim=wc(DEP_IDS),
        setting=wc(DEP_SETTINGS),
    resources:
        gpu=1,
        mem_mb=24000,
    threads: 4
    log:
        f"{LOGS}/depth_fit/{{hsim}}_{{setting}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_fit.py"


rule analysis_depth_score:
    input:
        fit=f"{DEP_DIR}/{{hsim}}/{{setting}}/fit.json",
        h5ad=f"{DEP_DIR}/{{hsim}}/input.h5ad",
        scdef_input=f"{DEP_DIR}/{{hsim}}/scdef_input.h5ad",
        groups=f"{DEP_DIR}/{{hsim}}/data/groups.csv",
        truth=f"{DEP_DIR}/{{hsim}}/truth.json",
    output:
        f"{DEP_DIR}/{{hsim}}/{{setting}}/scores.csv",
    params:
        mode="hyper",
        sim=lambda w: _sid.depth_cfg(BSIM, dep_p(w.hsim)["depth"]),
        scoring=BC["scoring"],
    wildcard_constraints:
        hsim=wc(DEP_IDS),
        setting=wc(DEP_SETTINGS),
    threads: 1
    resources:
        mem_mb=8000,
    log:
        f"{LOGS}/depth_score/{{hsim}}_{{setting}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/grid_score.py"


rule analysis_depth_grid:
    input:
        scores=[f"{DEP_DIR}/{ds}/{s}/scores.csv" for ds in DEP_IDS for s in DEP_SETTINGS],
        hyper=f"{SA}/hyper_grid/hyper_grid.csv",
        check=f"{DEP_DIR}/check_depth3.json",
    output:
        f"{DEP_DIR}/depth_grid.csv",
    log:
        f"{LOGS}/depth_grid.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/depth_gather.py"


rule fig_depth_grid:
    input:
        table=f"{DEP_DIR}/depth_grid.csv",
    output:
        pdf=f"{FIG}/supp_depth_grid.pdf",
        png=f"{FIG}/supp_depth_grid.png",
        numbers=f"{NUM}/supp_depth_grid.json",
    params:
        default=DEP["default"],
    log:
        f"{LOGS}/fig/supp_depth_grid.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses_sim/depth_figure.py"
