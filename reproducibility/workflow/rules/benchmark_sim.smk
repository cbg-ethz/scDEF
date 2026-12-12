"""The simulation benchmark: splatter simulations, scDEF and the other methods, scoring, figures.

30 data sets (config benchmarks.sim): the pbmc3k reference, splatter's estimate, one simulation per id (R), its
preparation and ground truth; scDEF (with and without batch annotations, and with one layer) from every seed, the
lowest final loss kept, and the decompositions at top layers 2 and 1; the other methods; the Ward baselines; one score
record per method; the tables, the analyses and the figures. Every step is a rule: no environment variable or hand-run
step decides what is computed.
"""
import sys

sys.path.insert(0, os.path.join(WORKDIR, "workflow", "scripts"))
from _benchmark import simulation as _sim  # noqa: E402  (the id helpers import nothing)

BSIM = BC["sim"]
BS = f"{R}/benchmarks/sim"
SIM_IDS = _sim.all_ids(BSIM)
SIM_FIT_LABELS = ["scDEF", "scDEF_un", "scDEF_1L"]
SIM_DEC = BSIM["decompositions"]          # label -> top layer


def sim_p(s):
    return _sim.parse_id(s, BSIM)


def sim_multi(s):
    return sim_p(s)["multi"]


def sim_methods(s):
    return BC["methods"]["multi_batch" if sim_multi(s) else "single_batch"]


def sim_ward(s):
    emb = BC["ward"]["embeddings_multi" if sim_multi(s) else "embeddings_single"]
    return [f"{m}_Ward" for m in emb] + ["Leiden_Ward", "scDEF_1L_Ward"]


def sim_fits(s):
    """The scDEF fits of a data set: label -> batch key."""
    if sim_multi(s):
        return {"scDEF": "Batch", "scDEF_un": None, "scDEF_1L": "Batch"}
    return {"scDEF": None, "scDEF_1L": None}


def sim_scdef_scored(s):
    return (["scDEF", "scDEF_un"] + list(SIM_DEC)) if sim_multi(s) else ["scDEF"]


def sim_labels(s):
    """Every scored method of a data set, in the order of the paper's tables."""
    return sim_methods(s) + sim_ward(s) + sim_scdef_scored(s)


def sim_fit_token(s, label):
    return f"{BS}/{s}/scdef/{label}/best/fits.json"


def sim_method_dir(s, m):
    return f"{BS}/{s}/methods/{m}"


def sim_method_outputs(s, m):
    return {k.split(".")[0].replace("latent0", "latent"): f"{sim_method_dir(s, m)}/{k}" for k in METHOD_FILES}


def sim_metrics(s):
    return BSIM["multi_metrics"] if sim_multi(s) else BSIM["single_metrics"]


def sim_reference_raw():
    e = BSIM["reference"]
    return expand_path(e["path"]) if e.get("path") else os.path.join(WORKDIR, e["file"])


SIM_FIGURES = ["fig2_simulations", "supp_sims_all_metrics", "supp_sims_batch_groups",
               "supp_sims_celltypes", "supp_sims_ward", "simulation_procedure",
               "supp_cell_weights", "supp_pc_levels"]


rule benchmarks_sim:
    input:
        f"{BS}/scores_all.csv",
        [f"{FIG}/{n}.pdf" for n in SIM_FIGURES],


# --------------------------------------------------------------------------- data
if not BSIM["reference"].get("path"):

    rule bench_sim_reference_download:
        """scanpy's copy of the 10x 3k PBMCs (sc.datasets.pbmc3k)."""
        output:
            sim_reference_raw(),
        params:
            url=BSIM["reference"]["url"],
            md5=BSIM["reference"]["md5"],
        log:
            f"{R}/logs/download/pbmc3k_raw.log",
        shell:
            "curl -fsSL -o {output} {params.url} > {log} 2>&1 && echo '{params.md5}  {output}' | md5sum -c - >> {log}"


rule bench_sim_reference:
    """The reference counts for splatEstimate, filtered as SeuratData's pbmc3k."""
    input:
        h5ad=sim_reference_raw(),
    output:
        mtx=f"{BS}/reference/pbmc3k_counts.mtx",
        genes=f"{BS}/reference/pbmc3k_genes.txt",
        cells=f"{BS}/reference/pbmc3k_cells.txt",
    params:
        reference=BSIM["reference"],
    log:
        f"{R}/logs/bench_sim_reference.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/sim_reference.py"


rule bench_sim_splat_estimate:
    """splatter's parameters estimated from the reference, with OpenBLAS's thread count fixed (the estimate's last
    digits depend on it)."""
    input:
        mtx=f"{BS}/reference/pbmc3k_counts.mtx",
    output:
        rds=f"{BS}/reference/splat_params.rds",
    params:
        blas_threads=BSIM["estimate_blas_threads"],
        script=os.path.join(WORKDIR, "scripts", "benchmark", "splat_estimate.R"),
    log:
        f"{R}/logs/bench_sim_splat_estimate.log",
    conda:
        env("splatter")
    shell:
        "OPENBLAS_NUM_THREADS={params.blas_threads} OMP_NUM_THREADS={params.blas_threads} "
        "Rscript {params.script} {input.mtx} {output.rds} > {log} 2>&1"


rule bench_sim_simulate:
    """One simulated data set: three nested levels of groups (2, 4, 8) and the batches of its scenario."""
    input:
        params_rds=f"{BS}/reference/splat_params.rds",
    output:
        counts=f"{BS}/{{sim}}/data/counts.csv",
        meta=f"{BS}/{{sim}}/data/meta.csv",
        markers=f"{BS}/{{sim}}/data/markers.csv",
        defacs=f"{BS}/{{sim}}/data/defacs.csv",
        groups=f"{BS}/{{sim}}/data/groups.csv",
    params:
        n_cells=lambda w: sim_p(w.sim)["n_cells"],
        n_batches=lambda w: sim_p(w.sim)["n_batches"],
        frac_shared=lambda w: sim_p(w.sim)["frac_shared"],
        de_fscale=lambda w: sim_p(w.sim)["de_fscale"],
        de_prob=lambda w: sim_p(w.sim)["de_prob"],
        batch_facscale=lambda w: sim_p(w.sim)["batch_facscale"],
        coverage=BSIM["coverage"],
        seed=lambda w: sim_p(w.sim)["rep"],
    wildcard_constraints:
        sim="|".join(SIM_IDS),
    log:
        f"{R}/logs/bench_sim_simulate/{{sim}}.log",
    conda:
        env("splatter")
    script:
        "../scripts/benchmark/simulate.R"


rule bench_sim_prepare:
    """The benchmark input of one simulated data set, the nesting check (stops if the levels do not nest) and the
    ground truth of each level."""
    input:
        counts=f"{BS}/{{sim}}/data/counts.csv",
        meta=f"{BS}/{{sim}}/data/meta.csv",
        markers=f"{BS}/{{sim}}/data/markers.csv",
        defacs=f"{BS}/{{sim}}/data/defacs.csv",
    output:
        h5ad=f"{BS}/{{sim}}/input.h5ad",
        markers=f"{BS}/{{sim}}/markers.json",
        truth=f"{BS}/{{sim}}/truth.json",
        nesting=f"{BS}/{{sim}}/nesting.json",
        info=f"{BS}/{{sim}}/input_info.json",
    params:
        sim=BSIM,
    wildcard_constraints:
        sim="|".join(SIM_IDS),
    log:
        f"{R}/logs/bench_sim_prepare/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/sim_prepare.py"


rule bench_sim_scdef_input:
    """The input of the scDEF fits: counts, log-normalized X and the PCA the hierarchical initialization reads."""
    input:
        h5ad=f"{BS}/{{sim}}/input.h5ad",
    output:
        h5ad=f"{BS}/{{sim}}/scdef_input.h5ad",
    params:
        sim=BSIM,
    wildcard_constraints:
        sim="|".join(SIM_IDS),
    log:
        f"{R}/logs/bench_sim_scdef_input/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/sim_scdef_input.py"


# --------------------------------------------------------------------------- scDEF
rule bench_sim_fit_seed:
    """scDEF from one seed, learn() (GPU). scDEF: with the batch key on four batches; scDEF_un: without; scDEF_1L: one
    layer of factors, with the batch key on four batches."""
    input:
        h5ad=f"{BS}/{{sim}}/scdef_input.h5ad",
    output:
        model=temp(directory(f"{BS}/{{sim}}/scdef/{{label}}/seed{{seed}}/model")),
        record=f"{BS}/{{sim}}/scdef/{{label}}/seed{{seed}}/fit.json",
    params:
        label=lambda w: w.label,
        seed=lambda w: int(w.seed),
        batch_key=lambda w: sim_fits(w.sim)[w.label],
        layer_sizes=lambda w: BSIM["one_layer_sizes"] if w.label == "scDEF_1L" else None,
        label_key=BSIM["hierarchy_obs"][0],
    wildcard_constraints:
        sim="|".join(SIM_IDS),
        label="|".join(SIM_FIT_LABELS),
        seed=r"\d+",
    resources:
        gpu=1,
        mem_mb=24000,
    threads: 4
    log:
        f"{R}/logs/bench_sim_fit_seed/{{sim}}_{{label}}_{{seed}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/sim_fit_seed.py"


rule bench_sim_select:
    """Keep the seed with the lowest final loss."""
    input:
        models=expand(f"{BS}/{{{{sim}}}}/scdef/{{{{label}}}}/seed{{seed}}/model", seed=SEEDS),
        records=expand(f"{BS}/{{{{sim}}}}/scdef/{{{{label}}}}/seed{{seed}}/fit.json", seed=SEEDS),
    output:
        model=directory(f"{BS}/{{sim}}/scdef/{{label}}/best/model"),
        log=f"{BS}/{{sim}}/scdef/{{label}}/best/fits.json",
    params:
        batch_key=lambda w: sim_fits(w.sim)[w.label],
    wildcard_constraints:
        sim="|".join(SIM_IDS),
        label="|".join(SIM_FIT_LABELS),
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/sim_select.py"


rule bench_sim_decompose:
    """Decompose the kept model with batch annotations at the top layer of the label (2 or 1) and filter it (GPU)."""
    input:
        fitted=lambda w: sim_fit_token(w.sim, "scDEF"),
        h5ad=f"{BS}/{{sim}}/scdef_input.h5ad",
    output:
        model=directory(f"{BS}/{{sim}}/scdef/{{label}}/best/model"),
        log=f"{BS}/{{sim}}/scdef/{{label}}/best/fits.json",
    params:
        top_layer=lambda w: SIM_DEC[w.label],
        filter=config["decomposition"]["filter"],
    wildcard_constraints:
        sim="|".join(i for i in SIM_IDS if not i.startswith("single")),
        label="|".join(SIM_DEC),
    resources:
        gpu=1,
        mem_mb=24000,
    log:
        f"{R}/logs/bench_sim_decompose/{{sim}}_{{label}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/sim_decompose.py"


# --------------------------------------------------------------------------- other methods and Ward baselines
rule bench_sim_method:
    """One other method on one simulated data set; seed = replicate; f-scLVM on log-normalized counts."""
    input:
        h5ad=f"{BS}/{{sim}}/input.h5ad",
    output:
        **sim_method_outputs("{sim}", "{method}"),
    params:
        method=lambda w: w.method,
        seed=lambda w: sim_p(w.sim)["rep"],
        batch_key=lambda w: "Batch" if sim_multi(w.sim) else None,
        cfg=BC["methods"],
        fsclvm_input="lognorm",
        threads=BSIM["threads"],
    wildcard_constraints:
        sim="|".join(SIM_IDS),
        method="|".join(OTHER_METHODS),
    threads: BSIM["threads"]
    resources:
        gpu=lambda w: int(w.method in BC["methods"]["gpu"]),
        mem_mb=16000,
    log:
        f"{R}/logs/bench_sim_method/{{sim}}_{{method}}.log",
    conda:
        env("bench")
    script:
        "../scripts/benchmark/run_method.py"


def sim_ward_input(w):
    out = dict(h5ad=f"{BS}/{w.sim}/input.h5ad", reference_fit=sim_fit_token(w.sim, "scDEF"))
    if w.variant == "scDEF_1L_Ward":
        out.update(fit=sim_fit_token(w.sim, "scDEF_1L"), scdef_input=f"{BS}/{w.sim}/scdef_input.h5ad")
    else:
        base = "PCA" if w.variant == "Leiden_Ward" else w.variant[: -len("_Ward")]
        out.update(run=f"{sim_method_dir(w.sim, base)}/run.json", latent=f"{sim_method_dir(w.sim, base)}/latent0.npy")
        if w.variant == "Leiden_Ward":
            out["outputs"] = f"{sim_method_dir(w.sim, base)}/outputs.json"
    return out


rule bench_sim_ward:
    """A Ward baseline of one simulated data set (Ward on an embedding, Leiden + Ward, one-layer scDEF + Ward)."""
    input:
        unpack(sim_ward_input),
    output:
        **sim_method_outputs("{sim}", "{variant}"),
    params:
        variant=lambda w: w.variant,
        target_sum=BC["methods"]["target_sum"],
        testable_only=BSIM["ward_testable_only"],
        signature_genes_saved=BC["methods"]["signature_genes_saved"],
        one_layer_sizes=BSIM["one_layer_sizes"],
        threads=BSIM["threads"],
    wildcard_constraints:
        sim="|".join(SIM_IDS),
        variant=r"[A-Za-z0-9_]+_Ward",
    threads: 2
    log:
        f"{R}/logs/bench_sim_ward/{{sim}}_{{variant}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/ward.py"


# --------------------------------------------------------------------------- scoring
def sim_score_input(w):
    s, label = w.sim, w.label
    out = dict(h5ad=f"{BS}/{s}/input.h5ad", markers=f"{BS}/{s}/markers.json", truth=f"{BS}/{s}/truth.json",
               groups=f"{BS}/{s}/data/groups.csv")
    if label in sim_scdef_scored(s):
        out.update(data=f"{BS}/{s}/scdef_input.h5ad", fit=sim_fit_token(s, label))
    else:
        out.update(sim_method_outputs(s, label))
    return out


rule bench_sim_score:
    """One method's record on one simulated data set: the 2024 metrics, the protocol, level recovery and signatures,
    batch-specific and shared groups, layer sizes, runtime."""
    input:
        unpack(sim_score_input),
    output:
        json=f"{BS}/{{sim}}/scores/{{label}}.json",
    params:
        bench="sim",
        kind=lambda w: "scdef" if w.label in sim_scdef_scored(w.sim) else "method",
        label=lambda w: w.label,
        multi=lambda w: sim_multi(w.sim),
        metrics=lambda w: sim_metrics(w.sim),
        scoring=BC["scoring"],
        sim=BSIM,
        methods=BC["methods"],
        top_layer=lambda w: SIM_DEC.get(w.label),
        threads=BSIM["score_threads"],
    wildcard_constraints:
        sim="|".join(SIM_IDS),
    threads: 2
    resources:
        mem_mb=8000,
    log:
        f"{R}/logs/bench_sim_score/{{sim}}_{{label}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/score_method.py"


rule bench_sim_gather_dataset:
    """The tables of one simulated data set."""
    input:
        records=lambda w: [f"{BS}/{w.sim}/scores/{m}.json" for m in sim_labels(w.sim)],
    output:
        scores=f"{BS}/{{sim}}/scores.csv",
        verbatim=f"{BS}/{{sim}}/scores_2024_verbatim.csv",
        levels=f"{BS}/{{sim}}/level_scores.csv",
        sizes=f"{BS}/{{sim}}/layer_sizes.csv",
        batch_groups=f"{BS}/{{sim}}/batch_groups.csv",
        runtimes=f"{BS}/{{sim}}/runtimes.csv",
        details=f"{BS}/{{sim}}/level_details.json",
        per_type=f"{BS}/{{sim}}/signature_accuracy_per_type.json",
        settings=f"{BS}/{{sim}}/settings.json",
    params:
        labels=lambda w: sim_labels(w.sim),
        base=lambda w: _sim.base(w.sim, BSIM),
        design=lambda w: sim_p(w.sim),
        metrics=lambda w: sim_metrics(w.sim),
        scoring=BC["scoring"],
    wildcard_constraints:
        sim="|".join(SIM_IDS),
    log:
        f"{R}/logs/bench_sim_gather_dataset/{{sim}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/gather_sim_dataset.py"


rule bench_sim_gather:
    """The tables over the 30 data sets."""
    input:
        scores=[f"{BS}/{s}/scores.csv" for s in SIM_IDS],
        verbatim=[f"{BS}/{s}/scores_2024_verbatim.csv" for s in SIM_IDS],
        levels=[f"{BS}/{s}/level_scores.csv" for s in SIM_IDS],
        sizes=[f"{BS}/{s}/layer_sizes.csv" for s in SIM_IDS],
        batch_groups=[f"{BS}/{s}/batch_groups.csv" for s in SIM_IDS],
        runs=[f"{sim_method_dir(s, m)}/run.json" for s in SIM_IDS for m in sim_methods(s) + sim_ward(s)],
        fit_tokens=[sim_fit_token(s, f) for s in SIM_IDS for f in list(sim_fits(s)) + (list(SIM_DEC) if sim_multi(s)
                                                                                         else [])],
    output:
        scores=f"{BS}/scores_all.csv",
        verbatim=f"{BS}/scores_all_2024_verbatim.csv",
        levels=f"{BS}/level_scores_all.csv",
        sizes=f"{BS}/layer_sizes_all.csv",
        batch_groups=f"{BS}/batch_groups_all.csv",
        status=f"{BS}/status_all.csv",
        medians=f"{BS}/summary_medians.csv",
    params:
        run_status=[(m, _sim.base(s, BSIM)) for s in SIM_IDS for m in sim_methods(s) + sim_ward(s)],
        fit_status=[(f, _sim.base(s, BSIM)) for s in SIM_IDS for f in list(sim_fits(s)) + (list(SIM_DEC)
                                                                                          if sim_multi(s) else [])],
    log:
        f"{R}/logs/bench_sim_gather.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/gather_sim.py"


# --------------------------------------------------------------------------- analyses
rule bench_sim_cell_weights:
    """The distribution of the factor weights of each cell (scDEF layers 0 and 1, NMF, scHPF) over the 30 data sets."""
    input:
        fits=[sim_fit_token(s, "scDEF") for s in SIM_IDS],
        scdef_inputs=[f"{BS}/{s}/scdef_input.h5ad" for s in SIM_IDS],
        nmf_latent=[f"{sim_method_dir(s, 'NMF')}/latent0.npy" for s in SIM_IDS],
        nmf_scores=[f"{sim_method_dir(s, 'NMF')}/scores.npz" for s in SIM_IDS],
        schpf_latent=[f"{sim_method_dir(s, 'scHPF')}/latent0.npy" for s in SIM_IDS],
    output:
        csv=f"{BS}/cell_weights.csv",
        summary=f"{BS}/cell_weights_summary.csv",
    params:
        ids=SIM_IDS,
        bases=[{k: v for k, v in _sim.base(s, BSIM).items() if k != "de_fscale"} for s in SIM_IDS],
        series=[["scDEF", 0], ["scDEF", 1], ["NMF", 0], ["scHPF", 0]],
    resources:
        mem_mb=16000,
    log:
        f"{R}/logs/bench_sim_cell_weights.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/cell_weights.py"


rule bench_sim_pc_levels:
    """For each PC of the PCA embedding, the fraction of its variance explained by each level and the batch."""
    input:
        h5ad=[f"{BS}/{s}/input.h5ad" for s in SIM_IDS],
        latent=[f"{sim_method_dir(s, 'PCA')}/latent0.npy" for s in SIM_IDS],
    output:
        csv=f"{BS}/pc_levels.csv",
    params:
        bases=[_sim.base(s, BSIM) for s in SIM_IDS],
        multi=[sim_multi(s) for s in SIM_IDS],
    log:
        f"{R}/logs/bench_sim_pc_levels.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/pc_levels.py"


SIM_DISTINCT = [s for s in SIM_IDS if _sim.base(s, BSIM)["scenario"] == "distinct"]
LAYER_MODELS = {"scDEF_un": None, "scDEF": None, "scDEF_decomposed": "decomposed"}


rule bench_sim_layer_batches:
    """Batches layer by layer on the data sets with distinct batches (Supplementary Figure sims_batch_groups B, C):
    batch ARI within the shared groups and ARI between batch-specific siblings, per layer of the
    three scDEF models and per Leiden level of PCA and Harmony."""
    input:
        data=[f"{BS}/{s}/scdef_input.h5ad" for s in SIM_DISTINCT],
        h5ad=[f"{BS}/{s}/input.h5ad" for s in SIM_DISTINCT],
        fits=[sim_fit_token(s, m) for s in SIM_DISTINCT for m in LAYER_MODELS],
        outputs=[f"{sim_method_dir(s, m)}/outputs.json" for s in SIM_DISTINCT for m in ("PCA", "Harmony")],
    output:
        csv=f"{BS}/layer_batches.csv",
    params:
        bases=[_sim.base(s, BSIM) for s in SIM_DISTINCT],
        bs=BS,
        models=LAYER_MODELS,
        methods=["PCA", "Harmony"],
        levels=4,
    resources:
        mem_mb=16000,
    log:
        f"{R}/logs/bench_sim_layer_batches.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/layer_batches.py"


# --------------------------------------------------------------------------- figures
# Shared and batch-specific groups from the nearest neighbors of each representation.
# k: the number of neighbors of the scoring's neighbor graph (scanpy's default). nSBM has no representation.
BATCH_KNN_K = 15
BATCH_KNN_METHODS = [m for m in BC["methods"]["multi_batch"] if m != "nSBM"]
BATCH_KNN_SCDEF = ["scDEF", "scDEF_decomposed"]


def batch_knn_datasets(methods, method_dir, with_scdef):
    return {s: dict(h5ad=f"{BS}/{s}/input.h5ad", groups=f"{BS}/{s}/data/groups.csv",
                    scdef_input=f"{BS}/{s}/scdef_input.h5ad",
                    scdef={lab: dict(model=os.path.join(os.path.dirname(sim_fit_token(s, lab)), "model"),
                                     top_layer=SIM_DEC.get(lab)) for lab in BATCH_KNN_SCDEF} if with_scdef else {},
                    methods={m: f"{method_dir(s, m)}/latent0.npy" for m in methods})
            for s in SIM_DISTINCT}


rule bench_sim_batch_knn:
    """Shared and batch-specific groups from the nearest neighbors of each representation, on the data sets with
    distinct batches (_benchmark.evaluation.knn_batch_groups)."""
    input:
        h5ad=[f"{BS}/{s}/input.h5ad" for s in SIM_DISTINCT],
        groups=[f"{BS}/{s}/data/groups.csv" for s in SIM_DISTINCT],
        data=[f"{BS}/{s}/scdef_input.h5ad" for s in SIM_DISTINCT],
        fits=[sim_fit_token(s, lab) for s in SIM_DISTINCT for lab in BATCH_KNN_SCDEF],
        latents=[f"{sim_method_dir(s, m)}/latent0.npy" for s in SIM_DISTINCT for m in BATCH_KNN_METHODS],
    output:
        csv=f"{BS}/batch_knn.csv",
    params:
        datasets=batch_knn_datasets(BATCH_KNN_METHODS, sim_method_dir, True),
        k=BATCH_KNN_K,
        proportion_methods=BC["scoring"]["proportion_methods"],
    resources:
        mem_mb=16000,
    log:
        f"{R}/logs/bench_sim_batch_knn.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/batch_knn.py"


SIM_FIG_INPUTS = {
    "fig2_simulations": dict(scores=f"{BS}/scores_all.csv", programs=f"{R}/analyses/programmes/programs_scores.csv",
                             levels=f"{BS}/level_scores_all.csv"),   # rules/analyses_sim.smk
    "supp_sims_all_metrics": dict(scores=f"{BS}/scores_all.csv"),
    "supp_sims_batch_groups": dict(scores=f"{BS}/scores_all.csv", layers=f"{BS}/layer_batches.csv",
                                   knn=f"{BS}/batch_knn.csv"),
    "supp_sims_celltypes": dict(scores=f"{BS}/scores_all.csv"),
    "supp_sims_ward": dict(levels=f"{BS}/level_scores_all.csv", scores=f"{BS}/scores_all.csv"),
    # C: UMAPs of the PCA of one data set with one batch at each similarity
    "simulation_procedure": dict(low_h5ad=f"{BS}/single_fs2.0_r0/input.h5ad",
                                 low_pca=f"{BS}/single_fs2.0_r0/methods/PCA/latent0.npy",
                                 high_h5ad=f"{BS}/single_fs0.5_r0/input.h5ad",
                                 high_pca=f"{BS}/single_fs0.5_r0/methods/PCA/latent0.npy"),
    "supp_cell_weights": dict(csv=f"{BS}/cell_weights.csv"),
    "supp_pc_levels": dict(csv=f"{BS}/pc_levels.csv"),
}

for _name, _inputs in SIM_FIG_INPUTS.items():

    rule:
        name:
            f"fig_{_name}"
        input:
            **_inputs,
        output:
            pdf=f"{FIG}/{_name}.pdf",
            png=f"{FIG}/{_name}.png",
            numbers=f"{NUM}/{_name}.csv",
        params:
            **fig_params(_name),
        log:
            f"{R}/logs/fig/{_name}.log",
        conda:
            env("scdef")
        script:
            "../scripts/benchmark/figure.py"


# --------------------------------------------------------------------------- reuse
if REUSE_B.get("sim_root") and REUSE_B.get("sim_methods"):

    rule bench_sim_import_method:
        """Copy an earlier run of an other method (config benchmarks.reuse) in place of running it."""
        output:
            **sim_method_outputs("{sim}", "{method}"),
        params:
            source=lambda w: os.path.join(expand_path(REUSE_B["sim_root"]), w.sim, "methods", w.method),
            names={k.split(".")[0].replace("latent0", "latent"): k for k in METHOD_FILES},
        wildcard_constraints:
            sim="|".join(SIM_IDS),
            method="|".join(m for m in OTHER_METHODS if m != "nSBM"),
        script:
            "../scripts/benchmark/import_run.py"

    # nSBM with seed 0 (replicate 0) was unseeded in the paper's runs and cannot be reproduced; it is always run here,
    # with benchmarks.methods.nsbm_seed_for_zero. The other replicates' nSBM runs reproduce bit for bit and are imported.
    rule bench_sim_import_nsbm:
        """Copy an earlier nSBM run of a replicate with a non-zero seed (config benchmarks.reuse)."""
        output:
            **sim_method_outputs("{sim}", "nSBM"),
        params:
            source=lambda w: os.path.join(expand_path(REUSE_B["sim_root"]), w.sim, "methods", "nSBM"),
            names={k.split(".")[0].replace("latent0", "latent"): k for k in METHOD_FILES},
        wildcard_constraints:
            sim="|".join(i for i in SIM_IDS if sim_p(i)["rep"] != 0),
        script:
            "../scripts/benchmark/import_run.py"

    ruleorder: bench_sim_import_method > bench_sim_method
    ruleorder: bench_sim_import_nsbm > bench_sim_method

if REUSE_B.get("sim_root") and REUSE_B.get("sim_ward"):

    rule bench_sim_import_ward:
        """Copy an earlier run of a Ward baseline (config benchmarks.reuse) in place of computing it."""
        output:
            **sim_method_outputs("{sim}", "{variant}"),
        params:
            source=lambda w: os.path.join(expand_path(REUSE_B["sim_root"]), w.sim, "methods", w.variant),
            names={k.split(".")[0].replace("latent0", "latent"): k for k in METHOD_FILES},
        wildcard_constraints:
            sim="|".join(SIM_IDS),
            variant=r"[A-Za-z0-9_]+_Ward",
        script:
            "../scripts/benchmark/import_run.py"

    ruleorder: bench_sim_import_ward > bench_sim_ward

if REUSE_B.get("sim_root") and REUSE_B.get("sim_fits"):

    rule bench_sim_import_fit:
        """Import a kept scDEF fit or decomposition of an earlier run: its fit log copied, its model linked (a relative
        link that Snakemake does not know, such that nothing is written into the source)."""
        output:
            log=f"{BS}/{{sim}}/scdef/{{label}}/best/fits.json",
        params:
            source=lambda w: os.path.join(expand_path(REUSE_B["sim_root"]), w.sim, "scdef", w.label),
            names={"log": "fit.json"},
            link_model=True,
        wildcard_constraints:
            sim="|".join(SIM_IDS),
            label="|".join(SIM_FIT_LABELS + list(SIM_DEC)),
        script:
            "../scripts/benchmark/import_run.py"

    ruleorder: bench_sim_import_fit > bench_sim_select
    ruleorder: bench_sim_import_fit > bench_sim_decompose
