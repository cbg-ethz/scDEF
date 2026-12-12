"""The real-data benchmark: inputs, the other methods, hierarchical-clustering baselines, scoring, scIB, figures.

Per data set (config benchmarks.real.datasets): the benchmark input built from the prepared data, its marker lists,
each other method at its resolution sweep, the Ward baselines (cut at the layer sizes of the kept scDEF model), one
score record per method (the kept scDEF models are scored as they are, never refitted), and the tables. The DAG is
acyclic: the Ward baselines read the layer sizes from the kept model's fit log, not from a score.
"""

BC = config["benchmarks"]
BREAL = BC["real"]
REAL_SETS = list(BREAL["datasets"])
BR = f"{R}/benchmarks/real"
FIG = f"{R}/figures"
NUM = f"{R}/numbers"
OTHER_METHODS = sorted(set(BC["methods"]["multi_batch"]) | set(BC["methods"]["single_batch"]))
METHOD_FILES = ("outputs.json", "scores.npz", "latent0.npy", "run.json")


def real_batch(d):
    return BREAL["datasets"][d].get("batch")


def real_methods(d):
    return BC["methods"]["multi_batch" if real_batch(d) else "single_batch"]


def real_ward(d):
    if d not in BREAL["ward_datasets"]:
        return []
    emb = BC["ward"]["embeddings_multi" if real_batch(d) else "embeddings_single"]
    return [f"{m}_Ward" for m in emb] + ["Leiden_Ward"]


def real_scdef(d):
    """label -> kind of fit (results/fits/<d>/<kind>/best)."""
    return BREAL["datasets"][d]["scdef"]


def real_labels(d):
    """Every scored method of a data set, in the order of the paper's tables: the other methods, the Ward baselines
    (sorted, as the paper's scorer listed their directories), then scDEF."""
    return real_methods(d) + sorted(real_ward(d)) + list(real_scdef(d))


def real_method_dir(d, m):
    return f"{BR}/{d}/methods/{m}"


def method_outputs(d, m):
    return {k.split(".")[0].replace("latent0", "latent"): f"{real_method_dir(d, m)}/{k}" for k in METHOD_FILES}


def real_metrics(d):
    return BREAL["multi_metrics"] if real_batch(d) else BREAL["single_metrics"]


rule benchmarks_real:
    input:
        [f"{BR}/{d}/scores.csv" for d in REAL_SETS],
        [f"{BR}/scib/{d}_scib.csv" for d in BREAL["scib"]["datasets"]],
        [f"{FIG}/scib_table_{d}.pdf" for d in BREAL["scib"]["tables"]],
        f"{FIG}/realdata_benchmarks.pdf",
        f"{FIG}/supp_realdata_ward.pdf",


# --------------------------------------------------------------------------- inputs
rule bench_real_input:
    """The benchmark input: the prepared cells and genes, counts, the two annotation levels, the batch."""
    input:
        prepared=lambda w: prepared(w.dataset),
    output:
        h5ad=f"{BR}/{{dataset}}/input.h5ad",
        info=f"{BR}/{{dataset}}/input_info.json",
    params:
        spec=lambda w: BREAL["datasets"][w.dataset],
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
    log:
        f"{R}/logs/bench_real_input/{{dataset}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/real_input.py"


rule bench_real_planaria_markers:
    """Planaria markers derived from the annotation (Seurat FindAllMarkers rule), the 2024 marker file being
    unavailable."""
    input:
        h5ad=f"{BR}/planaria/input.h5ad",
    output:
        markers=f"{BR}/planaria/derived_markers.csv",
        full=f"{BR}/planaria/derived_markers_full.csv",
    params:
        settings=BREAL["planaria_markers"],
        fine_key=BREAL["datasets"]["planaria"]["hierarchy_obs"][0],
    log:
        f"{R}/logs/bench_real_planaria_markers.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/planaria_markers.py"


def real_markers_input(w):
    out = {"h5ad": f"{BR}/{w.dataset}/input.h5ad"}
    if BREAL["datasets"][w.dataset]["markers"].get("derived"):
        out["derived"] = f"{BR}/{w.dataset}/derived_markers.csv"
    return out


rule bench_real_markers:
    """The marker lists of a data set matched to its fine labels (none for the human pancreas and the colorectal cancer data)."""
    input:
        unpack(real_markers_input),
    output:
        json=f"{BR}/{{dataset}}/markers.json",
    params:
        spec=lambda w: BREAL["datasets"][w.dataset],
        markers=lambda w: MARKERS.get(BREAL["datasets"][w.dataset]["markers"].get("config"), {}),
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
    log:
        f"{R}/logs/bench_real_markers/{{dataset}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/real_markers.py"


# --------------------------------------------------------------------------- other methods
rule bench_real_method:
    """One other method at its resolution sweep (CPU; scVI and f-scLVM on the GPU)."""
    input:
        h5ad=f"{BR}/{{dataset}}/input.h5ad",
    output:
        **method_outputs("{dataset}", "{method}"),
    params:
        method=lambda w: w.method,
        seed=BREAL["seed"],
        batch_key=lambda w: "Batch" if real_batch(w.dataset) else None,
        cfg=BC["methods"],
        fsclvm_input="scaled",
        threads=BREAL["threads"],
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
        method="|".join(OTHER_METHODS),
    threads: BREAL["threads"]
    resources:
        gpu=lambda w: int(w.method in BC["methods"]["gpu"]),
        mem_mb=64000,
    log:
        f"{R}/logs/bench_real_method/{{dataset}}_{{method}}.log",
    conda:
        env("bench")
    script:
        "../scripts/benchmark/run_method.py"


def real_ward_input(w):
    base = "PCA" if w.variant == "Leiden_Ward" else w.variant[: -len("_Ward")]
    out = dict(h5ad=f"{BR}/{w.dataset}/input.h5ad", reference_fit=fitted(w.dataset, real_scdef(w.dataset)["scDEF"]),
               run=f"{real_method_dir(w.dataset, base)}/run.json",
               latent=f"{real_method_dir(w.dataset, base)}/latent0.npy")
    if w.variant == "Leiden_Ward":
        out["outputs"] = f"{real_method_dir(w.dataset, base)}/outputs.json"
    return out


rule bench_real_ward:
    """A Ward baseline: Ward linkage on a method's embedding (Leiden + Ward: on the Leiden clusters of the PCA run),
    cut at the layer sizes of the kept scDEF model."""
    input:
        unpack(real_ward_input),
    output:
        **method_outputs("{dataset}", "{variant}"),
    params:
        variant=lambda w: w.variant,
        target_sum=BC["methods"]["target_sum"],
        testable_only=BREAL["ward_testable_only"],
        signature_genes_saved=BC["methods"]["signature_genes_saved"],
        threads=BREAL["threads"],
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
        variant=r"[A-Za-z]+_Ward",
    threads: 4
    log:
        f"{R}/logs/bench_real_ward/{{dataset}}_{{variant}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/ward.py"


# --------------------------------------------------------------------------- scoring
def real_score_input(w):
    d, label = w.dataset, w.label
    out = dict(h5ad=f"{BR}/{d}/input.h5ad", markers=f"{BR}/{d}/markers.json",
               # the other methods' genes, whose intersection every method is scored on
               gene_sets=[method_outputs(d, m)["outputs"] for m in real_methods(d)])
    kinds = real_scdef(d)
    if label in kinds:
        out.update(data=prepared(d), fit=fitted(d, kinds[label]),
                   runtime_fit=fitted(d, "batch") if kinds[label] == "decomposed" else fitted(d, kinds[label]))
    else:
        out.update(method_outputs(d, label))
    return out


rule bench_real_score:
    """One method's record: the 2024 metrics (corrected and verbatim), the clustering protocol, the signature
    readouts and the runtime. scDEF: the kept model, loaded on the CPU."""
    input:
        unpack(real_score_input),
    output:
        json=f"{BR}/{{dataset}}/scores/{{label}}.json",
    params:
        bench="real",
        kind=lambda w: "scdef" if w.label in real_scdef(w.dataset) else "method",
        label=lambda w: w.label,
        spec=lambda w: BREAL["datasets"][w.dataset],
        metrics=lambda w: real_metrics(w.dataset),
        scoring=BC["scoring"],
        fit_kind=lambda w: real_scdef(w.dataset).get(w.label),
        threads=BREAL["score_threads"],
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
    threads: 2
    resources:
        mem_mb=32000,
    log:
        f"{R}/logs/bench_real_score/{{dataset}}_{{label}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/score_method.py"


rule bench_real_gather:
    """The tables of one data set: scores.csv (long), scores_wide.csv, scores_2024_verbatim.csv, runtimes.csv."""
    input:
        records=lambda w: [f"{BR}/{w.dataset}/scores/{m}.json" for m in real_labels(w.dataset)],
        info=f"{BR}/{{dataset}}/input_info.json",
        markers=f"{BR}/{{dataset}}/markers.json",
    output:
        scores=f"{BR}/{{dataset}}/scores.csv",
        wide=f"{BR}/{{dataset}}/scores_wide.csv",
        verbatim=f"{BR}/{{dataset}}/scores_2024_verbatim.csv",
        per_type=f"{BR}/{{dataset}}/signature_accuracy_per_type.json",
        runtimes=f"{BR}/{{dataset}}/runtimes.csv",
        settings=f"{BR}/{{dataset}}/settings.json",
    params:
        labels=lambda w: real_labels(w.dataset),
        kinds=lambda w: ["scdef" if m in real_scdef(w.dataset) else "method" for m in real_labels(w.dataset)],
        wide_order=lambda w: list(real_scdef(w.dataset)) + real_methods(w.dataset) + sorted(real_ward(w.dataset)),
        metrics=lambda w: real_metrics(w.dataset),
        scoring=BC["scoring"],
        methods_cfg=BC["methods"],
        scdef=lambda w: real_scdef(w.dataset),
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
    log:
        f"{R}/logs/bench_real_gather/{{dataset}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/gather_real.py"


# --------------------------------------------------------------------------- scIB metrics
rule bench_real_scib_extract:
    """The kept scDEF model's layer-0 weights (the scIB embedding of scDEF)."""
    input:
        h5ad=f"{BR}/{{dataset}}/input.h5ad",
        data=lambda w: prepared(w.dataset),
        fit=lambda w: fitted(w.dataset, real_scdef(w.dataset)["scDEF"]),
    output:
        npy=f"{BR}/scib/scdef_X_L0_{{dataset}}.npy",
    params:
        spec=lambda w: BREAL["datasets"][w.dataset],
    wildcard_constraints:
        dataset="|".join(BREAL["scib"]["datasets"]),
    log:
        f"{R}/logs/bench_real_scib_extract/{{dataset}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/scib_extract.py"


rule bench_real_scib:
    """scIB metrics (scib-metrics defaults) on the saved embeddings."""
    input:
        h5ad=f"{BR}/{{dataset}}/input.h5ad",
        embeddings=lambda w: [f"{BR}/scib/scdef_X_L0_{w.dataset}.npy" if m == "scDEF"
                              else f"{real_method_dir(w.dataset, m)}/latent0.npy" for m in BREAL["scib"]["methods"]],
    output:
        raw=f"{BR}/scib/{{dataset}}_scib.csv",
        scaled=f"{BR}/scib/{{dataset}}_scib_scaled.csv",
    params:
        scib=BREAL["scib"],
        label=lambda w: BREAL["datasets"][w.dataset]["hierarchy_obs"][0],
    wildcard_constraints:
        dataset="|".join(BREAL["scib"]["datasets"]),
    threads: BREAL["scib"]["n_jobs"]
    resources:
        mem_mb=64000,
    log:
        f"{R}/logs/bench_real_scib/{{dataset}}.log",
    conda:
        env("scib")
    script:
        "../scripts/benchmark/scib_run.py"


# --------------------------------------------------------------------------- figures
rule fig_scib_table:
    """Supplementary Figure S17: the scIB table of one data set, drawn by scib-metrics' plot_results_table."""
    input:
        csv=f"{BR}/scib/{{dataset}}_scib.csv",
    output:
        pdf=f"{FIG}/scib_table_{{dataset}}.pdf",
        png=f"{FIG}/scib_table_{{dataset}}.png",
        svg=f"{FIG}/scib_table_{{dataset}}.svg",
        numbers=f"{NUM}/scib_table_{{dataset}}.csv",
    wildcard_constraints:
        dataset="|".join(BREAL["scib"]["tables"]),
    log:
        f"{R}/logs/fig_scib_table/{{dataset}}.log",
    conda:
        env("scib")
    script:
        "../scripts/benchmark/scib_table.py"


def fig_params(name):
    return dict(figure=name, cfg=BC, dpi=BC["figures"]["dpi"].get(name, BC["figures"]["dpi"]["default"]))


rule fig_realdata_benchmarks:
    """Supplementary Figure S11: every real-data benchmark, one row per data set."""
    input:
        scores=[f"{BR}/{d}/scores.csv" for d, _ in BREAL["figure_sets"]],
    output:
        pdf=f"{FIG}/realdata_benchmarks.pdf",
        png=f"{FIG}/realdata_benchmarks.png",
        numbers=f"{NUM}/realdata_benchmarks.csv",
    params:
        **fig_params("realdata_benchmarks"),
    log:
        f"{R}/logs/fig/realdata_benchmarks.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/figure.py"


rule fig_supp_realdata_ward:
    """Supplementary Figure S34: the Ward baselines on the real data."""
    input:
        scores=[f"{BR}/{d}/scores.csv" for d, _ in BREAL["ward_sets"]],
    output:
        pdf=f"{FIG}/supp_realdata_ward.pdf",
        png=f"{FIG}/supp_realdata_ward.png",
        numbers=f"{NUM}/supp_realdata_ward.csv",
    params:
        **fig_params("supp_realdata_ward"),
    log:
        f"{R}/logs/fig/supp_realdata_ward.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/figure.py"


# --------------------------------------------------------------------------- the other methods' seeds
SR = BREAL["seed_robustness"]
SRD = f"{R}/analyses/seed_robustness"


def sr_run_dir(d, m, seed):
    """A method's run at one seed: the benchmark's own run at the benchmark's seed, else a rerun."""
    if int(seed) == int(BREAL["seed"]):
        return real_method_dir(d, m)
    return f"{SRD}/{d}/runs/{m}/seed{seed}"


rule seed_robustness_run:
    """One other method rerun at its benchmark settings with another seed (CPU; f-scLVM on the GPU)."""
    input:
        h5ad=f"{BR}/{{dataset}}/input.h5ad",
    output:
        **{k.split(".")[0].replace("latent0", "latent"): f"{SRD}/{{dataset}}/runs/{{method}}/seed{{seed}}/{k}"
           for k in METHOD_FILES},
    params:
        method=lambda w: w.method,
        seed=lambda w: int(w.seed),
        batch_key=lambda w: "Batch" if real_batch(w.dataset) else None,
        cfg=BC["methods"],
        fsclvm_input="scaled",
        threads=SR["threads"],
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
        method="|".join(OTHER_METHODS),
        seed=r"\d+",
    threads: SR["threads"]
    resources:
        gpu=lambda w: int(w.method in BC["methods"]["gpu"]),
        mem_mb=64000,
    log:
        f"{R}/logs/seed_robustness/{{dataset}}_{{method}}_seed{{seed}}.log",
    conda:
        env("bench")
    script:
        "../scripts/benchmark/run_method.py"


def sr_score_input(w):
    d = w.dataset
    seeds = [int(s) for s in SR["seeds"]]
    return dict(
        h5ad=f"{BR}/{d}/input.h5ad",
        runs=[f"{sr_run_dir(d, m, s)}/run.json" for m in real_methods(d) for s in seeds],
        checks=[f"{SRD}/{d}/runs/{m}/seed{BREAL['seed']}/run.json" for m in SR["check_benchmark_seed"]],
        scores=f"{BR}/{d}/scores.csv",
        scdef_log=fitted(d, SR["scdef_fit"]),
        scdef_assignments=seed_assignments(f"{d}/{SR['scdef_fit']}"),
    )


rule seed_robustness_score:
    """Per seed, each method's cell-type ARI as the benchmark computes it; between every pair of seeds, the ARI of
    the clusters at every level; scDEF's from its kept fit's seeds, not refitted."""
    input:
        unpack(sr_score_input),
    output:
        json=f"{SRD}/{{dataset}}.json",
        pairs=f"{SRD}/{{dataset}}_pairs.csv",
        per_seed=f"{SRD}/{{dataset}}_per_seed.csv",
    params:
        methods=lambda w: real_methods(w.dataset),
        seeds=[int(s) for s in SR["seeds"]],
        benchmark_seed=int(BREAL["seed"]),
        run_dirs=lambda w: {m: {int(s): sr_run_dir(w.dataset, m, s) for s in SR["seeds"]}
                            for m in real_methods(w.dataset)},
        check_dirs=lambda w: {m: f"{SRD}/{w.dataset}/runs/{m}/seed{BREAL['seed']}"
                              for m in SR["check_benchmark_seed"]},
        spec=lambda w: BREAL["datasets"][w.dataset],
        scoring=BC["scoring"],
        cfg=SR,
        methods_cfg=BC["methods"],
        threads=BREAL["score_threads"],
    wildcard_constraints:
        dataset="|".join(REAL_SETS),
    threads: 4
    log:
        f"{R}/logs/seed_robustness/{{dataset}}_score.log",
    conda:
        env("scdef")
    script:
        "../scripts/benchmark/seed_robustness.py"


# --------------------------------------------------------------------------- reuse
REUSE_B = BC.get("reuse", {})

if REUSE_B.get("real_root") and REUSE_B.get("real_methods"):

    rule bench_real_import_method:
        """Copy an earlier run of an other method (config benchmarks.reuse) in place of running it."""
        output:
            **method_outputs("{dataset}", "{method}"),
        params:
            source=lambda w: os.path.join(expand_path(REUSE_B["real_root"]), w.dataset, "methods", w.method),
            names={k.split(".")[0].replace("latent0", "latent"): k for k in METHOD_FILES},
        wildcard_constraints:
            dataset="|".join(REAL_SETS),
            method="|".join(OTHER_METHODS),
        script:
            "../scripts/benchmark/import_run.py"

    ruleorder: bench_real_import_method > bench_real_method

if REUSE_B.get("real_root") and REUSE_B.get("real_ward"):

    rule bench_real_import_ward:
        """Copy an earlier run of a Ward baseline (config benchmarks.reuse) in place of computing it."""
        output:
            **method_outputs("{dataset}", "{variant}"),
        params:
            source=lambda w: os.path.join(expand_path(REUSE_B["real_root"]), w.dataset, "methods", w.variant),
            names={k.split(".")[0].replace("latent0", "latent"): k for k in METHOD_FILES},
        wildcard_constraints:
            dataset="|".join(REAL_SETS),
            variant=r"[A-Za-z]+_Ward",
        script:
            "../scripts/benchmark/import_run.py"

    ruleorder: bench_real_import_ward > bench_real_ward
