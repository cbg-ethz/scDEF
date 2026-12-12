"""Analyses of the real-data models: programme evaluations (perturbation, replication), the cell split of the real-data ablation,
healthy against tumour epithelium, the HGSOC treatment analysis and its check across seeds, transition paths.

Settings: config/figures.yaml (key `figures`); choices tied to the paper's models: config/picks.yaml. Inputs that this
workflow does not compute yet, or computes only on a GPU, can be read from the outputs of the paper's scripts
(`figures.external`); each input function below says what replaces them.
"""
import yaml

FIGCFG = config["figures"]
PICKS = yaml.safe_load(open(expand_path(FIGCFG.get("picks_file", "config/picks.yaml"))))
AN = f"{R}/analyses"
FIG = f"{R}/figures"
NUM = f"{R}/numbers"
LOGA = f"{R}/logs/analyses"
LOGF = f"{R}/logs/figures"
FE = FIGCFG["factor_evals"]
COH = FIGCFG["coherence"]
HG = FIGCFG["hgsoc"]


def external(key):
    """A path of `figures.external`, or None when the workflow computes the input itself."""
    v = FIGCFG.get("external", {}).get(key)
    return expand_path(v) if isinstance(v, str) and v else None


def picks(dataset, kind):
    return PICKS.get(dataset, {}).get(kind, {})


# ----------------------------------------------------------------------------- inputs of the real-data benchmark


def benchmark_input(d):
    """The benchmark's shared input of a data set (its annotation columns "Batch" and "Coarse cell types"); without
    `figures.external.realdata_benchmark`, the output of rules/benchmark_real.smk."""
    rdo = external("realdata_benchmark")
    return f"{rdo}/{d}/input.h5ad" if rdo else f"{R}/benchmarks/real/{d}/input.h5ad"


def benchmark_method_dir(d, method):
    """The outputs of another method on a data set: outputs.json, scores.npz, latent0.npy; without
    `figures.external.realdata_benchmark`, the output of rules/benchmark_real.smk."""
    rdo = external("realdata_benchmark")
    return f"{rdo}/{d}/methods/{method}" if rdo else f"{R}/benchmarks/real/{d}/methods/{method}"


def method_files(d, method):
    files = ["outputs.json", "scores.npz"] + (["latent0.npy"] if method in ("NMF", "scHPF", "fscLVM", "PCA") else [])
    return [os.path.join(benchmark_method_dir(d, method), f) for f in files]


# ----------------------------------------------------------------------------- programme evaluations

READOUTS = "confidence|weights|share|weightshare"
PERT = FE["perturb"]
REP = FE["replicate"]


rule analysis_factor_evals_perturb:
    """Which programme separates stimulated from control cells in each cell type (interferon PBMCs)."""
    input:
        benchmark_input=benchmark_input(PERT["dataset"]),
        data=prepared(PERT["dataset"]),
        models=[fitted(PERT["dataset"], k) for k in PERT["kinds"].values()],
        methods=[f for m in PERT["methods"] for f in method_files(PERT["dataset"], m)],
    output:
        components=f"{AN}/factor_evals/perturb_components_{{readout}}.csv",
        summary=f"{AN}/factor_evals/perturb_summary_{{readout}}.csv",
    params:
        cfg=PERT,
        isg=FIGCFG["batch"]["isg"],
        n_rank=FE["n_rank"],
        method_dirs=[benchmark_method_dir(PERT["dataset"], m) for m in PERT["methods"]],
    wildcard_constraints:
        readout=READOUTS,
    resources:
        mem_mb=32000,
    log:
        f"{LOGA}/factor_evals_perturb_{{readout}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/factor_evals_perturb.py"


rule analysis_factor_evals_replicate:
    """Do programmes, and their parents, have counterparts in the other PBMC data sets."""
    input:
        benchmark_inputs=[benchmark_input(d) for d in REP["datasets"]],
        data=[prepared(d) for d in REP["datasets"]],
        models=[fitted(d, k) for d, k in REP["datasets"].items()],
        methods=[f for d in REP["datasets"] for m in REP["methods"] for f in method_files(d, m)],
    output:
        components=f"{AN}/factor_evals/replicate_components_{{readout}}.csv",
        tree=f"{AN}/factor_evals/replicate_tree_{{readout}}.csv",
        summary=f"{AN}/factor_evals/replicate_summary_{{readout}}.csv",
    params:
        cfg=REP,
        n_rank=FE["n_rank"],
        method_dirs={d: [benchmark_method_dir(d, m) for m in REP["methods"]] for d in REP["datasets"]},
    wildcard_constraints:
        readout=READOUTS,
    resources:
        mem_mb=32000,
    log:
        f"{LOGA}/factor_evals_replicate_{{readout}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/factor_evals_replicate.py"


# ----------------------------------------------------------------------------- the cell split of the real-data ablation

def coh_split(d, seed):
    return f"{AN}/coherence/{d}_s{seed}/split.json"


rule analysis_coherence_split:
    input:
        data=lambda w: prepared(w.data),
    output:
        f"{AN}/coherence/{{data}}_s{{seed}}/split.json",
    params:
        test_fraction=COH["test_fraction"],
    wildcard_constraints:
        data="|".join(COH["splits"]),
        seed=r"\d+",
    log:
        f"{LOGA}/coherence_split_{{data}}_s{{seed}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/coherence_split.py"


# ----------------------------------------------------------------------------- healthy and tumour epithelium


rule analysis_healthy_tumour:
    input:
        data=prepared("crc_epithelium"),
        fitted=fitted("crc_epithelium", "batch"),
    output:
        measures=f"{AN}/healthy_tumour/measures.json",
        factors=f"{AN}/healthy_tumour/measures_factors.csv",
        de_genes=f"{AN}/healthy_tumour/measures_de_genes.csv",
    params:
        cfg=FIGCFG["healthy_tumour"],
    resources:
        mem_mb=16000,
    log:
        f"{LOGA}/healthy_tumour.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/healthy_tumour_measure.py"


rule analysis_healthy_tumour_pair:
    """Tumour epithelium of one patient against normal epithelium of another, the two batches coinciding with the
    tissue, fitted with and without batch annotations."""
    input:
        data=prepared("crc_epithelium_pair"),
        nobatch=fitted("crc_epithelium_pair", "nobatch"),
        batch=fitted("crc_epithelium_pair", "batch"),
    output:
        measures=f"{AN}/healthy_tumour_pair/measures.json",
        factors=f"{AN}/healthy_tumour_pair/measures_factors.csv",
        genes=f"{AN}/healthy_tumour_pair/measures_genes.csv",
    params:
        cfg=FIGCFG["healthy_tumour"],
    resources:
        mem_mb=16000,
    log:
        f"{LOGA}/healthy_tumour_pair.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/healthy_tumour_pair_measure.py"


# ----------------------------------------------------------------------------- colorectal patients

CRC = FIGCFG["crc"]


rule analysis_crc_patients:
    """How each method mixes the patients of the colorectal data within the tumour cells and within the shared cell
    types: the patient ARI of its Leiden clusters, and the patient purity of its levels."""
    input:
        benchmark_input=f"{BR}/crc/input.h5ad",
        data=prepared("crc"),
        batch=fitted("crc", "batch"),
        decomposed=fitted("crc", "decomposed"),
        methods=[f"{real_method_dir('crc', m)}/{f}" for m in CRC["methods"] for f in ("outputs.json", "latent0.npy")],
    output:
        measures=f"{AN}/crc_patients/measures.json",
    params:
        cfg=CRC,
        scoring=BC["scoring"],
        method_dirs={m: real_method_dir("crc", m) for m in CRC["methods"]},
    resources:
        mem_mb=32000,
    log:
        f"{LOGA}/crc_patients.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/crc_patients.py"


# ----------------------------------------------------------------------------- HGSOC

HGT = FIGCFG["hgsoc_treatment"]
HGS = FIGCFG["hgsoc_seeds"]


def hgsoc_enrichment():
    """Enrichr results of the HGSOC factors: the paper's cache (`figures.external.hgsoc_enrichment`), or rule
    analysis_hgsoc_enrichment (network)."""
    return external("hgsoc_enrichment") or f"{AN}/hgsoc/factor_enrichment.csv"


def hgsoc_seed_model(seed):
    """The HGSOC fit of one seed: a saved model of the paper (`figures.external.hgsoc_seed_models`, a directory), or
    the token of rule analysis_hgsoc_seed_fit (the model is next to it)."""
    ext = external("hgsoc_seed_models")
    return ext.format(seed=seed) if ext else f"{AN}/hgsoc/seeds/seed{seed}/fit.json"


def hgsoc_seed_model_dir(seed):
    p = hgsoc_seed_model(seed)
    return p if not p.endswith(".json") else model_dir(p)


rule analysis_hgsoc_enrichment:
    """Over-representation of each factor's top genes in two Enrichr libraries (network access)."""
    input:
        data=prepared("hgsoc"),
        fitted=fitted("hgsoc", HG["fig6_model"]),
    output:
        f"{AN}/hgsoc/factor_enrichment.csv",
    params:
        cfg=HG,
        kind=HG["fig6_model"],
    log:
        f"{LOGA}/hgsoc_enrichment.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/hgsoc_enrichment.py"


rule analysis_hgsoc_treatment:
    """Treatment within patients, on a kept HGSOC fit (the batch-annotated one for the text)."""
    input:
        data=prepared("hgsoc"),
        fitted=lambda w: fitted("hgsoc", w.kind),
    output:
        f"{AN}/hgsoc/treatment_{{kind}}.json",
    params:
        cfg=HGT,
        hgsoc=HG,
        kind=lambda w: w.kind,
        model_dir=lambda w: model_dir(fitted("hgsoc", w.kind)),
        technical=lambda w: picks("hgsoc", "batch").get("technical", []) if w.kind == "batch" else [],
        null=True,
    wildcard_constraints:
        kind="batch|decomposed",
    resources:
        mem_mb=16000,
    log:
        f"{LOGA}/hgsoc_treatment_{{kind}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/hgsoc_treatment.py"


rule analysis_hgsoc_seed_fit:
    """The HGSOC fit of one seed, kept (the best-of-seeds rule keeps only the lowest loss)."""
    input:
        data=prepared("hgsoc"),
    output:
        model=directory(f"{AN}/hgsoc/seeds/seed{{seed}}/model"),
        record=f"{AN}/hgsoc/seeds/seed{{seed}}/fit.json",
    params:
        batch_key=config["datasets"]["hgsoc"]["batch"],
        label=config["datasets"]["hgsoc"]["label"],
    wildcard_constraints:
        seed=r"\d+",
    resources:
        gpu=1,
        mem_mb=48000,
    threads: 4
    log:
        f"{LOGA}/hgsoc_seed_fit_{{seed}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/hgsoc_seed_fit.py"


rule analysis_hgsoc_seed_treatment:
    """The treatment analysis on one seed's fit: no shuffled-label null, no technical factors left out."""
    input:
        data=prepared("hgsoc"),
        model=lambda w: hgsoc_seed_model(w.seed),
    output:
        f"{AN}/hgsoc/seeds/treatment_seed{{seed}}.json",
    params:
        cfg=HGT,
        hgsoc=HG,
        kind="batch",
        model_dir=lambda w: hgsoc_seed_model_dir(w.seed),
        technical=[],
        null=False,
    wildcard_constraints:
        seed=r"\d+",
    resources:
        mem_mb=16000,
    log:
        f"{LOGA}/hgsoc_seed_treatment_{{seed}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/hgsoc_treatment.py"


rule analysis_hgsoc_seeds_check:
    input:
        fitted=fitted("hgsoc", "batch"),
        kept=f"{AN}/hgsoc/treatment_batch.json",
        seeds=[f"{AN}/hgsoc/seeds/treatment_seed{s}.json" for s in HGS["seeds"]],
    output:
        f"{AN}/hgsoc/seeds_check.json",
    params:
        cfg=HGS,
        seeds=list(HGS["seeds"]),
    log:
        f"{LOGA}/hgsoc_seeds_check.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/hgsoc_seeds_check.py"


# ----------------------------------------------------------------------------- transition paths

TCASES = PICKS["transitions"]
T_MODELS = sorted({f"{c['dataset']}/{c['kind']}" for c in TCASES.values()})
T_DATA = sorted({c["dataset"] for c in TCASES.values()})


rule analysis_transitions:
    input:
        models=[fitted(*k.split("/")) for k in T_MODELS],
        data=[prepared(d) for d in T_DATA],
    output:
        f"{AN}/transitions/transition_showcase.json",
    params:
        cases=TCASES,
        model_keys=T_MODELS,
        data_keys=T_DATA,
        cfg=FIGCFG["transitions"],
        types=FIGCFG["pbmcs3k"]["types"],
    resources:
        mem_mb=32000,
    log:
        f"{LOGA}/transitions.log",
    conda:
        env("scdef")
    script:
        "../scripts/analyses/transitions.py"


rule analyses_real:
    input:
        expand(f"{AN}/factor_evals/{{what}}_{{readout}}.csv", what=["perturb_components", "perturb_summary"],
               readout=FE["readouts"]),
        expand(f"{AN}/factor_evals/{{what}}_{{readout}}.csv",
               what=["replicate_components", "replicate_tree", "replicate_summary"], readout=FE["readouts"]),
        rules.analysis_healthy_tumour.output,
        rules.analysis_healthy_tumour_pair.output,
        rules.analysis_crc_patients.output,
        expand(f"{AN}/hgsoc/treatment_{{kind}}.json", kind=HGT["kinds"]),
        rules.analysis_hgsoc_seeds_check.output,
        rules.analysis_transitions.output,
        # the enrichment only when the paper's cache is not used (it needs the network)
        [] if external("hgsoc_enrichment") else rules.analysis_hgsoc_enrichment.output,
