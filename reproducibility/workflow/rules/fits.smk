"""scDEF fits of the real data: every seed, the kept seed, the decomposition, or the paper's models (reuse)."""

FIT_KINDS = "nobatch|batch|iscdef_resolved|iscdef_coarse"


rule fits:
    input:
        fit_targets(),


def fit_params(w):
    spec = config["datasets"][w.dataset]
    p = dict(kind=w.kind, seed=int(w.seed), label=spec.get("label"))
    if w.kind == "batch":
        p["batch_key"] = spec["batch"]
    if w.kind.startswith("iscdef"):
        iscdef = config["iscdef"][w.kind]
        p["iscdef"] = iscdef
        p["markers"] = MARKERS[iscdef["markers"]]
    return p


rule fit_seed:
    """One seed: scDEF.learn() (or the informed model), its record and its per-cell assignments. Only the kept
    seed's model is kept (temp)."""
    input:
        data=lambda w: prepared(w.dataset),
    output:
        model=temp(directory(f"{R}/fits/{{dataset}}/{{kind}}/seed{{seed}}/model")),
        record=f"{R}/fits/{{dataset}}/{{kind}}/seed{{seed}}/fit.json",
        assignments=f"{R}/fits/{{dataset}}/{{kind}}/seed{{seed}}/assignments.csv",
    params:
        fit=fit_params,
    wildcard_constraints:
        kind=FIT_KINDS,
        seed=r"\d+",
    resources:
        gpu=1,
        mem_mb=48000,
    threads: 4
    log:
        f"{R}/logs/fit_seed/{{dataset}}_{{kind}}_{{seed}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/fit_seed.py"


rule select_seed:
    """Keep the seed with the lowest final loss."""
    input:
        models=expand(f"{R}/fits/{{{{dataset}}}}/{{{{kind}}}}/seed{{seed}}/model", seed=SEEDS),
        records=expand(f"{R}/fits/{{{{dataset}}}}/{{{{kind}}}}/seed{{seed}}/fit.json", seed=SEEDS),
        assignments=expand(f"{R}/fits/{{{{dataset}}}}/{{{{kind}}}}/seed{{seed}}/assignments.csv", seed=SEEDS),
    output:
        model=directory(f"{R}/fits/{{dataset}}/{{kind}}/best/model"),
        log=f"{R}/fits/{{dataset}}/{{kind}}/best/fits.json",
        assignments=f"{R}/fits/{{dataset}}/{{kind}}/best/assignments.csv",
    params:
        seeds=SEEDS,
    wildcard_constraints:
        kind=FIT_KINDS,
    conda:
        env("scdef")
    script:
        "../scripts/select_seed.py"


rule decompose:
    """Decompose the kept batch-annotated model at the anchor layer and filter it (Methods, "Batch effect
    decomposition")."""
    input:
        fitted=lambda w: fitted(w.dataset, "batch"),
        data=lambda w: prepared(w.dataset),
    output:
        model=directory(f"{R}/fits/{{dataset}}/decomposed/best/model"),
        log=f"{R}/fits/{{dataset}}/decomposed/best/fits.json",
    params:
        decomposition=config["decomposition"],
        batch_key=lambda w: config["datasets"][w.dataset]["batch"],
    resources:
        gpu=1,
        mem_mb=48000,
    log:
        f"{R}/logs/decompose/{{dataset}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/decompose.py"



rule predictive_check:
    """The posterior predictive check of each layer-0 factor of a kept model, and the model without the factors that
    fail it (Methods, "Posterior predictive check of each factor"). CPU, minutes."""
    input:
        fitted=lambda w: fitted(w.dataset, config["predictive_check"][w.dataset]["kind"]),
        data=lambda w: prepared(w.dataset),
    output:
        model=directory(f"{R}/fits/{{dataset}}/checked/best/model"),
        log=f"{R}/fits/{{dataset}}/checked/best/fits.json",
        table=f"{R}/fits/{{dataset}}/checked/best/predictive_check.csv",
    params:
        check=lambda w: config["predictive_check"][w.dataset],
    wildcard_constraints:
        dataset="|".join(config.get("predictive_check", {})) or "^$",
    resources:
        mem_mb=16000,
    log:
        f"{R}/logs/predictive_check/{{dataset}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/predictive_check.py"

if reuse_keys():

    rule reuse_model:
        """Link a model of the paper in place of fitting it, with its fit log in this workflow's schema.
        Downstream rules depend on best/fits.json and read the model from best/model."""
        input:
            model=lambda w: expand_path(config["reuse"]["models"][w.key]["model"]),
            log=lambda w: expand_path(config["reuse"]["models"][w.key]["log"]),
        output:
            # only the log is declared: best/model is a symbolic link to the saved model, made by the script and not
            # known to Snakemake, which would otherwise touch (and write a timestamp file into) the saved model
            log=f"{R}/fits/{{key}}/best/fits.json",
        params:
            log_kind=lambda w: config["reuse"]["models"][w.key]["log_kind"],
            link=lambda w: f"{R}/fits/{w.key}/best/model",
        wildcard_constraints:
            key="|".join(re.escape(k) for k in reuse_keys()),   # exactly the pairs listed under reuse.models
        conda:
            env("scdef")
        script:
            "../scripts/reuse_model.py"

    ruleorder: reuse_model > select_seed
    ruleorder: reuse_model > decompose
