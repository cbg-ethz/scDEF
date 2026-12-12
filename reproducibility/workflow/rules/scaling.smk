"""The scaling run: every method of the benchmark on nested subsets of the full colorectal data, timed.

Snakemake's benchmark files record each
job's wall time and peak memory; run.json (other methods) and record.json (scDEF) record the method's own wall time.
CPU methods run one at a time (resource cpu_lane=1 on the command line); GPU methods one at a time (gpu=1).
"""

SCL = config["scaling"]
SC = f"{R}/analyses/scaling"
SCL_SIZES = [str(s) for s in SCL["sizes"]]
SCL_OTHER = list(BC["methods"]["multi_batch"])
SCL_METHODS = ["scDEF"] + SCL_OTHER
SCL_GPU = set(BC["methods"]["gpu"])


rule scaling:
    input:
        f"{R}/figures/supp_scaling.pdf",


rule scaling_full:
    """Every cell of the colorectal data with the benchmark's annotation columns."""
    input:
        crc_annotation=raw_path("crc_annotation"),
        crc_counts=raw_path("crc_counts"),
    output:
        h5ad=f"{SC}/crc_all.h5ad",
        info=f"{SC}/crc_all.json",
    resources:
        mem_mb=64000,
    log:
        f"{R}/logs/scaling/full.log",
    conda:
        env("scdef")
    script:
        "../scripts/scaling/full.py"


rule scaling_subset:
    """One nested subset, prepared as the colorectal benchmark input."""
    input:
        h5ad=f"{SC}/crc_all.h5ad",
    output:
        prepared=f"{SC}/n{{size}}/prepared.h5ad",
        h5ad=f"{SC}/n{{size}}/input.h5ad",
        info=f"{SC}/n{{size}}/info.json",
    params:
        order_seed=SCL["order_seed"],
        preparation=config["preparation"],
        spec=BREAL["datasets"]["crc"],
    wildcard_constraints:
        size="|".join(SCL_SIZES),
    threads: 8
    resources:
        mem_mb=64000,
    log:
        f"{R}/logs/scaling/subset_{{size}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/scaling/subset.py"


rule scaling_method:
    """One other method at its benchmark settings on one subset (scripts/benchmark/run_method.py, unchanged)."""
    input:
        h5ad=f"{SC}/n{{size}}/input.h5ad",
    output:
        outputs=f"{SC}/n{{size}}/methods/{{method}}/outputs.json",
        scores=f"{SC}/n{{size}}/methods/{{method}}/scores.npz",
        latent=f"{SC}/n{{size}}/methods/{{method}}/latent0.npy",
        run=f"{SC}/n{{size}}/methods/{{method}}/run.json",
    params:
        method=lambda w: w.method,
        seed=SCL["seed"],
        batch_key="Batch",
        cfg=dict(BC["methods"], budget_hours=SCL["budget_hours"]),
        fsclvm_input="scaled",
        threads=lambda w: 8 if w.method in SCL_GPU else SCL["threads"],
    wildcard_constraints:
        size="|".join(SCL_SIZES),
        method="|".join(SCL_OTHER),
    threads: lambda w: 8 if w.method in SCL_GPU else SCL["threads"]
    resources:
        gpu=lambda w: int(w.method in SCL_GPU),
        cpu_lane=lambda w: int(w.method not in SCL_GPU),
        mem_mb=96000,
    benchmark:
        f"{SC}/n{{size}}/benchmarks/{{method}}.tsv"
    log:
        f"{R}/logs/scaling/{{size}}_{{method}}.log",
    conda:
        env("bench")
    script:
        "../scripts/benchmark/run_method.py"


rule scaling_scdef:
    """One initialisation of scDEF.learn() with the patient as batch annotation (GPU)."""
    input:
        prepared=f"{SC}/n{{size}}/prepared.h5ad",
    output:
        json=f"{SC}/n{{size}}/scdef/record.json",
    params:
        seed=SCL["seed"],
        stopping=SCL.get("scdef_stopping", "consecutive"),
    wildcard_constraints:
        size="|".join(SCL_SIZES),
    threads: 8
    resources:
        gpu=1,
        mem_mb=96000,
    benchmark:
        f"{SC}/n{{size}}/benchmarks/scDEF.tsv"
    log:
        f"{R}/logs/scaling/{{size}}_scDEF.log",
    conda:
        env("scdef")
    script:
        "../scripts/scaling/scdef_one.py"


rule scaling_gather:
    input:
        infos=expand(f"{SC}/n{{size}}/info.json", size=SCL_SIZES),
        runs=expand(f"{SC}/n{{size}}/methods/{{method}}/run.json", size=SCL_SIZES, method=SCL_OTHER),
        scdef=expand(f"{SC}/n{{size}}/scdef/record.json", size=SCL_SIZES),
    output:
        csv=f"{SC}/scaling.csv",
    params:
        sizes=SCL_SIZES,
        methods=SCL_METHODS,
        root=SC,
        budget_hours=SCL["budget_hours"],
    conda:
        env("scdef")
    script:
        "../scripts/scaling/gather.py"


rule fig_supp_scaling:
    input:
        csv=f"{SC}/scaling.csv",
    output:
        pdf=f"{R}/figures/supp_scaling.pdf",
        png=f"{R}/figures/supp_scaling.png",
        numbers=f"{R}/numbers/supp_scaling.csv",
    params:
        methods=SCL_METHODS,
    conda:
        env("scdef")
    script:
        "../scripts/scaling/figure.py"
