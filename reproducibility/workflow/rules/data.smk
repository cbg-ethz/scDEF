"""Raw data and the prepared data sets."""


rule data:
    input:
        [prepared(d) for d in config["datasets"]],


rule prepare_data:
    """One data set from its raw files to the AnnData every method reads (_benchmark/data.py)."""
    input:
        unpack(raw_inputs),
    output:
        h5ad=f"{R}/data/{{dataset}}/prepared.h5ad",
        info=f"{R}/data/{{dataset}}/prepare.json",
    params:
        spec=lambda w: config["datasets"][w.dataset],
        preparation=config["preparation"],
        visium_count_file=config["raw"]["visium"]["count_file"],
        markers=lambda w: MARKERS.get(config["datasets"][w.dataset].get("markers"), None),
    wildcard_constraints:
        dataset="|".join(config["datasets"]),
    resources:
        mem_mb=64000,
    threads: 8
    log:
        f"{R}/logs/prepare_data/{{dataset}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/prepare_data.py"


# Downloads, for the raw inputs that have a URL and no local path.
for _key, _e in config["raw"].items():
    if not _e.get("url") or _e.get("path"):
        continue
    _target = raw_path(_key)
    if _e["url"].endswith(".tar.gz") and not _target.endswith(".gz"):
        # an archive that unpacks into the directory read by the preparation (10x matrices)
        rule:
            name:
                f"download_{_key}"
            output:
                directory(_target),
            params:
                url=_e["url"],
                top=os.path.dirname(os.path.dirname(_target)),
            log:
                f"{R}/logs/download/{_key}.log",
            shell:
                "mkdir -p {params.top} && curl -fsSL {params.url} | tar -xz -C {params.top} > {log} 2>&1"

    else:

        rule:
            name:
                f"download_{_key}"
            output:
                _target,
            params:
                url=_e["url"],
                md5=_e.get("md5", ""),
            log:
                f"{R}/logs/download/{_key}.log",
            shell:
                "curl -fsSL -o {output} {params.url} > {log} 2>&1"
                " && if [ -n '{params.md5}' ]; then echo '{params.md5}  {output}' | md5sum -c - >> {log}; fi"
