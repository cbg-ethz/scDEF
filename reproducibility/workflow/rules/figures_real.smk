"""Figures of the real-data models (Figures 3-8 and their supplementary figures, Table S1), under the file names the
manuscript includes (results/figures/<name>.pdf, with a PNG of each figure drawn by matplotlib), and the numbers
behind each figure (results/numbers/<name>.json).

Every figure is drawn from the kept models (results/fits/<data>/<kind>/best), the prepared data and the analyses
(rules/analyses_real.smk). Helpers (FIG, NUM, picks, external, ...) are defined in rules/analyses_real.smk.
"""

FIGURES_REAL = {
    # name: whether a PNG is written next to the PDF (the full trees are PDF only, as in the paper)
    "fig3_pbmcs3k": True, "fig3_planaria": True, "fig4_batch_integration": True, "fig5_hgsoc": True,
    "fig6_hgsoc": True, "fig7_visium": True,
    "supp_planaria_tree": False, "supp_pbmcs2b": True, "supp_pbmcs2b_tree": False, "supp_ifn": True,
    "supp_ifn_tree": False, "supp_hgsoc_tree": False,
    "supp_hgsoc_programmes": True,
    "supp_pbmcs3k": True, "supp_pbmcs3k_scores": True, "supp_pbmcs3k_tree": False, "supp_pbmcs3k_iscdef": True,
    "supp_healthy_tumour": True, "supp_seeds": True,
    "supp_shared_specific": True, "supp_crc_programmes": True, "supp_crc_nontumour": True,
}
REPLICATION = FIGCFG["pbmcs3k"]["main"]["replication_readout"]
BATCH_SUPP = FIGCFG["batch"]["supp"]


def figure_targets():
    out = [f"{FIG}/supp_hgsoc_names_table.tex"]
    for name, png in FIGURES_REAL.items():
        out += [f"{FIG}/{name}.pdf", f"{NUM}/{name}.json"] + ([f"{FIG}/{name}.png"] if png else [])
    return out


rule figures_real:
    input:
        figure_targets(),


rule figure_fig3_pbmcs3k:
    """Figure 3: the 3k PBMC hierarchy, a path through a shared ancestor, replication of programmes."""
    input:
        fitted=fitted("pbmcs3k", "checked"),
        data=prepared("pbmcs3k"),
        components=f"{AN}/factor_evals/replicate_components_{REPLICATION}.csv",
        tree=f"{AN}/factor_evals/replicate_tree_{REPLICATION}.csv",
    output:
        pdf=f"{FIG}/fig3_pbmcs3k.pdf",
        png=f"{FIG}/fig3_pbmcs3k.png",
        numbers=f"{NUM}/fig3_pbmcs3k.json",
    params:
        cfg=FIGCFG["pbmcs3k"],
        picks=picks("pbmcs3k", "checked"),
    resources:
        mem_mb=16000,
    log:
        f"{LOGF}/fig3_pbmcs3k.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/fig3_pbmcs3k.py"


rule figure_planaria:
    """Figure 4 and the planaria tree."""
    input:
        fitted=fitted("planaria", "nobatch"),
        data=prepared("planaria"),
    output:
        pdf=f"{FIG}/fig3_planaria.pdf",
        png=f"{FIG}/fig3_planaria.png",
        numbers=f"{NUM}/fig3_planaria.json",
        tree=f"{FIG}/supp_planaria_tree.pdf",
        tree_numbers=f"{NUM}/supp_planaria_tree.json",
    params:
        cfg=FIGCFG["planaria"],
    resources:
        mem_mb=48000,
    log:
        f"{LOGF}/planaria.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/planaria.py"


rule figure_batch_integration:
    """Figure 5: batch integration on two donors and on control against IFN-beta."""
    input:
        data_2b=prepared("pbmcs2b"),
        data_ifn=prepared("pbmcsifn"),
        batch_2b=fitted("pbmcs2b", "batch"),
        dec_2b=fitted("pbmcs2b", "decomposed"),
        batch_ifn=fitted("pbmcsifn", "batch"),
        dec_ifn=fitted("pbmcsifn", "decomposed"),
    output:
        pdf=f"{FIG}/fig4_batch_integration.pdf",
        png=f"{FIG}/fig4_batch_integration.png",
        numbers=f"{NUM}/fig4_batch_integration.json",
    params:
        cfg=FIGCFG["batch"],
    resources:
        mem_mb=32000,
    log:
        f"{LOGF}/fig4_batch_integration.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/batch_integration.py"


rule figure_hgsoc:
    """Figures 6 and 7, the HGSOC tree, the program plot of the decomposition and Table S1."""
    input:
        data=prepared("hgsoc"),
        batch=fitted("hgsoc", "batch"),
        decomposed=fitted("hgsoc", "decomposed"),
        progeny=expand_path(FIGCFG["resources"]["progeny"]),
        enrichment=hgsoc_enrichment(),
    output:
        fig5_pdf=f"{FIG}/fig5_hgsoc.pdf",
        fig5_png=f"{FIG}/fig5_hgsoc.png",
        fig5_numbers=f"{NUM}/fig5_hgsoc.json",
        fig6_pdf=f"{FIG}/fig6_hgsoc.pdf",
        fig6_png=f"{FIG}/fig6_hgsoc.png",
        fig6_numbers=f"{NUM}/fig6_hgsoc.json",
        tree=f"{FIG}/supp_hgsoc_tree.pdf",
        tree_numbers=f"{NUM}/supp_hgsoc_tree.json",
        table=f"{FIG}/supp_hgsoc_names_table.tex",
        programmes_pdf=f"{FIG}/supp_hgsoc_programmes.pdf",
        programmes_png=f"{FIG}/supp_hgsoc_programmes.png",
        programmes_numbers=f"{NUM}/supp_hgsoc_programmes.json",
    params:
        cfg=HG,
        picks=picks("hgsoc", "batch"),
        treatment=HGT,   # the thresholds of the treatment enrichment, for the labels of the programmes plot
    resources:
        mem_mb=32000,
    log:
        f"{LOGF}/hgsoc.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/hgsoc.py"


rule figure_visium:
    """Figure 8: the Visium hierarchy as a network, with Moran's I and neighbourhood enrichment."""
    input:
        fitted=fitted("visium", "nobatch"),
        data=prepared("visium"),
        raw=raw_path("visium"),
    output:
        pdf=f"{FIG}/fig7_visium.pdf",
        png=f"{FIG}/fig7_visium.png",
        numbers=f"{NUM}/fig7_visium.json",
        network_pdf=f"{FIG}/visium/visium_network.pdf",
        network_png=f"{FIG}/visium/visium_network.png",
        layer_maps=[f"{FIG}/visium/visium_layer{k}_maps.png" for k in FIGCFG["visium"]["layer_maps"]],
    params:
        cfg=FIGCFG["visium"],
        picks=picks("visium", "nobatch"),
        count_file=config["raw"]["visium"]["count_file"],
    resources:
        mem_mb=16000,
    log:
        f"{LOGF}/fig7_visium.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/visium.py"


rule figure_supp_pbmc_batch:
    """Supplementary figures of the two-donor (supp_pbmcs2b) and interferon (supp_ifn) PBMCs, and their trees."""
    input:
        data=lambda w: prepared(BATCH_SUPP[w.which]["dataset"]),
        nobatch=lambda w: fitted(BATCH_SUPP[w.which]["dataset"], "nobatch"),
        batch=lambda w: fitted(BATCH_SUPP[w.which]["dataset"], "batch"),
        decomposed=lambda w: fitted(BATCH_SUPP[w.which]["dataset"], "decomposed"),
    output:
        pdf=f"{FIG}/supp_{{which}}.pdf",
        png=f"{FIG}/supp_{{which}}.png",
        numbers=f"{NUM}/supp_{{which}}.json",
        tree=f"{FIG}/supp_{{which}}_tree.pdf",
        tree_numbers=f"{NUM}/supp_{{which}}_tree.json",
    params:
        cfg=FIGCFG["batch"],
    wildcard_constraints:
        which="|".join(BATCH_SUPP),
    resources:
        mem_mb=32000,
    log:
        f"{LOGF}/supp_{{which}}.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/pbmc_batch_supp.py"


rule figure_supp_pbmcs3k:
    """The 3k PBMC hierarchy, its correspondence with the annotated types, the learned scales
    and the tree with signatures."""
    input:
        fitted=fitted("pbmcs3k", "checked"),
        data=prepared("pbmcs3k"),
        check=f"{R}/fits/pbmcs3k/checked/best/predictive_check.csv",
        learned=fitted("pbmcs3k", "nobatch"),  # the factors the check assessed, so that C and D tell the two removals apart
    output:
        pdf=f"{FIG}/supp_pbmcs3k.pdf",
        png=f"{FIG}/supp_pbmcs3k.png",
        numbers=f"{NUM}/supp_pbmcs3k.json",
        scores_pdf=f"{FIG}/supp_pbmcs3k_scores.pdf",
        scores_png=f"{FIG}/supp_pbmcs3k_scores.png",
        scores_numbers=f"{NUM}/supp_pbmcs3k_scores.json",
        tree=f"{FIG}/supp_pbmcs3k_tree.pdf",
        tree_numbers=f"{NUM}/supp_pbmcs3k_tree.json",
    params:
        cfg=FIGCFG["pbmcs3k"],
        markers=MARKERS[FIGCFG["pbmcs3k"]["markers"]],
    resources:
        mem_mb=16000,
    log:
        f"{LOGF}/supp_pbmcs3k.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/pbmcs3k_supp.py"


rule figure_supp_pbmcs3k_iscdef:
    input:
        resolved=fitted("pbmcs3k_iscdef", "iscdef_resolved"),
        coarse=fitted("pbmcs3k_iscdef", "iscdef_coarse"),
        data=prepared("pbmcs3k_iscdef"),
    output:
        pdf=f"{FIG}/supp_pbmcs3k_iscdef.pdf",
        png=f"{FIG}/supp_pbmcs3k_iscdef.png",
        numbers=f"{NUM}/supp_pbmcs3k_iscdef.json",
    params:
        cfg=FIGCFG["pbmcs3k"],
    resources:
        mem_mb=16000,
    log:
        f"{LOGF}/supp_pbmcs3k_iscdef.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/pbmcs3k_iscdef.py"


def seed_assignments(key):
    """Every seed's per-cell assignments of a fit: the workflow's (rule select_seed), or, for a reused fit, the paper's
    log (`figures.external.seed_assignments`)."""
    d, kind = key.split("/")
    ext = FIGCFG.get("external", {}).get("seed_assignments", {}) or {}
    if key in reuse_keys() and ext.get(key):
        return expand_path(ext[key])
    return f"{R}/fits/{d}/{kind}/best/assignments.csv"


rule figure_supp_seeds:
    input:
        logs=[fitted(d, k) for d, k, _ in FIGCFG["seeds"]["fits"]],
        assignments=seed_assignments(FIGCFG["seeds"]["between_seeds"]),
        annotations=raw_path("pbmcs3k_annotations"),
        # panel D: the other methods of the benchmark with the same seeds (rule seed_robustness_score)
        robustness=f"{AN}/seed_robustness/{SR['dataset']}.json",
    output:
        pdf=f"{FIG}/supp_seeds.pdf",
        png=f"{FIG}/supp_seeds.png",
        numbers=f"{NUM}/supp_seeds.json",
    params:
        cfg=FIGCFG["seeds"],
        robustness_fit=f"{SR['dataset']}/{SR['scdef_fit']}",
        robustness_layer=SR["figure_layer"],
    log:
        f"{LOGF}/supp_seeds.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/seeds.py"


rule figure_supp_healthy_tumour:
    input:
        measures=rules.analysis_healthy_tumour.output.measures,
        pair=rules.analysis_healthy_tumour_pair.output.measures,
    output:
        pdf=f"{FIG}/supp_healthy_tumour.pdf",
        png=f"{FIG}/supp_healthy_tumour.png",
        numbers=f"{NUM}/supp_healthy_tumour.json",
    log:
        f"{LOGF}/supp_healthy_tumour.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/healthy_tumour.py"


rule figure_supp_shared_specific:
    """The mixing of the patients in the colorectal data, by method."""
    input:
        measures=rules.analysis_crc_patients.output.measures,
    output:
        pdf=f"{FIG}/supp_shared_specific.pdf",
        png=f"{FIG}/supp_shared_specific.png",
        numbers=f"{NUM}/supp_shared_specific.json",
    params:
        purity_methods=CRC["purity_methods"],
    log:
        f"{LOGF}/supp_shared_specific.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/shared_specific.py"


rule figure_supp_crc:
    """The colorectal decomposition: the tumour cells by patient, and the T, B, myeloid and stromal cells by cell type."""
    input:
        benchmark_input=f"{BR}/crc/input.h5ad",
        data=prepared("crc"),
        decomposed=fitted("crc", "decomposed"),
    output:
        programmes_pdf=f"{FIG}/supp_crc_programmes.pdf",
        programmes_png=f"{FIG}/supp_crc_programmes.png",
        programmes_numbers=f"{NUM}/supp_crc_programmes.json",
        nontumour_pdf=f"{FIG}/supp_crc_nontumour.pdf",
        nontumour_png=f"{FIG}/supp_crc_nontumour.png",
        nontumour_numbers=f"{NUM}/supp_crc_nontumour.json",
    params:
        cfg=CRC,
        # patient-specific factors by the rule of the HGSOC data
        patient_rule=dict(use_share=HGT["use_share"], min_ratio=HG["patient_factor_min_ratio"],
                          min_patient_cells=HG["patient_factor_min_patient_cells"],
                          min_cells=HG["patient_factor_min_cells"]),
    resources:
        mem_mb=32000,
    log:
        f"{LOGF}/supp_crc.log",
    conda:
        env("scdef")
    script:
        "../scripts/figures/crc_supp.py"
