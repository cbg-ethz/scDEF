# Reproducibility
This directory contains a Snakemake workflow to reproduce all the results and figures of the scDEF paper from the public raw data. The workflow uses the scDEF package, which its conda environment installs from this repository at version 0.9.0, together with the versions of the other packages that produced the results.

The workflow requires Snakemake 8 or newer. To run it on a Slurm system, install `snakemake-executor-plugin-slurm` first, and run
```snakemake --profile profile/slurm```

To run one part of the workflow, for example scDEF on the real data sets, on one machine with one GPU, run
```snakemake --profile profile/local fits```

The other parts are `data`, `benchmarks_sim`, `benchmarks_real`, `analyses_sim`, `analyses_real`, `figures_real` and `scaling`. The results will appear in `results/`, and the figures of the paper in `results/figures/`. The raw data that the workflow does not download are listed with their sources in `config/config.yaml`, and are read from `raw/`.

Note:
* The workflow relies on `conda` environments to track the package versions.
* The workflow is designed to be used within a high-performance computing cluster.
* We run scDEF, scVI and f-scLVM (MuVI) on GPU nodes.
