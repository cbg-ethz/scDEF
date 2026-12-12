<div align="left">
  <img src="https://github.com/cbg-ethz/scDEF/raw/main/docs/assets/images/scdef.png", width="300px">
</div>
<p></p>

[![pypi](https://img.shields.io/pypi/v/scdef.svg?style=flat)](https://pypi.python.org/pypi/scdef)
[![CI](https://github.com/cbg-ethz/scDEF/actions/workflows/ci.yml/badge.svg)](https://github.com/cbg-ethz/scDEF/actions/workflows/ci.yml)
[![docs](https://github.com/cbg-ethz/scDEF/actions/workflows/docs.yml/badge.svg)](https://cbg-ethz.github.io/scDEF/)

Deep exponential families for single-cell data. scDEF learns hierarchies of cell states and their gene signatures from scRNA-seq data. The method enables model-based exploration of biological and technical effects in the data and can be used for dimensionality reduction, visualization, gene signature identification, clustering at multiple levels of resolution, and batch integration. The informed version (iscDEF) can additionally take known gene lists to jointly assign cells to types and find clusters within each type.

To install scDEF and get started, [read the documentation](https://cbg-ethz.github.io/scDEF). The [reproducibility](reproducibility) directory contains the Snakemake workflow that reproduces the results of the scDEF paper with the scDEF package.
