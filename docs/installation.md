# Installation

scDEF is available through [PyPI](https://pypi.org/project/scdef) and requires
Python 3.10 or 3.11. Create an environment with one of them and install scDEF
into it:

```bash
conda create -n scdef python=3.11
conda activate scdef
pip install "scdef>=0.9"
pip install scikit-misc
```

The second line is needed for the tutorials and the
[analysis workflow](workflow.md): they select highly variable genes with
`sc.pp.highly_variable_genes(..., flavor='seurat_v3')`, which needs
`scikit-misc`, and scDEF does not install it.

!!! warning "Python 3.12 and newer"
    On Python 3.12 or newer, `pip install scdef` does not fail: it silently
    installs scDEF 0.3.4, the newest release that does not declare an upper bound
    on Python. Check with `pip show scdef`, and use a Python 3.10 or 3.11
    environment as above.

## GPU support

scDEF runs on [JAX](https://jax.readthedocs.io/), and is much faster on a GPU
than on a CPU. Installing `scdef` pulls in a CPU build of JAX, which is enough to
get started but will be the bottleneck on anything beyond a small data set.

!!! note "Run times on a CPU"
    scDEF runs on a CPU, but much more slowly than on a GPU. On 8 CPU cores, one
    epoch on 2,600 cells and 2,000 genes takes about 13 seconds, and a
    [`learn()`](reference/scDEF.md) run with the default settings takes at least
    about 20 minutes per seed, and can take hours. The paper fits five seeds per
    data set and keeps the best (see [Basic usage](examples/basicusage.md)).

To use a GPU, install the JAX build matching your CUDA version *after* installing
scDEF, so it replaces the CPU build:

```bash
pip install "scdef>=0.9"
pip install "jax[cuda12]>=0.4.31,<0.7"
```

Check which backend you ended up with:

```python
import jax
jax.devices()      # [CudaDevice(id=0)] on GPU, [CpuDevice(id=0)] on CPU
```

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for other accelerators and CUDA versions. scDEF pins `jax>=0.4.31,<0.7`, so keep
the version range in the command: without it, pip installs the newest JAX, which
scDEF does not support.

## Graph rendering

Plotting the factor hierarchy with [`scdef.pl.make_graph`](reference/pl.make_graph.md)
needs the Graphviz system library, which is not a Python package and so is not
installed by pip:

```bash
conda install -c conda-forge graphviz   # or: brew install graphviz
```

Everything else in scDEF works without it.

## Tutorial data

The tutorial notebooks read their data from a folder `scdef_data/` next to the
folder that holds the notebooks (`../scdef_data/` from `docs/examples/`). Each
data set is public:

| Notebook | Files under `scdef_data/` | Source |
|---|---|---|
| [3k PBMCs](examples/scdef-pbmcs3k.ipynb) | `pbmcs_data/pbmcs3k/data/filtered_gene_bc_matrices/hg19/` | [10x Genomics, 3k PBMCs](https://cf.10xgenomics.com/samples/cell/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz) (unpack the archive) |
| | `pbmcs_data/pbmcs3k/annotations.csv` | the `meta.data` of the SeuratData object `pbmc3k.final`; a copy is in the repository at [`reproducibility/resources/pbmc3k_annotations.csv`](https://github.com/cbg-ethz/scDEF/blob/main/reproducibility/resources/pbmc3k_annotations.csv) |
| [Planaria](examples/scdef-planaria.ipynb) | `planaria/planaria_pp.h5ad` | Plass et al. 2018, preprocessed as in the [scanpy PAGA analysis of these data](https://github.com/theislab/paga) |
| [Two batches of PBMCs](examples/scdef-pbmcs-2batches.ipynb) | `pbmcs_data/pbmcsca.h5ad` | the SeuratData object `pbmcsca` (Ding et al. 2020), converted to h5ad |
| [Interferon response](examples/scdef-ifn.ipynb) | `pbmcs_data/ifnb/ifnb.h5ad`, `pbmcs_data/ifnb/ifnb_metadata.csv` | the SeuratData object `ifnb` (Kang et al. 2018), converted to h5ad, with its `meta.data` as CSV |
| [Ovarian cancer](examples/scdef-hgsoc.ipynb) | `data/hgsoc_cancer_preprocessed.h5ad` | GEO GSE165897 (Zhang et al. 2022): the 8,806 cells that the authors annotated as cancer cells and the 4,000 genes most variable across patients, with the raw counts in the `counts` layer |

The workflow that reproduces the paper (`reproducibility/` in the
repository) downloads or documents the same files.

## Development install

To work on scDEF itself, clone the repository and install with
[Poetry](https://python-poetry.org/), including the development dependency
group:

```bash
git clone https://github.com/cbg-ethz/scDEF.git
cd scDEF
poetry install --with dev
poetry run pytest tests/test_integration.py
```
