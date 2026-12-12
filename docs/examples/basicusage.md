# Basic usage

scDEF learns a multi-layer matrix factorization of single-cell counts, where each
layer describes the same cells at a coarser resolution: gene programs at layer 0 (L0),
progressively broader ones above. From one model you get a hierarchy of cell states,
a gene signature for each factor, and a low-dimensional representation per layer.

The input is an [AnnData](https://anndata.readthedocs.io/en/latest/) object with
**raw UMI counts** — not normalized or log-transformed — and, ideally, filtered to
highly variable genes. With scDEF [installed](../installation.md):

```python
import scanpy as sc
import scdef as scd

adata = sc.read_h5ad("my_data.h5ad")      # raw counts in adata.X
adata.layers["counts"] = adata.X.copy()    # scDEF fits these
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=4000)  # needs scikit-misc
adata = adata[:, adata.var.highly_variable].copy()

# A PCA of the normalized data enables the hierarchical initialization, which
# usually converges better. scDEF still fits the raw counts.
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.pca(adata)

model = scd.scDEF(adata, counts_layer="counts")
model.learn()
```

[`learn()`](../reference/scDEF.md) runs the steps the scDEF paper uses for every
data set: fit, filter the factors, fit again from the kept factors, and filter
again. The number of factors is chosen automatically: layer 0 starts from
`n_factors=100`, and the filters remove the factors that the Biological
Relevance Determination (BRD) prior marks as not sparse enough to be a
plausible gene program (BRD below 1), the L0 factors with no clear place
in the hierarchy (more than 1.5 effective parents in the second filter, unless
their BRD is at least 4), and the upper-layer factors that no cell is assigned
to or that are the parent of no kept factor below them. The Automatic
Relevance Determination (ARD) prior is part of the model, but `learn()` does
not filter on it (`ard_min=0`). Without `adata.obsm["X_pca"]`, `learn()`
starts from the default initialization and logs that it did.

The paper trains five models from different seeds (42, 1, 2, 3 and 4) and
keeps the one with the lowest final loss:

```python
models = [scd.scDEF(adata, counts_layer="counts", seed=s).learn() for s in [42, 1, 2, 3, 4]]
model = min(models, key=lambda m: m.final_loss())
```

scDEF runs on a CPU, but much more slowly than on a GPU: one epoch on 2,600
cells and 2,000 genes takes about 13 seconds on 8 CPU cores, and one `learn()`
run with the default settings takes at least about 20 minutes per seed on a
CPU, and can take hours. Five seeds take five times as long. See
[Installation](../installation.md#gpu-support) to use a GPU.

When `learn()` returns, the results are written onto `model.adata` — the model
copies the AnnData you pass it, so your own object is left untouched. See the
[Analysis workflow](../workflow.md) for the full list of keys.

From there, the common things to do are:

```python
scd.pl.qc(model)                                 # check that training converged
scd.pl.make_graph(model, show_signatures=True)   # the hierarchy, with its genes
scd.tl.assign_confident(model)                   # assign cells at the resolution they support
scd.tl.umap(model)                               # embed each layer
scd.pl.umap(model)
```

To run the steps one at a time instead, call `model.fit()` and
[`scd.tl.filter`](../reference/tl.filter.md) yourself, as the
[3k PBMCs tutorial](scdef-pbmcs3k.ipynb) does. The filter arguments of each step
of `learn()` are in `scd.scDEF.LEARN_FIRST_FILTER` and
`scd.scDEF.LEARN_SECOND_FILTER`.

scDEF also handles several things that usually need separate tools: flagging
technical factors, integrating batches while keeping batch-specific biology,
trajectories across the hierarchy, and guiding the factorization with known
marker genes.

## Where to go next

The [Analysis workflow](../workflow.md) is the full reference: input requirements,
training parameters, how to check a model, what each step needs, and the complete
end-to-end skeleton. Start there when applying scDEF to your own data.

The example notebooks work it through on real data:
[Getting started with 3k PBMCs](scdef-pbmcs3k.ipynb) for hierarchical signatures
and clustering in a single batch,
[Cell type hierarchies in a whole adult animal](scdef-planaria.ipynb) for a deep
hierarchy, [Integrating two batches of PBMCs](scdef-pbmcs-2batches.ipynb) where
the batch difference is mostly technical,
[Identifying interferon-response between two batches of PBMCs](scdef-ifn.ipynb)
where it is mostly biological, and
[Shared and patient-specific programs in ovarian cancer](scdef-hgsoc.ipynb)
where the batches are patients and each tumor has programs of its own. [Tutorial data](../installation.md#tutorial-data)
says where to get the data of each notebook.
