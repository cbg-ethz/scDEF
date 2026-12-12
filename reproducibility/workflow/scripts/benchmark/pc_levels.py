"""Principal components and the levels of the simulated hierarchy (rule bench_sim_pc_levels): for each PC of
the PCA embedding the benchmark scored, eta squared of the 2-group labels, the further fraction of the 4-group and
8-group labels and, with four batches, of the batch."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.abspath(os.path.join(sm.scriptdir, "..")))
from _benchmark import benchmark_io as io  # noqa: E402

io.to_log(sm)
import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def eta2(x, labels):
    """Between-group sum of squares over the total, for every column of x."""
    x = x - x.mean(0)
    tot = (x ** 2).sum(0)
    between = np.zeros(x.shape[1])
    for g in np.unique(labels):
        sel = labels == g
        between += sel.sum() * x[sel].mean(0) ** 2
    return between / tot


rows = []
for base, multi, h5ad, latent in zip(sm.params.bases, sm.params.multi, sm.input.h5ad, sm.input.latent):
    obs = ad.read_h5ad(h5ad, backed="r").obs
    z = np.load(latent)
    assert z.shape[0] == len(obs), (base["id"], z.shape, len(obs))
    e = {tl: eta2(z, obs[tl].astype(str).to_numpy()) for tl in ("GroupA", "GroupB", "GroupC")}
    shares = {"2 groups": e["GroupA"], "4 groups": e["GroupB"] - e["GroupA"], "8 groups": e["GroupC"] - e["GroupB"]}
    if multi:
        shares["batch"] = eta2(z, obs["Batch"].astype(str).to_numpy())
    for name, v in shares.items():
        for k in range(z.shape[1]):
            rows.append(dict(id=base["id"], scenario=base["scenario"], similarity=base["similarity"], rep=base["rep"],
                             pc=k + 1, labels=name, share=float(v[k])))
pd.DataFrame(rows).to_csv(sm.output.csv, index=False)
