"""The scIB results table of one data set drawn by scib-metrics' own plot_results_table, from the saved metrics
(rule fig_scib_table; env scib; Supplementary Figure S17). No metric is recomputed: a Benchmarker is created without
running it and returns the saved unscaled table."""
import os
import sys

sm = snakemake  # noqa: F821
if len(sm.log):
    sys.stdout = sys.stderr = open(sm.log[0], "w", buffering=1)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation  # noqa: E402

df = pd.read_csv(sm.input.csv, index_col=0)
bm = Benchmarker.__new__(Benchmarker)
bm._embedding_obsm_keys = [i for i in df.index if i != "Metric Type"]
bm._batch_correction_metrics = BatchCorrection()
bm._bio_conservation_metrics = BioConservation()
bm.get_results = lambda min_max_scale=False, clean_names=True: df
tab = bm.plot_results_table(min_max_scale=False, show=False, save_dir=None)
fig = tab.ax.figure
for path in (sm.output.pdf, sm.output.png, sm.output.svg):
    fig.savefig(path, facecolor=tab.ax.get_facecolor(), dpi=200, bbox_inches="tight")
df.to_csv(sm.output.numbers)
print("wrote", sm.output.pdf)
