"""The paired tests of the ablation that the text cites (rule analysis_ablation_tests): Wilcoxon signed-rank on the programme gene precision of each reduced model against
the full model's (simulations), Mann-Whitney U on the coherence of the layer-0 programmes (PBMCs)."""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import json  # noqa: E402

import pandas as pd  # noqa: E402

from _benchmark import sim_analyses as SA  # noqa: E402

res = SA.ablation_tests(pd.read_csv(sm.input.sim_programmes), pd.read_csv(sm.input.real_coherence),
                        sm.params.tests, int(sm.params.n_programmes))
with open(sm.output[0], "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
