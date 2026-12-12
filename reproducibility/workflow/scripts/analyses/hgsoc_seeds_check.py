"""Do the HGSOC treatment results hold in the fits that the best of the seeds did not keep?

Reads the treatment analysis of the kept fit and of every other seed's fit. Factor numbers differ between fits, so a
program is matched by its marker genes: a factor matches it when at least ``min_marker_hits`` of the markers are in
its top 10 genes (layer 0 for the programs, layer 2 for the states).
"""
import os
import sys

sm = snakemake  # noqa: F821
sys.path.insert(0, os.path.dirname(sm.scriptdir))
from _benchmark import figures_common as fc  # noqa: E402

fc.log_to(sm.log[0])

import json  # noqa: E402

cfg = sm.params.cfg
PROGRAMMES, STATES = dict(cfg["programmes"]), dict(cfg["states"])
HITS = int(cfg["min_marker_hits"])


def states(r):
    """Each layer-2 state: the layer-2 factors that match it, with the patients in which its weight is higher / lower after NACT."""
    sh = r.get("L2_shift", {})
    out = {}
    for name, markers in STATES.items():
        out[name] = [dict(factor=f, up=int(sh["higher_after"][f]), down=int(sh["lower_after"][f]))
                     for f, genes in r["top_genes"].items()
                     if f.startswith("L2_") and len(set(genes) & set(markers)) >= HITS
                     and f in sh.get("higher_after", {})]
    return out


def programmes(r):
    out = {}
    for name, markers in PROGRAMMES.items():
        hits = []
        for f, genes in r["top_genes"].items():
            if f.startswith("L0_") and len(set(genes) & set(markers)) >= HITS:
                s = r["L0"]["summary"][f]
                call = "post" if f in r["L0"]["post"] else "naive" if f in r["L0"]["naive"] else "-"
                hits.append(dict(factor=f, call=call, up=int(s["up"]), down=int(s["down"]), tested=int(s["tested"])))
        out[name] = hits
    return out


kept = json.load(open(sm.input.fitted))["chosen_seed"]
files = {f"seed {kept} (kept)": sm.input.kept}
for seed, p in sorted(zip(sm.params.seeds, sm.input.seeds), key=lambda x: f"seed{x[0]}.json"):
    if int(seed) != int(kept):                 # the kept seed is the kept model itself
        files[f"seed {seed}"] = p
summary = {}
for label, p in files.items():
    r = json.load(open(p))
    rec = [t for t in r["transitions"] if t["patients_tested"] >= 4
           and t["patients_post_further"] == t["patients_tested"]]
    clu = {h["factor"] for h in programmes(r)[cfg["clu_programme"]]}
    to_clu = [(t["nodes"], t["patients_post_further"], t["patients_tested"]) for t in r["transitions"]
              if t["nodes"][-1] in clu]
    summary[label] = dict(programmes=programmes(r), states_L2=states(r),
                          n_post=len(r["L0"]["post"]), n_naive=len(r["L0"]["naive"]),
                          paths_all_patients_min4=[(t["nodes"], t["patients_tested"]) for t in rec],
                          paths_to_clu_factor=to_clu)
with open(sm.output[0], "w") as f:
    json.dump(summary, f, indent=1)
for label, s in summary.items():
    print(f"== {label}: {s['n_post']} post-enriched, {s['n_naive']} naive-enriched layer-0 factors")
