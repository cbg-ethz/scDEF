"""Link a model of the paper into the results (rule reuse_model)."""
import json
import os
import sys

sys.path.insert(0, snakemake.scriptdir)  # noqa: F821
from _benchmark import fitting  # noqa: E402

sm = snakemake  # noqa: F821
link = sm.params.link
os.makedirs(os.path.dirname(link), exist_ok=True)
if os.path.lexists(link):
    assert os.path.islink(link), f"{link} exists and is not a link"
    os.remove(link)
os.symlink(os.path.abspath(sm.input.model), link)
rec = fitting.records_from_log(json.load(open(sm.input.log)), sm.params.log_kind)
rec.update(rule="lowest final loss", source=f"reused: {os.path.abspath(sm.input.model)}")
fitting.write_json(rec, sm.output.log)
