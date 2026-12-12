"""Import the result of an earlier run in place of computing it (rules bench_*_import_*; config benchmarks.reuse).

Files are copied from the source (which is only read). A model directory, too large to copy, is linked: a relative
symbolic link next to the declared token, which Snakemake does not know, such that nothing is written into the
source."""
import os
import shutil
import sys

sm = snakemake  # noqa: F821
src = sm.params.source
for key, path in sm.output.items():
    name = sm.params.names[key]
    s = os.path.join(src, name)
    if not os.path.exists(s):
        raise FileNotFoundError(s)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copyfile(s, path)
if sm.params.get("link_model"):
    target = os.path.join(src, "model")
    if not os.path.isdir(target):
        raise FileNotFoundError(target)
    link = os.path.join(os.path.dirname(list(sm.output)[0]), "model")
    if os.path.lexists(link):
        if not os.path.islink(link):
            raise RuntimeError(f"{link} exists and is not a link")
        os.remove(link)
    os.symlink(os.path.relpath(os.path.realpath(target), os.path.dirname(os.path.abspath(link))), link)
print("imported", src, file=sys.stderr)
