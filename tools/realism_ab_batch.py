#!/usr/bin/env python
"""
Run tools/realism_health.py for each (engine, seed) pair, N at a time, each
in its own interpreter (a crash or a memory failure in one cannot take the
batch with it), and write one JSON per run plus a summary.

    python tools/realism_ab_batch.py --out=artifacts/realism_2026_10_16/ab
        [--engines=pre_realism_2026_10_16,current] [--seeds=7,1234,2024,42,99,5]
        [--seconds=620] [--parallel=4]
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


out = arg("out", os.path.join(ROOT, "artifacts", "realism_2026_10_16", "ab"))
engines = arg("engines", "pre_realism_2026_10_16,current").split(",")
seeds = [int(s) for s in arg("seeds", "7,1234,2024,42,99,5").split(",")]
secs = arg("seconds", "620")
par = int(arg("parallel", "4"))
os.makedirs(out, exist_ok=True)
env = dict(os.environ, PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1")


def one(job):
    eng, seed = job
    tag = "base" if eng != "current" else "new"
    path = os.path.join(out, f"{tag}_seed{seed}.json")
    if os.path.exists(path):
        return path, 0
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "realism_health.py"),
                        f"--seed={seed}", f"--engine={eng}", f"--seconds={secs}",
                        f"--out={path}"], cwd=ROOT, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        with open(path + ".err", "w", encoding="utf-8") as f:
            f.write(r.stderr[-5000:])
    return path, r.returncode


jobs = [(e, s) for s in seeds for e in engines]
with ThreadPoolExecutor(max_workers=par) as ex:
    for path, rc in ex.map(one, jobs):
        print(rc, path, flush=True)
