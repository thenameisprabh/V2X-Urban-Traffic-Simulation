#!/usr/bin/env python
"""
Run the pytest suite as N independent pytest processes, one per shard of
test FILES (2026-11-16 pass). The suite takes about five hours in one
process; no plugin is needed for this and nothing is installed.

    python tools/run_tests_parallel.py --out=<dir> [--shards=6]
        [--basetemp=<dir on a drive with room>] [--files=a.py,b.py] [-- <pytest args>]

Each shard writes <out>/shard_<i>.txt (full pytest output). A summary with
every shard's last line and every FAILED/ERROR line is printed and written
to <out>/summary.txt. Exit code 0 only if every shard passed.

No test ever sees a real AI credential: KESKUSTORI_DOTENV=off is set here as
well as by conftest.py.
"""
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default=None):
    for a in sys.argv[1:]:
        if a == "--":
            break
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def main():
    out = arg("out")
    if not out:
        raise SystemExit("--out=<dir> is required")
    n = int(arg("shards", "6"))
    base = arg("basetemp", os.path.join(out, "tmp"))
    extra = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    files = arg("files")
    if files:
        paths = [os.path.join(ROOT, "tests", f) if not os.path.isabs(f) else f
                 for f in files.split(",")]
    else:
        paths = sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py")))
    os.makedirs(out, exist_ok=True)
    os.makedirs(base, exist_ok=True)     # pytest creates only the last component

    # Longest-first into the currently lightest shard. File size is a poor
    # proxy for run time, so shards finish unevenly; that is accepted.
    weights = sorted(((os.path.getsize(p), p) for p in paths), reverse=True)
    shards = [[0, []] for _ in range(min(n, len(paths)))]
    for w, p in weights:
        s = min(shards, key=lambda x: x[0])
        s[0] += w
        s[1].append(p)

    env = dict(os.environ, KESKUSTORI_DOTENV="off", PYTHONIOENCODING="utf-8",
               OPENBLAS_NUM_THREADS="1")
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
              "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_IDENTITY_TOKEN"):
        env.pop(k, None)

    def run(i):
        log = os.path.join(out, f"shard_{i}.txt")
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            f.write("FILES: " + " ".join(os.path.basename(p) for p in shards[i][1]) + "\n")
            f.flush()
            rc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--no-header", "--tb=short",
                 "-p", "no:cacheprovider",
                 f"--basetemp={os.path.join(base, f'shard_{i}')}", *extra, *shards[i][1]],
                cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        return i, rc, time.time() - t0, log

    lines = []
    worst = 0
    with ThreadPoolExecutor(max_workers=len(shards)) as ex:
        for i, rc, secs, log in ex.map(run, range(len(shards))):
            worst = max(worst, rc)
            with open(log, encoding="utf-8", errors="replace") as f:
                text = f.read().splitlines()
            tail = next((ln for ln in reversed(text) if ln.strip()), "")
            lines.append(f"shard {i}: exit {rc}, {secs / 60:.1f} min, "
                         f"{len(shards[i][1])} files: {tail.strip('= ')}")
            lines += ["   " + ln for ln in text if ln.startswith(("FAILED", "ERROR"))]
    summary = "\n".join(lines)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)
    sys.exit(0 if worst == 0 else 1)


if __name__ == "__main__":
    main()
