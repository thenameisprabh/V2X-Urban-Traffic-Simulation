"""
Which AI action type causes a measured change? Ablate the fallback policy.

    python tools/ai_ablation.py <seed> <variant> [seconds] [--out path.json]

variant: full | no_speed | no_priority
Runs tools/ai_ab.run('fallback', ...) with the fallback policy's output
stripped of one action type before validation, so the difference to
"full" isolates that type. Used to attribute the hard over-yield rise.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import ai_ab                                                   # noqa: E402
from src.ai.fallback_policy import FallbackPolicy              # noqa: E402

seed = int(sys.argv[1])
variant = sys.argv[2]
seconds = float(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 300.0
out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None

_orig = FallbackPolicy.decide


def decide(self, ctx):
    d = _orig(self, ctx)
    if variant == "no_speed":
        d["actions"] = []
    elif variant == "no_priority":
        d["priority_requests"] = []
    return d


FallbackPolicy.decide = decide
r = ai_ab.run("fallback", seed, 70, 40, seconds)
r["variant"] = variant
print(json.dumps({k: r[k] for k in ("variant", "seed", "over_yields_hard", "over_yields_soft",
                                    "mean_speed_mps", "collisions_vv", "collisions_vp",
                                    "red_light_violations", "under_yields")}
                 | {"executor": r["ai"]["executor"], "ev": r["emergency"]}))
if out:
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(r, fh, indent=2)
