"""
Engine identity check for the 2026-09-28 AI integration.

    python tools/ai_identity_ab.py [vehicles] [pedestrians] [seconds] [seeds...]
        [--base=pre_ai_2026_09_28] [--out path.json]

Runs, from the same seed and population, tick by tick:

  base     the engine as it was before the AI patch (attic/<base>/)
  plain    the patched engine, no AI stack
  dryrun   the patched engine with the FULL AI stack attached -- simulated
           LiDAR, tracking, V2X bus, context building, fallback policy,
           validator -- but a dry-run executor that applies nothing

and hashes each engine's complete agent state every tick (vehicle id,
lane, position, speed, pedestrian id, state, position) plus the global
`random` state. "plain" and "dryrun" must equal "base" on every tick: that
is the evidence that the patch is inert without AI actions, and that the
whole perception/V2X/AI pipeline is read-only.

Reports the first divergent tick per variant (or none) and the engine's
safety metrics for each.
"""

import contextlib
import hashlib
import importlib
import io
import json
import os
import random
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
DT = 1.0 / 60.0


def load_base(base_dir):
    tmp = tempfile.mkdtemp(prefix="aiab_")
    pkg = os.path.join(tmp, "srcbase")
    shutil.copytree(os.path.join(ROOT, "src"), pkg,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ROOT, "attic", base_dir, "simulation_engine.py"),
                os.path.join(pkg, "simulation_engine.py"))
    sys.path.insert(0, tmp)
    return (importlib.import_module("srcbase.simulation_engine"),
            importlib.import_module("srcbase.road_network"))


def build(engine_mod, rn_mod, seed, veh, ped):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = rn_mod.RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = engine_mod.SimulationEngine(rn)
        e.spawn_agents({"vehicles": veh, "pedestrians": ped})
    return e


def state_hash(e):
    h = hashlib.sha256()
    for v in e.vehicles:
        h.update(f"{v.id}|{v.lane_id}|{v.position!r}|{v.speed!r};".encode())
    for p in e.pedestrians:
        h.update(f"{p.id}|{p.state}|{p.position!r};".encode())
    return h.hexdigest()


def safety(e):
    m = e.get_metrics()
    s = m["safety"]
    return {"collisions_vv": s["vehicle_vehicle_collisions"],
            "collisions_vp": s["vehicle_pedestrian_collisions"],
            "red_light_violations": s["signal_compliance"]["red_light_violations"],
            "under_yields": m["pedestrians"]["conflicts"]["under_yields"]}


def run(seed, veh, ped, seconds, base_dir):
    base_mod, base_rn = load_base(base_dir)
    import src.simulation_engine as cur_mod
    import src.road_network as cur_rn
    from src.ai.stack import AIStack

    engines = {"base": build(base_mod, base_rn, seed, veh, ped),
               "plain": build(cur_mod, cur_rn, seed, veh, ped),
               "dryrun": build(cur_mod, cur_rn, seed, veh, ped)}
    engines["dryrun"].ai_stack = AIStack(engines["dryrun"], seed=seed,
                                         provider=None, apply_actions=False)
    diverged = {"plain": None, "dryrun": None}
    wall = {k: 0.0 for k in engines}
    ticks = int(seconds / DT)
    for tick in range(ticks):
        start_state = random.getstate()
        hashes, rstates = {}, {}
        for name, e in engines.items():
            random.setstate(start_state)
            t0 = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                if tick == int(10.0 / DT):
                    e.spawn_emergency_response("intersection_main")
                e.update(DT)
            wall[name] += time.perf_counter() - t0
            hashes[name] = state_hash(e)
            rstates[name] = random.getstate()
        for name in ("plain", "dryrun"):
            if diverged[name] is None and (hashes[name] != hashes["base"]
                                           or rstates[name] != rstates["base"]):
                diverged[name] = {"tick": tick, "time": round(tick * DT, 3)}
        random.setstate(rstates["base"])
    stack = engines["dryrun"].ai_stack
    return {
        "seed": seed, "vehicles": veh, "pedestrians": ped, "seconds": seconds,
        "base": base_dir,
        "first_divergence": diverged,
        "identical": all(v is None for v in diverged.values()),
        "safety": {k: safety(e) for k, e in engines.items()},
        "ms_per_tick": {k: round(w / ticks * 1000, 2) for k, w in wall.items()},
        "dryrun_ai_status": {
            "mode": stack.runtime.status()["mode"],
            "cycles": stack.runtime.status()["counts"].get("cycles", 0),
            "runtime_errors": stack.runtime.status()["counts"].get("runtime_errors", 0),
            "items_accepted": stack.runtime.status()["counts"].get("items_accepted", 0),
            "sweeps": stack.perception.sweeps},
        "ai_stack_errors": engines["dryrun"].ai_stack_errors,
    }


def main(argv):
    base = next((a.split("=", 1)[1] for a in argv if a.startswith("--base=")),
                "pre_ai_2026_09_28")
    out = None
    if "--out" in argv:
        out = argv[argv.index("--out") + 1]
    pos = [a for a in argv if not a.startswith("--") and a != out]
    veh = int(pos[0]) if pos else 70
    ped = int(pos[1]) if len(pos) > 1 else 40
    secs = float(pos[2]) if len(pos) > 2 else 60.0
    seeds = [int(s) for s in pos[3:]] or [7]
    results = []
    for seed in seeds:
        r = run(seed, veh, ped, secs, base)
        results.append(r)
        print(json.dumps(r))
        sys.stdout.flush()
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    print("ALL IDENTICAL" if all(r["identical"] for r in results)
          else "DIVERGENCE FOUND")


if __name__ == "__main__":
    main(sys.argv[1:])
