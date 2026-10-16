#!/usr/bin/env python
"""
Where does the K1 tick-cost increase come from?  Same-process audit.

    python tools/perf_audit.py [vehicles] [pedestrians] [rounds] [--out=file.json]

Part 1 -- whole-tick A/B, alternating in ONE process (seed 1234, 10 s
warm-up, 30 s timed at 60 Hz), five configurations:

  before            pre-K1 engine (attic/pre_k1_2026_09_25), detector on
  before_nodet      pre-K1 engine, detector observe() replaced by a no-op
  after             current engine, detector on
  after_nodet       current engine, detector off
  after_rule_off    current engine, K1 hazard rule returning 1.0 (the
                    rule-off engine reproduces pre-K1 traffic; see
                    tools/k1_trace.py), detector on
  after_shadow      current engine, K1 rule COMPUTED every call but its
                    value discarded (returns 1.0) -- pre-K1 traffic, full
                    rule compute cost, detector on

  after_rule_off - before     = new code outside the rule, on the same traffic
  after_shadow - after_rule_off = compute cost of the rule itself
  after - after_shadow        = cost of the different traffic the rule produces
                                (behaviour: A)
  (after - after_nodet) vs (before - before_nodet) = detector cost on each
                                engine's traffic (B)

Part 2 -- component timers. One instrumented run of each engine (same
seed/window). Each listed method is wrapped on the INSTANCE with a
perf_counter timer (inclusive time, call count). Wrapper overhead is
calibrated and subtracted per call. Nested wrapped calls are reported
inclusive; the nesting is stated in the table.
"""
import contextlib
import importlib
import io
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
a = [x for x in sys.argv[1:] if not x.startswith("--")]
VEH = int(a[0]) if len(a) > 0 else 70
PED = int(a[1]) if len(a) > 1 else 40
ROUNDS = int(a[2]) if len(a) > 2 else 3
OUT = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--out=")), None)
SKIP_AB = "--components-only" in sys.argv
DT = 1.0 / 60.0
WARM_S, TIMED_S, SEED = 10.0, 30.0, 1234

tmp = tempfile.mkdtemp(prefix="perfaudit_")
shutil.copytree(os.path.join(ROOT, "src"), os.path.join(tmp, "srcbase"),
                ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy(os.path.join(ROOT, "attic", "pre_k1_2026_09_25", "simulation_engine.py"),
            os.path.join(tmp, "srcbase", "simulation_engine.py"))
sys.path.insert(0, tmp)
ENGINES = {"before": (importlib.import_module("srcbase.simulation_engine"),
                      importlib.import_module("srcbase.road_network")),
           "after": (importlib.import_module("src.simulation_engine"),
                     importlib.import_module("src.road_network"))}


def build(label):
    mod, rn_mod = ENGINES[label]
    random.seed(SEED)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = rn_mod.RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = mod.SimulationEngine(rn)
        e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
    return e


def configure(e, cfg):
    if cfg.endswith("_nodet"):
        e.pedestrian_conflict.observe = lambda engine: None
    if cfg == "after_rule_off":
        e._pedestrian_hazard_factor = lambda *a_, **k_: 1.0
    if cfg == "after_shadow":
        real = type(e)._pedestrian_hazard_factor

        def shadow(*a_, **k_):
            real(e, *a_, **k_)
            e._ped_hazards.clear()
            return 1.0
        e._pedestrian_hazard_factor = shadow


def time_cfg(cfg):
    e = build("before" if cfg.startswith("before") else "after")
    configure(e, cfg)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(int(WARM_S / DT)):
            e.update(DT)
        t0 = time.perf_counter()
        for _ in range(int(TIMED_S / DT)):
            e.update(DT)
        el = time.perf_counter() - t0
    m = e.get_metrics()
    speeds = [e._vehicle_speed_mps(v) for v in e.vehicles]
    return (el / (TIMED_S / DT) * 1000.0,
            {"mean_speed_end": round(sum(speeds) / max(1, len(speeds)), 3),
             "under_yields": m["pedestrians"]["conflicts"]["under_yields"]})


CONFIGS = ["before", "before_nodet", "after", "after_nodet", "after_rule_off", "after_shadow"]
ab = {c: [] for c in CONFIGS}
ab_meta = {}
if not SKIP_AB:
    for r in range(ROUNDS):
        for c in CONFIGS:
            ms, meta = time_cfg(c)
            ab[c].append(round(ms, 3))
            ab_meta[c] = meta
            print(f"round {r} {c:15s} {ms:7.2f} ms/tick {meta}", flush=True)

# ---------------------------------------------------------------- part 2
ENGINE_METHODS = [
    # pedestrian rules
    ("_pedestrian_speed_factor", "ped: crosswalk rule"),
    ("_pedestrian_in_lane_factor", "ped: in-lane rule"),
    ("_turning_pedestrian_clearance_factor", "ped: turning rule"),
    ("_pedestrian_yield_recovery_factor", "ped: yield recovery"),
    ("_pedestrian_hazard_factor", "K1 rule (inclusive)"),
    ("_pedestrian_path_conflict", "K1 > path conflict (inclusive)"),
    ("_vehicle_path_samples", "K1 > vehicle path projection (D)"),
    ("_pedestrian_trajectory", "K1 > pedestrian route projection (E)"),
    ("_emergency_pedestrian_factor", "emergency ped factor"),
    # vehicles / intersections
    ("_following_speed_factor", "following"),
    ("_turn_clearance_factor", "turn clearance"),
    ("_turning_self_clearance_factor", "turn self clearance"),
    ("_cross_traffic_clearance_factor", "cross traffic"),
    ("_signal_speed_factor", "signal factor"),
    ("_intersection_entry_factor", "intersection gate"),
    ("_crossing_entry_factor", "crossing gate"),
    ("_crossing_escape_factor", "crossing escape"),
    ("_try_intersection_transition", "turn commit (inclusive)"),
    ("_turn_arc_is_clear", "turn commit > arc sweep"),
    ("_enforce_signal_stop_line", "stop-line guard"),
    ("_resolve_deadlocks", "deadlock arbitration"),
    ("_record_progress_diagnostics", "progress diagnostics"),
    ("_compute_following_leaders", "leader index"),
    ("_update_intersection_occupancy", "junction occupancy"),
    # v2x / emergency
    ("_detect_ica_conflicts", "V2X: ICA"),
    ("_record_v2x_responses", "V2X: response ledger"),
    ("_vehicles_within_range", "V2X: range query"),
    ("_emergency_yield_factor", "V2X: EVA yield grading"),
    ("_update_emergency_missions", "emergency missions"),
    # world
    ("_update_pedestrians", "pedestrian movement"),
    ("_update_collision_metrics", "collision metrics"),
    ("_maintain_population", "population"),
    ("_resolve_vehicle_pose", "pose resolution (called everywhere)"),
]
DETECTOR_METHODS = [("observe", "detector observe (inclusive)"),
                    ("_closest_conflict", "detector > closest conflict"),
                    ("_path_projector", "detector > path projector build")]


def calibrate():
    def f():
        return None
    n = 200000
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    base = time.perf_counter() - t0
    acc = [0.0, 0]

    def w():
        t = time.perf_counter()
        try:
            return f()
        finally:
            acc[0] += time.perf_counter() - t
            acc[1] += 1
    t0 = time.perf_counter()
    for _ in range(n):
        w()
    wrapped = time.perf_counter() - t0
    return max(0.0, (wrapped - base) / n)


def instrument(obj, names, stats):
    for name, label in names:
        fn = getattr(obj, name, None)
        if fn is None:
            continue
        acc = stats.setdefault(label, [0.0, 0])

        def make(fn=fn, acc=acc):
            def w(*a_, **k_):
                t = time.perf_counter()
                try:
                    return fn(*a_, **k_)
                finally:
                    acc[0] += time.perf_counter() - t
                    acc[1] += 1
            return w
        setattr(obj, name, make())


def components(label):
    e = build(label)
    stats = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(int(WARM_S / DT)):
            e.update(DT)
        instrument(e, ENGINE_METHODS, stats)
        instrument(e.pedestrian_conflict, DETECTOR_METHODS, stats)
        if hasattr(e, "emergency_observer"):
            instrument(e.emergency_observer, [("observe", "emergency observer")], stats)
        instrument(e.intersection_manager, [("update", "signal controller")], stats)
        instrument(e.signal_compliance, [("observe_before", "signal compliance (before)"),
                                         ("observe_after", "signal compliance (after)")], stats)
        ticks = int(TIMED_S / DT)
        t0 = time.perf_counter()
        for _ in range(ticks):
            e.update(DT)
        total = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(60):
            e.get_state()
        state_ms = (time.perf_counter() - t0) / 60 * 1000.0
    return e, stats, total, ticks, state_ms


overhead = calibrate()
comp = {}
for label in ("before", "after"):
    e, stats, total, ticks, state_ms = components(label)
    rows = {}
    for k, (t, n) in stats.items():
        corr = max(0.0, t - n * overhead)
        rows[k] = {"ms_per_tick": round(corr / ticks * 1000.0, 3),
                   "calls_per_tick": round(n / ticks, 1),
                   "us_per_call": round(corr / n * 1e6, 2) if n else None}
    comp[label] = {"total_ms_per_tick_instrumented": round(total / ticks * 1000.0, 3),
                   "get_state_ms": round(state_ms, 3), "components": rows}

print(f"\nwrapper overhead {overhead * 1e6:.3f} us/call (subtracted)")
labels = sorted(set(comp["before"]["components"]) | set(comp["after"]["components"]),
                key=lambda k: -comp["after"]["components"].get(k, {}).get("ms_per_tick", 0))
print(f"{'component':42s} {'before ms':>9s} {'after ms':>9s} {'delta':>8s} "
      f"{'calls b':>8s} {'calls a':>8s} {'us/call b':>9s} {'us/call a':>9s}")
for k in labels:
    b = comp["before"]["components"].get(k, {})
    af = comp["after"]["components"].get(k, {})
    print(f"{k:42s} {b.get('ms_per_tick', 0):9.3f} {af.get('ms_per_tick', 0):9.3f} "
          f"{af.get('ms_per_tick', 0) - b.get('ms_per_tick', 0):8.3f} "
          f"{b.get('calls_per_tick', 0):8.1f} {af.get('calls_per_tick', 0):8.1f} "
          f"{str(b.get('us_per_call')):>9s} {str(af.get('us_per_call')):>9s}")
for label in ("before", "after"):
    print(label, "instrumented total", comp[label]["total_ms_per_tick_instrumented"],
          "ms/tick; get_state", comp[label]["get_state_ms"], "ms")

summary = {}
if not SKIP_AB:
    med = {c: statistics.median(v) for c, v in ab.items()}
    summary = {
        "median_ms": {c: round(v, 3) for c, v in med.items()},
        "total_increase_ms": round(med["after"] - med["before"], 3),
        "new_code_outside_rule_ms": round(med["after_rule_off"] - med["before"], 3),
        "rule_compute_ms": round(med["after_shadow"] - med["after_rule_off"], 3),
        "behaviour_traffic_ms": round(med["after"] - med["after_shadow"], 3),
        "detector_before_ms": round(med["before"] - med["before_nodet"], 3),
        "detector_after_ms": round(med["after"] - med["after_nodet"], 3),
    }
    print("\nA/B:", json.dumps(summary, indent=1))
    print("meta:", json.dumps(ab_meta))
if OUT:
    with open(OUT, "w") as fh:
        json.dump({"config": {"vehicles": VEH, "pedestrians": PED, "rounds": ROUNDS,
                              "seed": SEED, "warm_s": WARM_S, "timed_s": TIMED_S},
                   "ab_ms": ab, "ab_meta": ab_meta, "summary": summary,
                   "wrapper_overhead_us": overhead * 1e6, "components": comp}, fh, indent=1)
