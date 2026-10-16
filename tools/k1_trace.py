#!/usr/bin/env python
"""
Before/after trace of one captured K1 encounter, identical conditions.

    python tools/k1_trace.py [vehicle_id] [pedestrian_id] [from_s] [to_s] [seed] [veh] [ped]

Defaults reproduce the first K1 under-yield captured by
tools/diag_k1_underyields.py: seed 1234, 70 v / 40 p, vehicle_0002 mid-turn
on lane_torikatu_1 against ped_0061, a SIDEWALK pedestrian standing in the
carriageway on sidewalk_hallituskatu_a, around t = 164.9 s.

Three runs, one process, same seed:

  baseline   the pre-change engine (attic/pre_k1_2026_09_25/).
  before     the CURRENT engine with the new hazard rule switched off for
             the whole run. Must reproduce `baseline` tick for tick in this
             window -- the check that nothing else in the engine changed
             behaviour (the run has no emergency vehicle, so the emergency
             changes cannot act).
  after      the current engine with the hazard rule off until `from_s`
             and ON from then: the SAME encounter from the SAME state,
             handled by the new rule. (Switching it on from t = 0 changes
             traffic long before this encounter -- measured: vehicle_0002
             was 340 m from ped_0061 at t = 164 s -- so a from-zero run
             cannot show the same encounter.)

For every tick in the window: speed, applied pedestrian factor, each engine
rule's own value, the hazard record, the real body gap to the pedestrian,
and the detector's cumulative under-yield count.
"""
import contextlib
import importlib
import io
import json
import os
import random
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

a = sys.argv[1:]
VID = a[0] if len(a) > 0 else "vehicle_0002"
PID = a[1] if len(a) > 1 else "ped_0061"
T0 = float(a[2]) if len(a) > 2 else 163.5
T1 = float(a[3]) if len(a) > 3 else 170.0
SEED = int(a[4]) if len(a) > 4 else 1234
VEH = int(a[5]) if len(a) > 5 else 70
PED = int(a[6]) if len(a) > 6 else 40
DT = 1.0 / 60.0


def load():
    tmp = tempfile.mkdtemp(prefix="k1tr_")
    pkg = os.path.join(tmp, "srcbase")
    shutil.copytree(os.path.join(ROOT, "src"), pkg,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ROOT, "attic", "pre_k1_2026_09_25", "simulation_engine.py"),
                os.path.join(pkg, "simulation_engine.py"))
    sys.path.insert(0, tmp)
    return {"before": (importlib.import_module("srcbase.simulation_engine"),
                       importlib.import_module("srcbase.road_network")),
            "after": (importlib.import_module("src.simulation_engine"),
                      importlib.import_module("src.road_network"))}


def trace(mod, rn_mod, hazard_from=None):
    """hazard_from: None = engine as-is; a time = hazard rule off until then."""
    random.seed(SEED)
    rows = []
    with contextlib.redirect_stdout(io.StringIO()):
        rn = rn_mod.RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = mod.SimulationEngine(rn)
        e.spawn_agents({"vehicles": VEH, "pedestrians": PED})
        has_hazard = hasattr(e, "_pedestrian_hazard_factor")
        while e.time < T1:
            if hazard_from is not None and has_hazard:
                if e.time < hazard_from:
                    e._pedestrian_hazard_factor = lambda *a, **k: 1.0
                elif "_pedestrian_hazard_factor" in e.__dict__:
                    del e.__dict__["_pedestrian_hazard_factor"]
            e.update(DT)
            if e.time < T0:
                continue
            v = next((x for x in e.vehicles if x.id == VID), None)
            p = next((x for x in e.pedestrians if x.id == PID), None)
            if v is None or p is None:
                continue
            pos, heading = e._resolve_vehicle_pose(v)
            pp, _ = e._pedestrian_world_pos(p)
            length, width = e._vehicle_dimensions(v)
            row = {
                "tick": e.tick, "t": round(e.time, 3), "lane": v.lane_id,
                "arc": v.turn_arc is not None,
                "speed": round(e._vehicle_speed_mps(v), 3),
                "applied_ped_factor": round(e._last_pedestrian_factors.get(v.id, 1.0), 4),
                "crosswalk_rule": round(e._pedestrian_speed_factor(v), 4),
                "in_lane_rule": round(e._pedestrian_in_lane_factor(v, pos, heading), 4),
                "turning_rule": (round(e._turning_pedestrian_clearance_factor(v, pos, heading), 4)
                                 if v.turn_arc is not None else None),
                "hazard": (getattr(e, "_ped_hazards", {}) or {}).get(v.id),
                "ped_state": p.state,
                "body_gap_m": round(e._point_rect_gap(pp, pos, heading, length, width) - 0.3, 3),
                "detector_under_yields": e.pedestrian_conflict.under_yields,
            }
            rows.append(row)
    return rows, e.get_metrics()["safety"]["vehicle_pedestrian_collisions"]


engines = load()
out = {"vehicle": VID, "pedestrian": PID, "window_s": [T0, T1], "seed": SEED,
       "population": [VEH, PED]}
runs = {"baseline": (engines["before"], None),
        "before": (engines["after"], float("inf")),
        "after": (engines["after"], T0)}
for label, ((mod, rn_mod), hazard_from) in runs.items():
    rows, vp = trace(mod, rn_mod, hazard_from)
    out[label] = {"rows": rows, "vp_collisions": vp,
                  "min_body_gap_m": min((r["body_gap_m"] for r in rows), default=None),
                  "under_yields_at_end": rows[-1]["detector_under_yields"] if rows else None}
    print(f"== {label}: min body gap {out[label]['min_body_gap_m']} m, "
          f"detector under-yields by t={T1}: {out[label]['under_yields_at_end']}, "
          f"vp collisions {vp}")
    for r in rows[::15]:
        hz = r["hazard"]
        print(f"  t={r['t']:7.2f} {r['lane']:>18} arc={int(r['arc'])} v={r['speed']:5.2f} "
              f"pf={r['applied_ped_factor']:.3f} cw={r['crosswalk_rule']:.2f} "
              f"lane={r['in_lane_rule']:.2f} turn={r['turning_rule']} "
              f"hazard={(hz['kind'], hz['conflict_distance_m'], hz['factor']) if hz else None} "
              f"gap={r['body_gap_m']:6.2f} UY={r['detector_under_yields']}")
keys = ("tick", "speed", "applied_ped_factor", "body_gap_m", "detector_under_yields")
same = ([tuple(r[k] for k in keys) for r in out["baseline"]["rows"]]
        == [tuple(r[k] for k in keys) for r in out["before"]["rows"]])
out["before_reproduces_baseline"] = same
print("\ncurrent engine with the hazard rule off reproduces the pre-change engine "
      f"tick for tick in this window: {same}")
os.makedirs("artifacts/k1", exist_ok=True)
with open(f"artifacts/k1/trace_{VID}_{PID}_seed{SEED}.json", "w") as fh:
    json.dump(out, fh, indent=1)
