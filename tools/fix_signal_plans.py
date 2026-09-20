"""Repair the authoritative map's signal plans.

Two defects, both of them a phase plan failing to reserve an interval it
needs. Both are detected and repaired at load by
src/road_network.py::_validate_signal_plans; this writes the result back
to data/maps/keskustori.json so the DATA is correct rather than being
corrected on every load. The loader's validator stays in place as a guard,
and after this runs it finds nothing to repair.

(1) NO INTERGREEN. 14 of 18 junctions ran one group's YELLOW straight into
    the opposing group's GREEN, reserving no time for the junction to
    empty. A vehicle that entered legally on yellow was still crossing
    when its conflicting traffic was released. Traced at
    intersection_pohjois_b: vehicle_0005 entered on yellow at t=440.22 s,
    vehicle_0037 was given green at t=444.33 s, and they met at t=445.75 s
    -- neither having broken a rule. Repaired with an all-red clearance
    interval after each such yellow.

(2) A STARVED PEDESTRIAN CROSSING. Four junctions carried a single phase
    of EW GREEN, duration 9999 s, so their crossings never got a protected
    interval and pedestrians only ever crossed on the 60 s
    PEDESTRIAN_MAX_WAIT_S safety cap. All four are two-arm nodes with ONE
    traffic movement, so no phantom opposing green is invented: they get a
    pelican plan -- green, amber, then all-red long enough to walk.

Idempotent: re-running it on a repaired map changes nothing.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork      # noqa: E402

MAP_PATH = ROOT / "data" / "maps" / "keskustori.json"


def main():
    # Load through RoadNetwork so the plans written back are exactly the
    # ones the engine derives, identified by the same geometry-driven rules
    # rather than by any hardcoded list of intersection ids.
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))

    repairs = list(rn.intergreen_repairs) + list(rn.signal_plan_repairs)
    if not repairs:
        print("nothing to repair -- every signal plan already reserves the "
              "intervals it needs")
        return

    data = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    by_id = {i["id"]: i for i in data["intersections"]}
    signals_by_id = {s["id"]: s for s in data.get("traffic_signals", [])}

    touched = set()
    for intersection in rn.intersections:
        entry = by_id.get(intersection.id)
        if entry is None:
            continue

        phases = [
            {"name": p.name, "duration": float(p.duration),
             "state": p.state, "direction": p.direction}
            for p in intersection.phases
        ]
        existing = [(p.get("direction"), p.get("state"), p.get("duration"))
                    for p in entry.get("phases", [])]
        proposed = [(p["direction"], p["state"], p["duration"])
                    for p in phases]
        if existing == proposed:
            continue

        print(intersection.id + ":")
        print("    before: " + str(existing))
        print("    after : " + str(proposed))
        entry["phases"] = phases
        touched.add(intersection.id)

        signal = signals_by_id.get(entry.get("traffic_signal_id"))
        if signal is not None:
            signal["phase_duration"] = float(
                sum(p["duration"] for p in phases))
            signal["phases"] = [
                {"direction": p["direction"], "state": p["state"],
                 "duration": p["duration"]} for p in phases]

    if not touched:
        print("nothing to write -- map already matches the validated plans")
        return

    MAP_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print("\nrewrote " + str(MAP_PATH) + " ("
          + str(len(touched)) + " signal plans repaired)")


if __name__ == "__main__":
    main()
