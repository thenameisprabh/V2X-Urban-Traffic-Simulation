"""
Runtime proof that a pedestrian walks SIDEWALK -> KERB -> WAIT -> CROSSWALK
-> ROAD -> OPPOSITE SIDEWALK, using real coordinates only.

Every line printed is read straight out of engine state at the tick it
happened. Nothing is inferred from the pedestrian's own FSM label alone:
the road crossing is verified independently with
RoadNetwork.point_is_on_vehicle_lane, so "it was actually on the
carriageway" is established by geometry, not by a state name.
"""
import json, math, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork, closest_point_on_polyline
from src.simulation_engine import SimulationEngine, PEDESTRIAN_MAX_WAIT_S

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1234
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 180.0
OUT = sys.argv[3] if len(sys.argv) > 3 else None
DT = 1 / 60

# The four stretches where the pre-repair map drew pavement over another
# street's carriageway (tools/fix_gore_sidewalks.py), in world space: the
# original sidewalk line between the in-road fractions the strict mask
# reported. A pedestrian walking or waiting inside one would be the
# defect reappearing.
def _sub(a, b, t0, t1):
    return [[a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0],
            [a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1]]

OLD_DRIFT = {
    "kauppakatu_a (62 m)":     _sub([193.304, 752.129], [41.2, 723.61], 0.5584, 0.9610),
    "yliopistonkatu_b (65 m)": _sub([206.998, 752.401], [369.05, 728.57], 0.5583, 0.9571),
    "etelakaari_a west (62 m)": _sub([39.9, 736.5], [369.9, 741.5], 0.0212, 0.2091),
    "etelakaari_a east (65 m)": _sub([39.9, 736.5], [369.9, 741.5], 0.7818, 0.9788),
}

random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
e = SimulationEngine(rn)
e.spawn_agents({"vehicles": 40, "pedestrians": 25})

tracks = {}          # ped id -> list of samples
completed = []       # finished crossings
started = 0
cap_hits = 0
max_wait = 0.0
prev_state = {}
prev_wait = {}
offside_samples = 0                  # SIDEWALK/WAITING sample on a carriageway
offside_by_state = {}                # ...split: WAITING must be 0; SIDEWALK is
                                     # the walk across a junction mouth
drift_samples = {k: {} for k in OLD_DRIFT}   # region -> state -> samples
island_samples = 0                   # samples on the repaired island sidewalks
ISLAND = {"sidewalk_kauppakatu_a", "sidewalk_yliopistonkatu_b", "sidewalk_etelakaari_a"}

for tick in range(int(SECONDS / DT)):
    e.update(DT)
    for p in e.pedestrians:
        pos, _h = e._pedestrian_world_pos(p)
        on_road = rn.point_is_on_vehicle_lane(pos, margin=0.0)
        ps = prev_state.get(p.id)
        if ps == "WAITING" and p.state == "CROSSING":
            started += 1
            if prev_wait.get(p.id, 0.0) >= PEDESTRIAN_MAX_WAIT_S - 1e-6:
                cap_hits += 1
        if p.state == "WAITING":
            max_wait = max(max_wait, p.wait_time)
        prev_state[p.id], prev_wait[p.id] = p.state, p.wait_time
        if p.state in ("SIDEWALK", "WAITING") and on_road:
            offside_samples += 1
            offside_by_state[p.state] = offside_by_state.get(p.state, 0) + 1
        if p.state in ("SIDEWALK", "WAITING") and p.sidewalk_id in ISLAND:
            island_samples += 1
        for name, seg in OLD_DRIFT.items():
            if closest_point_on_polyline(seg, pos)[1] <= 1.0:
                drift_samples[name][p.state] = drift_samples[name].get(p.state, 0) + 1
        sample = {
            "t": round(e.time, 2), "state": p.state,
            "x": round(pos[0], 2), "z": round(pos[1], 2),
            "sidewalk": p.sidewalk_id, "crosswalk": p.crosswalk_id,
            "progress": round(p.cross_progress, 3),
            "on_carriageway": bool(on_road),
            # Vehicles actually yielding to THIS pedestrian right now.
            "yielders": sorted(
                v.id for v in e.vehicles
                if e._last_pedestrian_factors.get(v.id, 1.0) < 1.0
                and e._pedestrian_causing_yield(v) is p),
        }
        track = tracks.setdefault(p.id, [])
        if not track or track[-1]["state"] != sample["state"] \
                or sample["on_carriageway"] != track[-1]["on_carriageway"] \
                or (sample["state"] == "CROSSING"
                    and abs(sample["progress"] - track[-1]["progress"]) >= 0.2):
            track.append(sample)

        # A crossing completes when the pedestrian leaves CROSSING having
        # reached the far kerb AND changed sidewalk.
        if track and len(track) >= 2:
            prev = track[-2]
            if prev["state"] == "CROSSING" and sample["state"] == "SIDEWALK" \
                    and prev["progress"] > 0.8 and sample["sidewalk"] != prev["sidewalk"]:
                completed.append({"ped": p.id, "track": list(track)})
                tracks[p.id] = [sample]

    for gone in [k for k in tracks if k not in {p.id for p in e.pedestrians}]:
        tracks.pop(gone, None)

safety = e.get_metrics()["safety"]
print(f"config: 40 vehicles / 25 pedestrians / seed {SEED} / {SECONDS:.0f} s")
print(f"crossings started (WAITING -> CROSSING)          : {started}")
print(f"crossings completed to the opposite sidewalk     : {len(completed)}")
print(f"vehicle/pedestrian collisions                    : "
      f"{safety['vehicle_pedestrian_collisions']}")
print(f"maximum pedestrian WAITING time                  : {max_wait:.1f} s")
print(f"wait-cap ({PEDESTRIAN_MAX_WAIT_S:.0f} s) activations                  : {cap_hits}")
print(f"SIDEWALK/WAITING samples on a carriageway        : {offside_samples} "
      f"(WAITING: {offside_by_state.get('WAITING', 0)}, SIDEWALK through a junction "
      f"mouth: {offside_by_state.get('SIDEWALK', 0)})")
print(f"samples on the repaired island sidewalks         : {island_samples}")
print("samples inside the four removed drift stretches (by state):")
for name, by_state in drift_samples.items():
    walked = sum(n for s, n in by_state.items() if s in ("SIDEWALK", "WAITING"))
    print(f"   {name:<26} {dict(by_state) or '{}'}   sidewalk/waiting: {walked}")

def show(entry, n):
    print(f"\n=== CROSSING {n}: {entry['ped']} ===")
    print(f"{'t (s)':>8} {'state':>9} {'x':>8} {'z':>8} {'onRoad':>7} "
          f"{'prog':>5}  sidewalk / crosswalk / vehicles yielding")
    for smp in entry["track"]:
        who = ",".join(smp["yielders"]) or "-"
        where = smp["crosswalk"] or smp["sidewalk"]
        print(f"{smp['t']:>8.2f} {smp['state']:>9} {smp['x']:>8.2f} {smp['z']:>8.2f} "
              f"{'YES' if smp['on_carriageway'] else 'no':>7} {smp['progress']:>5.2f}  "
              f"{where} | yields: {who}")

# Show the richest examples: ones that waited, and ones a vehicle yielded for.
ranked = sorted(completed, key=lambda c: (
    -sum(1 for s in c["track"] if s["yielders"]),
    -sum(1 for s in c["track"] if s["state"] == "WAITING")))
for i, entry in enumerate(ranked[:3], 1):
    show(entry, i)

if OUT:
    Path(OUT).write_text(json.dumps({
        "seed": SEED, "seconds": SECONDS,
        "crossings_started": started,
        "crossings_completed": len(completed),
        "vehicle_pedestrian_collisions": safety["vehicle_pedestrian_collisions"],
        "max_pedestrian_wait_s": round(max_wait, 2),
        "wait_cap_activations": cap_hits,
        "sidewalk_or_waiting_samples_on_carriageway": offside_samples,
        "carriageway_samples_by_state": offside_by_state,
        "island_sidewalk_samples": island_samples,
        "old_drift_region_samples": drift_samples,
        "examples": ranked[:5],
    }, indent=2))
    print(f"\nwritten: {OUT}")
