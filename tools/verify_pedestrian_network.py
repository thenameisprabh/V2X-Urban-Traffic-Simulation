"""
Pedestrian network verification, read out of the LOADED runtime network.

    python tools/verify_pedestrian_network.py [map.json]

Per sidewalk: every in-road stretch (strict mask, the same test that gates
pedestrian placement), classified as a short TRANSVERSAL (the footway
crossing a side street's mouth) or long parallel DRIFT (pavement drawn
over carriageway), and whether either terminus is in the road.

Per crossing: whether the loader attached it to a sidewalk pair, the two
kerb points, whether they straddle the crossed road, and whether either
kerb point is itself inside a lane corridor.

Connectivity: sidewalks as nodes, crossings as edges -> components.

Exit code 1 on any drift stretch, terminus defect, unattached crossing,
same-side crossing or sidewalk with no crossing at all.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import (RoadNetwork, closest_point_on_polyline,  # noqa: E402
                              polyline_length)
from src.simulation_engine import (SimulationEngine,                    # noqa: E402
                                   PEDESTRIAN_SPAWN_LANE_CLEARANCE_M)

MAP = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data/maps/keskustori.json")
DRIFT_MIN_M = 20.0

rn = RoadNetwork()
rn.load_from_json(MAP)
e = SimulationEngine(rn)

problems = []
sidewalks = [s for s in rn.sidewalks]
print(f"map: {MAP}")
print(f"sidewalks: {len(sidewalks)}   crossings: {len(rn.crosswalks)}")

print("\n--- SIDEWALKS ---")
longest_transversal = 0.0
for sw in sidewalks:
    sid, geom = sw["id"], sw["geometry"]
    total = polyline_length(geom)
    mask = e._sidewalk_road_mask(sid, allow_crossings=False)
    stretches = [(lo, hi, (hi - lo) * total) for lo, hi in mask]
    drift = [s for s in stretches if s[2] >= DRIFT_MIN_M]
    term = [s for s in stretches if s[0] <= 1e-9 or s[1] >= 1 - 1e-9]
    xs = rn.sidewalk_crosswalks.get(sid, [])
    for s in stretches:
        if s[2] < DRIFT_MIN_M:
            longest_transversal = max(longest_transversal, s[2])
    flag = "OK"
    if drift:
        flag = "DRIFT"
        problems.append(f"{sid}: drift {[round(s[2], 1) for s in drift]} m")
    if term:
        flag = "TERMINUS-IN-ROAD"
        problems.append(f"{sid}: terminus in road")
    if not xs:
        flag = "NO-CROSSING"
        problems.append(f"{sid}: no crossing attached")
    print(f"{sid:<28} {total:6.1f} m  in-road {[round(s[2], 1) for s in stretches]!s:<22} "
          f"crossings {len(xs)}  {flag}")
print(f"longest transversal (side-street mouth) on any sidewalk: {longest_transversal:.1f} m")

print("\n--- CROSSINGS ---")
attached = 0
for cw in rn.crosswalks:
    g = rn.crosswalk_geometry.get(cw["id"])
    if g is None:
        problems.append(f"{cw['id']}: not attached to a sidewalk pair")
        print(f"{cw['id']:<28} UNATTACHED")
        continue
    attached += 1
    a, b = g["a"], g["b"]
    span = math.hypot(a[0] - b[0], a[1] - b[1])
    road = rn.get_road(cw.get("road_id")) if cw.get("road_id") else None
    straddles = None
    if road is not None:
        r0, r1 = road.geometry[0], road.geometry[-1]
        tx, tz = r1[0] - r0[0], r1[1] - r0[1]
        sides = []
        for p in (a, b):
            _t, _d, q = closest_point_on_polyline(road.geometry, p)
            sides.append(tx * (p[1] - q[1]) - tz * (p[0] - q[0]) >= 0)
        straddles = sides[0] != sides[1]
        if not straddles:
            problems.append(f"{cw['id']}: both kerbs on one side of {road.id}")
    kerb_in_lane = [rn.point_is_on_vehicle_lane(p, margin=0.0) for p in (a, b)]
    if any(kerb_in_lane):
        problems.append(f"{cw['id']}: kerb point inside a lane {kerb_in_lane}")
    print(f"{cw['id']:<28} {g['sidewalk_a']:<27} <-> {g['sidewalk_b']:<27} "
          f"span {span:5.1f} m  straddles={straddles}  kerb_in_lane={kerb_in_lane}")
print(f"attached: {attached}/{len(rn.crosswalks)}")

print("\n--- CONNECTIVITY (sidewalks = nodes, crossings = edges) ---")
adj = {sw["id"]: set() for sw in sidewalks}
for g in rn.crosswalk_geometry.values():
    adj[g["sidewalk_a"]].add(g["sidewalk_b"])
    adj[g["sidewalk_b"]].add(g["sidewalk_a"])
seen, comps = set(), []
for start in adj:
    if start in seen:
        continue
    stack, comp = [start], []
    seen.add(start)
    while stack:
        n = stack.pop()
        comp.append(n)
        for m in adj[n] - seen:
            seen.add(m)
            stack.append(m)
    comps.append(sorted(comp))
comps.sort(key=len, reverse=True)
print(f"components: {len(comps)}  sizes: {[len(c) for c in comps]}")
for c in comps[1:]:
    print(f"   isolated component: {c}")

print("\n" + "=" * 72)
print(f"PROBLEMS: {len(problems)}")
for p in problems:
    print("  !!", p)
sys.exit(1 if problems else 0)
