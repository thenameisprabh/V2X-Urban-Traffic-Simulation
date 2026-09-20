"""Every intersection x signal group: does it ever go RED? And which
crosswalks depend on a group that never does?"""
import sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn)
ints = rn.intersections
ints = list(ints.values()) if isinstance(ints, dict) else ints
groups = [(i.id, d) for i in ints for d in ('NS', 'EW')]
hist = {g: Counter() for g in groups}
DT = 1/60
for _ in range(int(180/DT)):
    e.update(DT)
    for g in groups:
        hist[g][e.intersection_manager.get_signal_state(g[0], g[1])] += 1

print(f"{'intersection':<24} {'grp':<4} {'distribution over 180 s':<40} {'RED?':>5}")
print("-"*78)
never_red = []
for g in groups:
    tot = sum(hist[g].values())
    desc = ", ".join(f"{k}:{100*v/tot:.0f}%" for k, v in sorted(hist[g].items()))
    ok = 'RED' in hist[g]
    if not ok:
        never_red.append(g)
    print(f"{g[0]:<24} {g[1]:<4} {desc:<40} {str(ok):>5}"
          + ("   <== NEVER RED" if not ok else ""))

print()
print(f"groups that NEVER go RED: {len(never_red)} / {len(groups)}")
for g in never_red:
    print(f"   {g[0]} {g[1]}")

print()
print("crosswalks bound to a group that never goes RED:")
bad = 0
for cw_id, geom in rn.crosswalk_geometry.items():
    iid, dirn = geom.get('intersection_id'), geom.get('direction')
    if iid is None:
        continue
    if (iid, dirn) in never_red:
        bad += 1
        print(f"   {cw_id:<28} -> {iid} {dirn}")
print(f"   total: {bad} of {len(rn.crosswalk_geometry)} crosswalks")

print()
print("--- why? incoming approach bearings per intersection ---")
import math
for i in ints:
    if not any((i.id, d) in never_red for d in ('NS', 'EW')):
        continue
    print(f"{i.id} at {i.position}:")
    for lane_id in i.incoming_lanes:
        lane = rn.get_lane(lane_id)
        road = rn.get_road(lane.road_id)
        dx = road.end[0]-road.start[0]; dz = road.end[1]-road.start[1]
        axis = 'EW' if abs(dx) >= abs(dz) else 'NS'
        print(f"    {lane_id:<20} road {lane.road_id:<20} vec=({dx:+.0f},{dz:+.0f}) axis={axis}")
