"""Blocker 2A: a 180-second sweep of every signal group.

For each (intersection, group) records the phase states observed, the time
spent in each, and the number of state transitions -- the evidence that a
group actually cycles rather than sitting in one colour.

A group that stays RED for the whole sweep is reported separately from one
that stays GREEN. They are not the same finding: at a two-arm node (a
street bending into another) there is genuinely no second traffic movement,
so its NS group is permanently RED because nothing ever approaches on it.
That is the absence of a movement, not a stuck signal. A group stuck GREEN
with a crossing attached to it IS a defect -- that crossing can never be
walked under protection.
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork          # noqa: E402
from src.simulation_engine import SimulationEngine  # noqa: E402

SECONDS = 180.0
DT = 1.0 / 60.0

rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
engine = SimulationEngine(rn)

groups = [(i.id, g) for i in rn.intersections for g in ("NS", "EW")]
time_in = {g: Counter() for g in groups}
transitions = {g: 0 for g in groups}
last = {g: None for g in groups}

# Which crossings depend on each group going RED, and how many vehicle
# approaches each group actually carries.
crossings = {}
for cw_id, geom in rn.crosswalk_geometry.items():
    iid = geom.get("intersection_id")
    if iid:
        key = (iid, (geom.get("direction") or "NS").upper())
        crossings.setdefault(key, []).append(cw_id)

approaches = {}
for iid, movements in rn.intersection_movements.items():
    for movement in movements:
        approaches[(iid, movement["group"])] = len(movement["lanes"])

for _ in range(int(SECONDS / DT)):
    engine.update(DT)
    for key in groups:
        state = engine.intersection_manager.get_signal_state(key[0], key[1])
        time_in[key][state] += DT
        if last[key] is not None and state != last[key]:
            transitions[key] += 1
        last[key] = state

print("=" * 108)
print(f"SIGNAL SWEEP -- {SECONDS:.0f} s, dt={DT:.4f}")
print("=" * 108)
header = (f"{'intersection':<26} {'grp':<4} {'lanes':>5} {'transitions':>11}  "
          f"{'time in each state (s)':<40} crossings")
print(header)
print("-" * 108)

stuck_green = []
stuck_red = []
for key in groups:
    iid, group = key
    seen = time_in[key]
    desc = ", ".join(f"{state}:{secs:.1f}" for state, secs in sorted(seen.items()))
    cws = crossings.get(key, [])
    lanes = approaches.get(key, 0)
    states = set(seen)
    if states == {"GREEN"}:
        stuck_green.append(key)
    if states == {"RED"}:
        stuck_red.append(key)
    flag = ""
    if states == {"GREEN"} and cws:
        flag = "  <== STUCK GREEN, crossing starved"
    elif states == {"RED"} and lanes == 0:
        flag = "  (no approach on this group -- nothing to serve)"
    print(f"{iid:<26} {group:<4} {lanes:>5} {transitions[key]:>11}  "
          f"{desc:<40} {len(cws)}{flag}")

print()
print("=" * 108)
focus = ["intersection_lansi_a", "intersection_etela_a",
         "intersection_etela_b", "intersection_ita_a"]
print("BLOCKER 2A FOCUS -- the four groups reported as permanently GREEN")
print("=" * 108)
for iid in focus:
    for group in ("NS", "EW"):
        key = (iid, group)
        seen = time_in[key]
        desc = ", ".join(f"{s}:{v:.1f}s" for s, v in sorted(seen.items()))
        print(f"{iid:<26} {group:<4} transitions={transitions[key]:<4} "
              f"lanes={approaches.get(key, 0)} "
              f"crossings={len(crossings.get(key, []))}   {desc}")
    print()

print("=" * 108)
print(f"groups stuck GREEN for the whole sweep : {len(stuck_green)} / {len(groups)}")
for key in stuck_green:
    print(f"   {key[0]} {key[1]}  crossings={len(crossings.get(key, []))}")
starved = [k for k in stuck_green if crossings.get(k)]
print(f"   of which starve a crossing          : {len(starved)}")
print(f"groups permanently RED (no approach)   : "
      f"{len([k for k in stuck_red if approaches.get(k, 0) == 0])}")
mislabelled = [k for k in stuck_red if approaches.get(k, 0) > 0]
print(f"groups permanently RED WITH approaches : {len(mislabelled)}   "
      f"<-- would be a real defect")
for key in mislabelled:
    print(f"   {key[0]} {key[1]}")
print()
print(f"crosswalks bound to a starved group    : "
      f"{sum(len(crossings.get(k, [])) for k in starved)} of "
      f"{len(rn.crosswalk_geometry)}")
