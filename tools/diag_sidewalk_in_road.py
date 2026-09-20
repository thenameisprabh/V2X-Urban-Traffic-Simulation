"""Which sidewalks have carriageway overlap touching a polyline terminus?

A pedestrian standing in a road stretch escapes toward the NEAR END of
that stretch. When the stretch runs to t=0 or t=1, that "end" is the
polyline terminus, not a kerb -- walking to it does not leave the road,
and position clamping pins the pedestrian there.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork, polyline_length
from src.simulation_engine import SimulationEngine

rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn)
sidewalks = rn.sidewalks
items = sidewalks.items() if isinstance(sidewalks, dict) else [(s['id'], s) for s in sidewalks]

tot = 0; bad = []
print(f"{'sidewalk':<30} {'len_m':>7} {'road stretches (t-space)':<44} {'terminus?':>9}")
print("-"*95)
for sid, sw in items:
    tot += 1
    mask = e._sidewalk_road_mask(sid, allow_crossings=False)
    if not mask:
        continue
    geom = sw.get('geometry') or []
    L = polyline_length(geom) if len(geom) >= 2 else 0.0
    touch = [(lo, hi) for lo, hi in mask if lo <= 1e-9 or hi >= 1.0 - 1e-9]
    desc = ", ".join(f"({lo:.4f},{hi:.4f})" for lo, hi in mask)
    if touch:
        bad.append((sid, L, touch))
    print(f"{sid:<30} {L:>7.1f} {desc:<44} {str(bool(touch)):>9}")

print()
print(f"sidewalks total                                   : {tot}")
print(f"sidewalks with ANY carriageway overlap            : "
      f"{sum(1 for sid,_ in items if e._sidewalk_road_mask(sid, allow_crossings=False))}")
print(f"sidewalks whose overlap runs to a polyline TERMINUS: {len(bad)}   <-- inescapable end")
for sid, L, touch in bad:
    m = [(round(lo,4), round(hi,4)) for lo, hi in touch]
    print(f"   {sid:<30} len={L:.1f} m  stretches {m}  "
          f"({[round((hi-lo)*L,1) for lo,hi in touch]} m of road)")
