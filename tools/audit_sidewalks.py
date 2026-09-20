"""Blocker 1 audit: every sidewalk, its carriageway overlap, its true
pedestrian boundary, the nearest valid kerb, and the crossings it serves.

The question this answers, per sidewalk, is the one that matters for
pedestrian safety: is either polyline TERMINUS inside a carriageway? A
terminus inside the road is a dead end into live traffic -- a pedestrian
walking to it has not reached a kerb, and nothing further along the
polyline can carry it back out.
"""
import sys, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import (RoadNetwork, polyline_length,
                              polyline_point_at_fraction)
from src.simulation_engine import SimulationEngine

rn = RoadNetwork(); rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
e = SimulationEngine(rn)

sidewalks = rn.sidewalks
items = (sidewalks.items() if isinstance(sidewalks, dict)
         else [(s['id'], s) for s in sidewalks])

def lane_hit(point):
    """Nearest lane centreline to `point`: (road_id, lane_id, dist, half_width)."""
    best = None
    for road in rn.roads:
        for lane in getattr(road, 'lanes', []):
            cl = lane.centerline or [road.start, road.end]
            if not cl or len(cl) < 2:
                continue
            from src.road_network import closest_point_on_polyline
            _t, dist, _pt = closest_point_on_polyline(cl, point)
            hw = getattr(lane, 'width', 3.5) / 2.0
            if best is None or dist < best[2]:
                best = (road.id, lane.id, dist, hw)
    return best

terminus_defects = []
interior_overlaps = []
rows = []

for sid, sw in items:
    geom = sw.get('geometry') or []
    L = polyline_length(geom) if len(geom) >= 2 else 0.0
    mask = e._sidewalk_road_mask(sid, allow_crossings=False)
    crossings = rn.sidewalk_crosswalks.get(sid, [])

    ends = {}
    for label, t in (('t=0', 0.0), ('t=1', 1.0)):
        pt = polyline_point_at_fraction(geom, t) if len(geom) >= 2 else None
        inside = e._sidewalk_point_in_road(sid, t)
        hit = lane_hit(pt) if pt else None
        ends[label] = (pt, inside, hit)

    for lo, hi in mask:
        touches_0 = lo <= 1e-9
        touches_1 = hi >= 1.0 - 1e-9
        if touches_0 or touches_1:
            label = 't=0' if touches_0 else 't=1'
            pt, inside, hit = ends[label]
            # First point along the polyline, walking inward, that is NOT
            # carriageway -- the true pedestrian boundary / nearest kerb.
            kerb_t = hi if touches_0 else lo
            kerb_pt = polyline_point_at_fraction(geom, kerb_t)
            terminus_defects.append({
                'sidewalk': sid, 'end': label, 'stretch': (lo, hi),
                'metres': (hi - lo) * L, 'point': pt, 'lane': hit,
                'kerb_t': kerb_t, 'kerb_point': kerb_pt, 'length': L,
            })
        else:
            interior_overlaps.append((sid, lo, hi, (hi - lo) * L))

    rows.append((sid, L, mask, crossings, ends))

print("=" * 100)
print("PER-SIDEWALK AUDIT")
print("=" * 100)
for sid, L, mask, crossings, ends in rows:
    print(f"\n{sid}   length={L:.1f} m")
    print(f"   road-overlap regions (t) : "
          f"{[(round(a,4), round(b,4)) for a, b in mask] or 'none'}")
    print(f"   connected crosswalks     : "
          f"{[c[0] for c in crossings] or 'none'}")
    for label in ('t=0', 't=1'):
        pt, inside, hit = ends[label]
        flag = 'IN CARRIAGEWAY' if inside else 'ok (footway)'
        extra = ''
        if hit:
            extra = f"  nearest lane {hit[1]} d={hit[2]:.2f}m (half-width {hit[3]:.2f})"
        print(f"   endpoint {label} {str([round(v,2) for v in pt]):<20} {flag}{extra}")

print()
print("=" * 100)
print(f"TERMINUS-IN-CARRIAGEWAY DEFECTS: {len(terminus_defects)} "
      f"across {len({d['sidewalk'] for d in terminus_defects})} sidewalks "
      f"(of {len(rows)})")
print("=" * 100)
for d in terminus_defects:
    lane = d['lane']
    print(f"{d['sidewalk']:<30} {d['end']}  {d['metres']:5.1f} m of road   "
          f"in {lane[1] if lane else '?':<18} "
          f"-> true kerb at t={d['kerb_t']:.4f} "
          f"{[round(v,2) for v in d['kerb_point']]}")

print()
print(f"INTERIOR overlaps (footway crossing a side street mid-polyline): "
      f"{len(interior_overlaps)}")
long_interior = [o for o in interior_overlaps if o[3] > 20.0]
print(f"   of which longer than 20 m (parallel drift, not a crossing): "
      f"{len(long_interior)}")
for sid, lo, hi, m in long_interior:
    print(f"   {sid:<30} t=({lo:.4f},{hi:.4f})  {m:.1f} m")
