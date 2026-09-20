"""
Section 1 -- map geometry verification, read out of the LOADED RUNTIME
network (RoadNetwork.lane_stops after load_from_json), not out of the JSON
or the source constants.

For every signalized approach: where the stop line actually sits, how far
that is from the junction centre in metres, and whether it falls inside
the engine's conflict box (INTERSECTION_ZONE_RADIUS_M).
"""
import sys, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.road_network import RoadNetwork, JUNCTION_STOP_LINE_SETBACK_M
from src.simulation_engine import INTERSECTION_ZONE_RADIUS_M

rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data" / "maps" / "keskustori.json"))

ints = rn.intersections
if isinstance(ints, dict):
    ints = list(ints.values())

rows = []
for inter in ints:
    sid = getattr(inter, "traffic_signal_id", None)
    for lane_id in getattr(inter, "incoming_lanes", []):
        lane = rn.get_lane(lane_id)
        if lane is None:
            continue
        road = rn.get_road(lane.road_id)
        if road is None:
            continue
        stops = rn.lane_stops.get(lane_id, [])
        entry = next((s for s in stops if s[0] == inter.id), None)
        if entry is None:
            continue
        t = entry[1]
        L = rn.get_road_length(road)
        # world position of the stop line, in the LANE's own travel frame
        jt = rn.lane_frame_t(lane, road, inter.position)
        pos = rn.position_on_lane(lane_id, t) if hasattr(rn, "position_on_lane") else None
        if pos is None:
            # fall back: convert lane-frame t to shared road t, interpolate
            shared = (1.0 - t) if getattr(lane, "direction", None) == "backward" else t
            a, b = road.start, road.end
            pos = (a[0] + (b[0] - a[0]) * shared, a[1] + (b[1] - a[1]) * shared)
        d = math.hypot(pos[0] - inter.position[0], pos[1] - inter.position[1])
        # is this stop actually reachable/live, i.e. not clamped to 0 behind
        # a vehicle that already left the box?
        live = t > 1e-9
        rows.append(dict(inter=inter.id, lane=lane_id, road=lane.road_id,
                         t=t, junction_t=jt, road_len=L, dist=d,
                         inside_box=d < INTERSECTION_ZONE_RADIUS_M,
                         has_crossing=bool(rn.lane_crosswalks.get(lane_id)),
                         live=live, signal=sid))

live = [r for r in rows if r["live"]]
print(f"intersections loaded          : {len(ints)}")
print(f"signalized                    : {sum(1 for i in ints if getattr(i,'traffic_signal_id',None))}")
print(f"approach entries in lane_stops: {len(rows)}")
print(f"LIVE approaches (t > 0)       : {len(live)}")
print(f"inert (clamped to t == 0)     : {len(rows) - len(live)}")
print(f"JUNCTION_STOP_LINE_SETBACK_M  : {JUNCTION_STOP_LINE_SETBACK_M}")
print(f"INTERSECTION_ZONE_RADIUS_M    : {INTERSECTION_ZONE_RADIUS_M}")
print()
hdr = (f"{'intersection':<20} {'lane':<16} {'road':<18} {'stop_t':>7} "
       f"{'junc_t':>7} {'dist_m':>7} {'inbox':>6} {'xwalk':>6} {'live':>5}")
print(hdr); print("-" * len(hdr))
for r in sorted(rows, key=lambda r: (r["inter"], r["lane"])):
    print(f"{r['inter']:<20} {r['lane']:<16} {r['road']:<18} {r['t']:>7.4f} "
          f"{r['junction_t']:>7.4f} {r['dist']:>7.2f} "
          f"{str(r['inside_box']):>6} {str(r['has_crossing']):>6} {str(r['live']):>5}")

print()
bad = [r for r in live if r["inside_box"]]
print(f"LIVE approaches with stop line INSIDE the conflict box: {len(bad)}")
for r in bad:
    print(f"   !! {r['inter']} {r['lane']} dist={r['dist']:.2f} m")
short = [r for r in live if r["dist"] < JUNCTION_STOP_LINE_SETBACK_M - 0.01
         and not r["has_crossing"]]
print(f"LIVE non-crosswalk approaches set back less than {JUNCTION_STOP_LINE_SETBACK_M} m: {len(short)}")
for r in short:
    print(f"   !! {r['inter']} {r['lane']} dist={r['dist']:.2f} m")
print()
print("--- named checks ---")
for lane_id, inter_id in [("lane_satama_2", "intersection_mid_n"),
                          ("lane_puisto_2", "intersection_mid_n")]:
    m = [r for r in rows if r["lane"] == lane_id and r["inter"] == inter_id]
    if not m:
        print(f"{lane_id} @ {inter_id}: NO SUCH APPROACH")
    for r in m:
        print(f"{lane_id} @ {inter_id}: stop_t={r['t']:.4f} junction_t={r['junction_t']:.4f} "
              f"road_len={r['road_len']:.1f} dist={r['dist']:.2f} m "
              f"inside_box={r['inside_box']} crosswalk={r['has_crossing']}")
