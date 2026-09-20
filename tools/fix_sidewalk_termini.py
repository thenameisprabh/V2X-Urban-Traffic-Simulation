"""Repair the authoritative map: no sidewalk polyline may END inside a
carriageway.

Blocker 1. A footway drawn so that its terminus lies in a live traffic
lane is simply wrong data -- a pedestrian walking to that terminus has not
arrived at a kerb, it has arrived in the road, and there is nothing
further along the polyline to carry it back out. The correct chain is

    SIDEWALK -> pedestrian boundary (kerb) -> crosswalk -> road crossing

not

    SIDEWALK -> road interior -> clamp at the endpoint.

This trims each offending end back to the first point along the polyline
that is genuinely footway, plus KERB_CLEARANCE_M. It rewrites
data/maps/keskustori.json in place -- the map stays the single authority
for geometry; no correction/overlay map is introduced.

Idempotent: re-running it on a repaired map finds nothing to do.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import (RoadNetwork, polyline_length,      # noqa: E402
                              polyline_point_at_fraction)
from src.simulation_engine import SimulationEngine               # noqa: E402

MAP_PATH = ROOT / "data" / "maps" / "keskustori.json"

# Extra setback (m) placed beyond the last sampled point that is still
# inside the lane corridor. The corridor test already carries
# PEDESTRIAN_SPAWN_LANE_CLEARANCE_M (1.0 m) beyond the lane's own
# half-width, so the trimmed terminus ends up ~2 m clear of the running
# surface -- a kerb setback, not a hairline.
KERB_CLEARANCE_M = 1.0

# A carriageway stretch that stops this close to the terminus leaves only
# a stranded sliver of footway beyond it: a pocket a pedestrian can walk
# into and be pinned in, with the road on one side and the end of the
# polyline on the other. Treated exactly like a terminus stretch.
TERMINUS_POCKET_M = 3.0


def cut_polyline(points, t_lo, t_hi):
    """The sub-polyline between fractions t_lo and t_hi (by arc length)."""
    total = polyline_length(points)
    if total <= 0:
        return [list(p) for p in points]
    lo_pt = polyline_point_at_fraction(points, t_lo)
    hi_pt = polyline_point_at_fraction(points, t_hi)

    out = [list(lo_pt)]
    walked = 0.0
    for a, b in zip(points, points[1:]):
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg <= 0:
            continue
        # keep interior vertices strictly inside (t_lo, t_hi)
        frac_end = (walked + seg) / total
        if t_lo < frac_end < t_hi:
            out.append([b[0], b[1]])
        walked += seg
    out.append(list(hi_pt))

    # drop duplicates introduced by the cut
    cleaned = [out[0]]
    for p in out[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append(p)
    return cleaned if len(cleaned) >= 2 else [list(lo_pt), list(hi_pt)]


def main():
    data = json.loads(MAP_PATH.read_text(encoding="utf-8"))

    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)

    changes = []
    for sw in data["sidewalks"]:
        sid = sw["id"]
        geom = sw.get("geometry") or []
        if len(geom) < 2:
            continue
        total = polyline_length(geom)
        if total <= 0:
            continue
        mask = engine._sidewalk_road_mask(sid, allow_crossings=False)
        if not mask:
            continue

        pocket_t = TERMINUS_POCKET_M / total
        clear_t = KERB_CLEARANCE_M / total

        new_lo, new_hi = 0.0, 1.0
        trimmed = []
        for lo, hi in mask:
            if lo <= pocket_t:                      # runs to (or pockets) t=0
                new_lo = max(new_lo, min(hi + clear_t, 1.0))
                trimmed.append(("t=0", lo, hi))
            if hi >= 1.0 - pocket_t:                # runs to (or pockets) t=1
                new_hi = min(new_hi, max(lo - clear_t, 0.0))
                trimmed.append(("t=1", lo, hi))

        if not trimmed or new_lo >= new_hi:
            if trimmed and new_lo >= new_hi:
                print(f"!! {sid}: trimming both ends would leave nothing "
                      f"({new_lo:.4f} >= {new_hi:.4f}) -- left untouched")
            continue

        new_geom = cut_polyline(geom, new_lo, new_hi)
        new_len = polyline_length(new_geom)
        changes.append((sid, total, new_len, trimmed,
                        [list(geom[0]), list(geom[-1])],
                        [list(new_geom[0]), list(new_geom[-1])]))
        sw["geometry"] = [[round(p[0], 3), round(p[1], 3)] for p in new_geom]

    if not changes:
        print("nothing to repair -- every sidewalk terminus is already footway")
        return

    print(f"{'sidewalk':<30} {'len m':>13}  ends trimmed")
    print("-" * 96)
    for sid, old_len, new_len, trimmed, old_ends, new_ends in changes:
        ends = ",".join(sorted({t[0] for t in trimmed}))
        print(f"{sid:<30} {old_len:6.1f}->{new_len:6.1f}  {ends}")
        print(f"{'':<30}   {[round(v,2) for v in old_ends[0]]} -> "
              f"{[round(v,2) for v in new_ends[0]]}   |   "
              f"{[round(v,2) for v in old_ends[1]]} -> "
              f"{[round(v,2) for v in new_ends[1]]}")

    MAP_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nrewrote {MAP_PATH} ({len(changes)} sidewalks trimmed)")


if __name__ == "__main__":
    main()
