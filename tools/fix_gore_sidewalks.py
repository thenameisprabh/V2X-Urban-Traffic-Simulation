"""Repair the authoritative map: inner sidewalks of an acute gore end at the
gore nose instead of running through the neighbouring carriageway.

Kauppakatu, Yliopistonkatu and Eteläkaari form a long thin triangle whose
two base corners meet at ~9-10 degrees. Each street's inner sidewalk was
drawn as a full-length offset of its own centreline, so near an acute
corner it runs straight through the OTHER street's lane corridor for
~62-65 m before the two roads have diverged far enough to leave room for
a footway. That is not a crossing (a transversal is a few metres, and
crosses a road at a steep angle) -- it is pavement drawn over asphalt.

In the real layout the inner footway only exists where the traffic
island between the two diverging carriageways is wide enough: it starts
at the gore NOSE, the point where the two inner sidewalks meet. That
point is one sidewalk offset (6.5 m) from BOTH centrelines, so it is
clear of both lane corridors. This tool finds, for every sidewalk with a
long parallel overlap at one end, the other sidewalk whose line meets it
there, and moves both termini to that shared vertex. The island's inner
footway becomes a closed loop connected to the outer network by its own
crossings; the junction crossings re-attach (by the loader's usual
geometric matching) to the continuous outer kerbs.

Rewrites data/maps/keskustori.json in place. Idempotent.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork, polyline_length       # noqa: E402
from src.simulation_engine import SimulationEngine               # noqa: E402

MAP_PATH = ROOT / "data" / "maps" / "keskustori.json"

# An in-road stretch longer than this is parallel drift, not a transversal.
DRIFT_MIN_M = 20.0

# How far inside a drift stretch's island-side boundary the nose may lie.
NOSE_SEARCH_M = 15.0


def line_intersection(a0, a1, b0, b1):
    """Intersection of the infinite lines a0-a1 and b0-b1, and its fraction
    along each segment; None when (near) parallel."""
    ax, az = a1[0] - a0[0], a1[1] - a0[1]
    bx, bz = b1[0] - b0[0], b1[1] - b0[1]
    den = ax * bz - az * bx
    if abs(den) < 1e-9:
        return None
    ta = ((b0[0] - a0[0]) * bz - (b0[1] - a0[1]) * bx) / den
    tb = ((b0[0] - a0[0]) * az - (b0[1] - a0[1]) * ax) / den
    return [a0[0] + ta * ax, a0[1] + ta * az], ta, tb


def _island_side(t, end, lo, hi, total):
    """Is fraction `t` on the island side of drift stretch (lo, hi) that
    isolates terminus `end`, within NOSE_SEARCH_M of its boundary?"""
    if end == 0:
        return 0.0 <= (t - hi) * total <= NOSE_SEARCH_M
    return 0.0 <= (lo - t) * total <= NOSE_SEARCH_M


def main():
    data = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)
    by_id = {sw["id"]: sw for sw in data["sidewalks"]}

    # (sidewalk, end) -> drift stretch (lo, hi) that isolates that end.
    drifts = {}
    for sid, sw in by_id.items():
        geom = sw["geometry"]
        if len(geom) != 2:
            continue
        total = polyline_length(geom)
        for lo, hi in engine._sidewalk_road_mask(sid, allow_crossings=False):
            if (hi - lo) * total < DRIFT_MIN_M:
                continue
            end = 0 if lo < 1.0 - hi else 1
            drifts[(sid, end)] = (lo, hi)

    new_ends = {}
    for (sid, end), (lo, hi) in drifts.items():
        g = by_id[sid]["geometry"]
        for (oid, oend), (olo, ohi) in drifts.items():
            if oid == sid:
                continue
            og = by_id[oid]["geometry"]
            hit = line_intersection(g[0], g[1], og[0], og[1])
            if hit is None:
                continue
            pt, ta, tb = hit
            # The nose lies just on the ISLAND side of both drift stretches:
            # past it a sidewalk is between the other sidewalk and that
            # sidewalk's own road -- still outside the lane corridor for a
            # few metres, but in the other street's verge, not the island.
            if _island_side(ta, end, lo, hi, polyline_length(g)) and \
               _island_side(tb, oend, olo, ohi, polyline_length(og)):
                new_ends[(sid, end)] = pt

    if not new_ends:
        print("nothing to repair -- no gore drift stretches found")
        return

    for (sid, end), pt in sorted(new_ends.items()):
        g = by_id[sid]["geometry"]
        old = list(g[end])
        g[end] = [round(pt[0], 3), round(pt[1], 3)]
        print(f"{sid:<28} end t={end}: {old} -> {g[end]}  "
              f"(length now {polyline_length(g):.1f} m)")

    unmatched = set(drifts) - set(new_ends)
    for key in sorted(unmatched):
        print(f"!! {key[0]} t={key[1]}: drift stretch without a gore partner -- untouched")

    MAP_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    print(f"\nrewrote {MAP_PATH} ({len(new_ends)} sidewalk termini moved to gore noses)")


if __name__ == "__main__":
    main()
