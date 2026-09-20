"""
Rework the pedestrian crossings in the authoritative map.

Two changes, both idempotent (the script rebuilds the crosswalk list from
the roads/intersections that are already in the map, so re-running it is
safe):

1. JUNCTION CROSSINGS ARE MOVED OFF THE JUNCTION CENTRE.
   Every junction crossing used to sit at exactly the intersection's own
   coordinate, so a pedestrian using it walked straight through the middle
   of the box while cars turned around them. Each crossing is now set back
   onto one approach arm of its junction, measured along the axis of the
   road it crosses - which is what puts the zebra on the approach, in
   front of the stop line, the way a real signalised junction is laid out.

2. MID-BLOCK CROSSINGS ARE ADDED ON THE LONG AVENUES.
   The map only had crossings at junctions, so a pedestrian walking a
   400 m block had nowhere to cross and simply walked the length of the
   street. Unsignalised mid-block crossings (no traffic_signal_id - the
   pedestrian pauses, looks, and steps out; vehicles yield through the
   existing _pedestrian_speed_factor path) give the sidewalk network real
   crossing opportunities away from the junctions.

Run:  python tools/update_map_crossings.py
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAP_PATH = ROOT / "data" / "maps" / "keskustori.json"

# How far (m) a junction crossing sits back from the junction centre, along
# the axis of the road it crosses. Comfortably outside the paved junction
# box (the widest crossing road here is 2 x 3.5 m of carriageway) and inside
# SIGNAL_APPROACH_DISTANCE_M (30 m), so a vehicle braking for the signal is
# already slowing before it reaches the zebra.
JUNCTION_CROSSING_SETBACK_M = 10.0

# Mid-block crossings, as (road_id, distance along that road's own
# geometry from its start). Chosen by hand to sit near the middle of each
# long block, clear of every junction on that street.
MIDBLOCK_CROSSINGS = [
    # Keskuskatu (north-south, z from -160 to 900; junctions at z=200/480/760)
    ("road_main_ns", 220.0),   # z ~=  60
    ("road_main_ew", 220.0),   # x ~=  60
    ("road_main_ns", 500.0),   # z ~= 340
    ("road_main_ew", 490.0),   # x ~= 330
    ("road_main_ns", 780.0),   # z ~= 620
    ("road_main_ew", 770.0),   # x ~= 610
    # Aleksanterinkatu (east-west, x 30..470; junctions at x=30/200/330/470)
    ("road_aleksanterinkatu", 235.0),   # x ~= 265
    ("road_aleksanterinkatu", 370.0),   # x ~= 400
    # Hallituskatu (north-south, z 600..40; junctions at z=600/480/340/200/40)
    ("road_hallituskatu", 190.0),   # z ~= 410
    ("road_hallituskatu", 330.0),   # z ~= 270
    # Two local streets whose only junctions are at their own endpoints, so
    # their sidewalks had no crossing at all and a pedestrian on one could
    # only ever walk its length.
    ("road_yliopistonkatu", 86.0),
    ("road_etelakaari", 165.0),
]


def unit_tangent(geom):
    dx = geom[-1][0] - geom[0][0]
    dz = geom[-1][1] - geom[0][1]
    length = math.hypot(dx, dz)
    return (dx / length, dz / length)


def point_at(geom, s):
    acc = 0.0
    for i in range(len(geom) - 1):
        a, b = geom[i], geom[i + 1]
        seg = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg <= 0:
            continue
        if acc + seg >= s:
            t = (s - acc) / seg
            return [round(a[0] + (b[0] - a[0]) * t, 2),
                    round(a[1] + (b[1] - a[1]) * t, 2)]
        acc += seg
    return [geom[-1][0], geom[-1][1]]


def orientation(geom):
    """'NS' if the road runs mostly north-south, else 'EW'.

    A crosswalk's `direction` names the orientation of the road it
    crosses - the same convention RoadNetwork._build_lane_crosswalks and
    crosswalk-renderer.js both use.
    """
    dx = abs(geom[-1][0] - geom[0][0])
    dz = abs(geom[-1][1] - geom[0][1])
    return "NS" if dz >= dx else "EW"


def main():
    data = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    roads = {r["id"]: r for r in data["roads"]}
    intersections = data["intersections"]

    # Which roads meet at each junction, so a junction crossing can be set
    # back along the axis of the road it actually crosses.
    def roads_at(pos, tol=3.0):
        """Roads passing within `tol` of `pos`, each with where along its
        own geometry (0..1) that closest approach happens."""
        hits = []
        for road in data["roads"]:
            geom = road["geometry"]
            for i in range(len(geom) - 1):
                a, b = geom[i], geom[i + 1]
                dx, dz = b[0] - a[0], b[1] - a[1]
                len_sq = dx * dx + dz * dz
                if len_sq <= 0:
                    continue
                t = ((pos[0] - a[0]) * dx + (pos[1] - a[1]) * dz) / len_sq
                t = max(0.0, min(1.0, t))
                d = math.hypot(pos[0] - (a[0] + dx * t), pos[1] - (a[1] + dz * t))
                if d <= tol:
                    hits.append((road, t))
                    break
        return hits

    crosswalks = []

    # -- 1. Junction crossings, set back onto one approach arm ------------
    for ix in intersections:
        pos = ix["position"]
        here = roads_at(pos)
        for direction in ("NS", "EW"):
            match = next(((r, t) for r, t in here
                          if orientation(r["geometry"]) == direction), None)
            if match is None:
                continue
            crossed, junction_t = match
            tx, tz = unit_tangent(crossed["geometry"])
            # Set back along the crossed road's own axis so the zebra lands
            # on an approach arm rather than in the middle of the junction
            # box. Step toward whichever end of the road is FURTHER away:
            # at a T-junction sitting on a road's own endpoint, stepping the
            # other way would put the crossing past the end of the street
            # it is supposed to cross.
            sign = 1.0 if junction_t < 0.5 else -1.0
            cx = round(pos[0] + sign * tx * JUNCTION_CROSSING_SETBACK_M, 2)
            cz = round(pos[1] + sign * tz * JUNCTION_CROSSING_SETBACK_M, 2)
            crosswalks.append({
                "id": f"crosswalk_{ix['id'].replace('intersection_', '')}_{direction.lower()}",
                "pos": [cx, cz],
                "traffic_signal_id": ix.get("traffic_signal_id"),
                "direction": direction,
                "road_id": crossed["id"],
                "kind": "junction",
            })

    # -- 2. Mid-block crossings on the long avenues -----------------------
    seq = 0
    for road_id, s in MIDBLOCK_CROSSINGS:
        road = roads[road_id]
        pos = point_at(road["geometry"], s)
        crosswalks.append({
            "id": f"crosswalk_midblock_{seq:02d}",
            "pos": pos,
            "traffic_signal_id": None,
            "direction": orientation(road["geometry"]),
            "road_id": road_id,
            "kind": "midblock",
        })
        seq += 1

    data["crosswalks"] = crosswalks
    data["metadata"]["description"] = (
        "Keskustori downtown: 1 market square junction, 17 secondary/T junctions, "
        "radiating arterials and local streets. Pedestrian crossings sit on the "
        "junction approach arms, with unsignalised mid-block crossings on the "
        "long avenues."
    )

    MAP_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    junction = sum(1 for c in crosswalks if c["kind"] == "junction")
    midblock = sum(1 for c in crosswalks if c["kind"] == "midblock")
    print(f"crosswalks: {len(crosswalks)} ({junction} junction, {midblock} mid-block)")


if __name__ == "__main__":
    main()
