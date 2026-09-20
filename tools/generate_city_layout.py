"""
Generate the visual city layout (buildings / trees / parks / urban details)
for the Keskustori map.

This is an OFFLINE tool. It reads the authoritative simulation map
(data/maps/keskustori.json) and writes the frontend's visual-only
supplement files. It never invents roads: every building is placed
relative to a real street in the authoritative map, on the far side of
that street's real sidewalk, so the rendered city and the simulated
network can never drift apart.

Layout model - Nordic perimeter block ("umpikortteli"):

    street centreline
      |  lanes           (from the map's own lane widths)
      |  sidewalk        (from the map's own sidewalk offset)
      |  verge / trees
      |  BUILDING FRONT  <- continuous street wall, occasional gaps
      |  building depth
      |  courtyard       (deliberately left empty)

Run:  python tools/generate_city_layout.py
"""

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAP_PATH = ROOT / "data" / "maps" / "keskustori.json"
OUT_DIR = ROOT / "static" / "data" / "static"

SEED = 20240517
CITY_CENTRE = (200.0, 200.0)

# -- Street-wall geometry (metres) ------------------------------------------
# Front setback measured from the road CENTRELINE, so it already contains
# the carriageway, the sidewalk and a planting verge.
SETBACK_BY_CLASS = {
    "major":     15.0,   # 50 km/h arterials (Keskuskatu, Satakunnankatu)
    "collector": 13.0,   # 40 km/h (Aleksanterinkatu, Hallituskatu)
    "local":     11.0,   # 30 km/h side streets
}
FRONTAGE_RANGE = (14.0, 32.0)     # along-street width of one building
DEPTH_RANGE_CORE = (16.0, 26.0)   # block-face depth in the dense core
DEPTH_RANGE_EDGE = (12.0, 20.0)
GAP_RANGE = (2.0, 9.0)            # gap between neighbouring buildings
JUNCTION_CLEAR_M = 20.0           # keep building corners out of junctions
END_MARGIN_M = 12.0               # do not build past the end of a street

# -- Height model ----------------------------------------------------------
CORE_RADIUS_M = 220.0
LEVELS_CORE = (4, 7)
LEVELS_MID = (3, 5)
LEVELS_EDGE = (2, 4)
METRES_PER_LEVEL = 3.4

# -- Trees -----------------------------------------------------------------
TREE_SPACING_M = 15.0
TREE_OFFSET_FROM_CENTRELINE = {"major": 10.5, "collector": 9.5, "local": 8.5}
TREE_RADIUS_RANGE = (2.0, 3.4)
TREE_STREET_CLASSES = ("major", "collector")   # avenues only, not every alley


def road_class(road):
    sl = road.get("speed_limit", 30)
    if sl >= 50:
        return "major"
    if sl >= 40:
        return "collector"
    return "local"


def seg_len(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


def polyline_length(pts):
    return sum(seg_len(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def point_at(pts, s):
    """World point and unit tangent at arc-length s along a polyline."""
    acc = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        length = seg_len(a, b)
        if length <= 0:
            continue
        if acc + length >= s or i == len(pts) - 2:
            t = max(0.0, min(1.0, (s - acc) / length))
            return (
                (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t),
                ((b[0] - a[0]) / length, (b[1] - a[1]) / length),
            )
        acc += length
    a = pts[-1]
    return ((a[0], a[1]), (1.0, 0.0))


def dist_point_seg(p, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    len_sq = dx * dx + dz * dz
    if len_sq <= 0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / len_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(p[0] - (a[0] + dx * t), p[1] - (a[1] + dz * t))


def dist_to_any_road(p, roads):
    return min(
        dist_point_seg(p, r["geometry"][i], r["geometry"][i + 1])
        for r in roads
        for i in range(len(r["geometry"]) - 1)
    )


def rect_polygon(centre, tangent, frontage, depth, side_sign, setback):
    """
    Rectangle squared to the street: `frontage` along it, `depth` away from
    it, front face `setback` metres off the centreline on the given side.
    """
    tx, tz = tangent
    nx, nz = -tz * side_sign, tx * side_sign      # unit normal, chosen side
    front = (centre[0] + nx * setback, centre[1] + nz * setback)
    back = (front[0] + nx * depth, front[1] + nz * depth)
    half = frontage / 2.0
    return [
        [round(front[0] - tx * half, 2), round(front[1] - tz * half, 2)],
        [round(front[0] + tx * half, 2), round(front[1] + tz * half, 2)],
        [round(back[0] + tx * half, 2), round(back[1] + tz * half, 2)],
        [round(back[0] - tx * half, 2), round(back[1] - tz * half, 2)],
    ]


def poly_centroid(poly):
    return (
        sum(p[0] for p in poly) / len(poly),
        sum(p[1] for p in poly) / len(poly),
    )


def polys_overlap(poly_a, poly_b):
    """Separating-axis test for two convex quads."""
    for poly in (poly_a, poly_b):
        n = len(poly)
        for i in range(n):
            p1, p2 = poly[i], poly[(i + 1) % n]
            ax, az = -(p2[1] - p1[1]), (p2[0] - p1[0])
            length = math.hypot(ax, az)
            if length <= 0:
                continue
            ax, az = ax / length, az / length
            a_min = min(ax * p[0] + az * p[1] for p in poly_a)
            a_max = max(ax * p[0] + az * p[1] for p in poly_a)
            b_min = min(ax * p[0] + az * p[1] for p in poly_b)
            b_max = max(ax * p[0] + az * p[1] for p in poly_b)
            if a_max < b_min - 0.5 or b_max < a_min - 0.5:
                return False
    return True


def dist_from_centre(p):
    return math.hypot(p[0] - CITY_CENTRE[0], p[1] - CITY_CENTRE[1])


def pick_levels(p):
    d = dist_from_centre(p)
    if d < CORE_RADIUS_M:
        lo, hi = LEVELS_CORE
    elif d < CORE_RADIUS_M * 2:
        lo, hi = LEVELS_MID
    else:
        lo, hi = LEVELS_EDGE
    return random.randint(lo, hi)


def pick_type(p, levels):
    d = dist_from_centre(p)
    if d < 90 and levels >= 5:
        return "civic"
    if d < CORE_RADIUS_M:
        return "commercial" if random.random() < 0.72 else "residential"
    if d < CORE_RADIUS_M * 2:
        return "commercial" if random.random() < 0.38 else "residential"
    return "residential" if random.random() < 0.82 else "industrial"


# -- Reserved areas: plazas / parks keep the street wall open ---------------
RESERVED = [
    # (name, centre, half_x, half_z)
    ("kauppatori", (262.0, 262.0), 46.0, 46.0),    # market square NE of the crossing
    ("kirkkopuisto", (118.0, 470.0), 52.0, 44.0),  # church park
    ("rantapuisto", (640.0, 470.0), 70.0, 50.0),   # riverside park
    ("asemapuisto", (250.0, -60.0), 55.0, 40.0),   # station green
]


def in_reserved(p, pad=0.0):
    for _name, c, half_x, half_z in RESERVED:
        if abs(p[0] - c[0]) < half_x + pad and abs(p[1] - c[1]) < half_z + pad:
            return True
    return False


def generate():
    random.seed(SEED)
    data = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    roads = data["roads"]
    junctions = [tuple(i["position"]) for i in data["intersections"]]

    buildings = []
    placed = []
    bid = 0

    # Longest streets first so the main avenues get the best frontages and
    # side streets fill in around them.
    for road in sorted(roads, key=lambda r: -polyline_length(r["geometry"])):
        geom = [tuple(p) for p in road["geometry"]]
        klass = road_class(road)
        setback = SETBACK_BY_CLASS[klass]
        total = polyline_length(geom)

        for side in (-1, 1):
            s = END_MARGIN_M
            while s < total - END_MARGIN_M:
                frontage = random.uniform(*FRONTAGE_RANGE)
                centre, tangent = point_at(geom, s + frontage / 2)

                near_junction = any(
                    math.hypot(centre[0] - j[0], centre[1] - j[1])
                    < JUNCTION_CLEAR_M + frontage / 2
                    for j in junctions
                )

                poly = None
                if not near_junction:
                    d_core = dist_from_centre(centre)
                    depth = random.uniform(
                        *(DEPTH_RANGE_CORE if d_core < CORE_RADIUS_M * 1.5
                          else DEPTH_RANGE_EDGE)
                    )
                    poly = rect_polygon(centre, tangent, frontage, depth,
                                        side, setback)
                    cpt = poly_centroid(poly)

                    reject = in_reserved(cpt, pad=6.0)
                    # Never let a footprint sit on top of another street.
                    if not reject:
                        for corner in poly + [list(cpt)]:
                            if dist_to_any_road(corner, roads) < 9.5:
                                reject = True
                                break
                    if not reject:
                        for other in placed:
                            if abs(other[0][0] - cpt[0]) > 90:
                                continue
                            if polys_overlap(poly, other[1]):
                                reject = True
                                break
                    if reject:
                        poly = None

                if poly is not None:
                    cpt = poly_centroid(poly)
                    levels = pick_levels(cpt)
                    buildings.append({
                        "id": f"bldg_{bid:04d}",
                        "footprint": poly,
                        "levels": levels,
                        "heightM": round(levels * METRES_PER_LEVEL
                                         + random.uniform(-0.6, 1.2), 1),
                        "type": pick_type(cpt, levels),
                    })
                    placed.append((cpt, poly))
                    bid += 1

                s += frontage + random.uniform(*GAP_RANGE)

    # -- Trees: rows along the avenues, plus park clusters ------------------
    trees = []
    tid = 0
    for road in roads:
        klass = road_class(road)
        if klass not in TREE_STREET_CLASSES:
            continue
        geom = [tuple(p) for p in road["geometry"]]
        total = polyline_length(geom)
        off = TREE_OFFSET_FROM_CENTRELINE[klass]
        for side in (-1, 1):
            s = 18.0
            while s < total - 18.0:
                centre, tangent = point_at(geom, s)
                nx, nz = -tangent[1] * side, tangent[0] * side
                p = (centre[0] + nx * off, centre[1] + nz * off)
                near_junction = any(
                    math.hypot(p[0] - j[0], p[1] - j[1]) < 16.0 for j in junctions
                )
                if not near_junction:
                    trees.append({
                        "id": f"tree_{tid:04d}",
                        "pos": {"x": round(p[0], 2), "z": round(p[1], 2)},
                        "radiusM": round(random.uniform(*TREE_RADIUS_RANGE), 2),
                    })
                    tid += 1
                s += TREE_SPACING_M * random.uniform(0.85, 1.15)

    areas = []
    for name, c, half_x, half_z in RESERVED:
        if name == "kauppatori":
            continue   # paved market square, not green - see urban.json
        poly = [
            {"x": c[0] - half_x, "z": c[1] - half_z},
            {"x": c[0] + half_x, "z": c[1] - half_z},
            {"x": c[0] + half_x, "z": c[1] + half_z},
            {"x": c[0] - half_x, "z": c[1] + half_z},
        ]
        areas.append({"id": f"park_{name}", "type": "park", "geometry": poly})
        # Scatter canopy inside the park, away from its own edge.
        for _ in range(int(half_x * half_z / 220)):
            p = (
                random.uniform(c[0] - half_x + 6, c[0] + half_x - 6),
                random.uniform(c[1] - half_z + 6, c[1] + half_z - 6),
            )
            if dist_to_any_road(list(p), roads) < 12:
                continue
            trees.append({
                "id": f"tree_{tid:04d}",
                "pos": {"x": round(p[0], 2), "z": round(p[1], 2)},
                "radiusM": round(random.uniform(3.0, 5.0), 2),
            })
            tid += 1

    # -- Urban details: the market square, parking bays, bus stops ---------
    _name, pc, phx, phz = next(r for r in RESERVED if r[0] == "kauppatori")
    urban = {
        "plazas": [{
            "id": "plaza_kauppatori",
            "name": "Kauppatori",
            "geometry": [
                [pc[0] - phx, pc[1] - phz], [pc[0] + phx, pc[1] - phz],
                [pc[0] + phx, pc[1] + phz], [pc[0] - phx, pc[1] + phz],
            ],
        }],
        "parking": [],
        "bus_stops": [],
    }

    # Parking bays: a lay-by strip on the far side of a few local streets.
    parking_specs = [
        ("parking_torikatu", (330.0, 250.0), 46.0, 14.0),
        ("parking_hallitus", (505.0, 300.0), 16.0, 44.0),
        ("parking_asema", (140.0, 60.0), 40.0, 16.0),
        ("parking_pohjois", (250.0, 560.0), 42.0, 15.0),
    ]
    for pid, c, half_x, half_z in parking_specs:
        urban["parking"].append({
            "id": pid,
            "geometry": [
                [c[0] - half_x, c[1] - half_z], [c[0] + half_x, c[1] - half_z],
                [c[0] + half_x, c[1] + half_z], [c[0] - half_x, c[1] + half_z],
            ],
            "baysAlongX": half_x >= half_z,
        })

    # Bus stops sit on the sidewalk side of the two main avenues.
    bus_specs = [
        ("stop_keskuskatu_n", (208.5, 300.0), "NS", "Keskuskatu"),
        ("stop_keskuskatu_s", (191.5, 120.0), "NS", "Keskuskatu"),
        ("stop_satakunnan_e", (330.0, 208.5), "EW", "Satakunnankatu"),
        ("stop_satakunnan_w", (90.0, 191.5), "EW", "Satakunnankatu"),
        ("stop_aleksanterin", (250.0, 488.5), "EW", "Aleksanterinkatu"),
        ("stop_hallituskatu", (478.5, 300.0), "NS", "Hallituskatu"),
    ]
    for sid, pos, orient, name in bus_specs:
        urban["bus_stops"].append({
            "id": sid, "pos": {"x": pos[0], "z": pos[1]},
            "orientation": orient, "name": name,
        })

    (OUT_DIR / "buildings.json").write_text(
        json.dumps({"buildings": buildings}, indent=1), encoding="utf-8")
    (OUT_DIR / "vegetation.json").write_text(
        json.dumps({"areas": areas, "trees": trees}, indent=1), encoding="utf-8")
    (OUT_DIR / "urban.json").write_text(
        json.dumps(urban, indent=1), encoding="utf-8")

    print(f"buildings : {len(buildings)}")
    print(f"trees     : {len(trees)}")
    print(f"parks     : {len(areas)}")
    print(f"plazas    : {len(urban['plazas'])}, parking: {len(urban['parking'])}, "
          f"bus stops: {len(urban['bus_stops'])}")


if __name__ == "__main__":
    generate()
