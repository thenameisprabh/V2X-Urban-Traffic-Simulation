"""
Tracked objects -> the authoritative map.

Uses the running RoadNetwork (loaded from data/maps/keskustori.json) and
its own geometry helpers -- lane centrelines, `lane_frame_t`, the
precomputed stop lines (`lane_stops`), crossing segments
(`crosswalk_geometry`), approach groups -- so there is exactly one map.

Everything here is computed from a TRACK (a perceived position, velocity
and heading), never from engine vehicle objects. What cannot be observed
from outside a vehicle -- its intended movement at the next junction --
is reported as None here; it becomes known only when the vehicle says so
over V2X (src/ai/context_builder, Phase 2C).
"""

import math

from src.road_network import closest_point_on_polyline
from src.simulation_engine import INTERSECTION_ZONE_RADIUS_M

# A vehicle this far off a lane centre (beyond half the lane width) is not
# on that lane. Covers detection bias from partial views (p95 ~1.7 m).
LANE_LATERAL_MARGIN_M = 1.5
# Bearing agreement required to put a MOVING vehicle on a lane.
LANE_HEADING_TOLERANCE_RAD = math.radians(60.0)
SIDEWALK_MARGIN_M = 1.0
CROSSING_CORRIDOR_HALF_WIDTH_M = 2.0
QUEUE_SPEED_MPS = 1.0
QUEUE_MAX_GAP_M = 12.0
QUEUE_REACH_M = 120.0


def _angle_diff(a, b):
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


class MapAssociator:

    def __init__(self, road_network):
        self.rn = road_network
        self.lanes = []
        for road in road_network.roads:
            length = road_network.get_road_length(road)
            for lane in getattr(road, "lanes", []):
                line = lane.centerline if (lane.centerline and
                                           len(lane.centerline) >= 2) \
                    else [road.start, road.end]
                try:
                    bearing = math.radians(road_network.lane_travel_bearing(lane))
                except Exception:
                    bearing = None
                self.lanes.append({
                    "lane": lane, "road": road, "line": line,
                    "bearing": bearing, "length": length,
                    "half_width": float(getattr(lane, "width", 3.5)) / 2.0,
                    "direction": getattr(lane, "direction", None),
                })
        self.sidewalks = [(sw["id"], sw["geometry"], float(sw.get("width", 2.0)))
                          for sw in getattr(road_network, "sidewalks", [])
                          if sw.get("geometry")]
        self.crossings = {cid: g for cid, g in
                          getattr(road_network, "crosswalk_geometry", {}).items()
                          if g.get("a") and g.get("b")}
        self.intersections = [(ix.id, ix.position) for ix in
                              road_network.intersections
                              if getattr(ix, "position", None)]

    # ── shared ──────────────────────────────────────────────────────────
    def nearest_intersection(self, x, z):
        best = (None, float("inf"))
        for iid, pos in self.intersections:
            d = math.hypot(pos[0] - x, pos[1] - z)
            if d < best[1]:
                best = (iid, d)
        return best

    # ── vehicles ────────────────────────────────────────────────────────
    def associate_vehicle(self, x, z, heading=None, moving=False):
        candidates = []
        for entry in self.lanes:
            _t, dist, _pt = closest_point_on_polyline(entry["line"], (x, z))
            if dist > entry["half_width"] + LANE_LATERAL_MARGIN_M:
                continue
            if moving and heading is not None and entry["bearing"] is not None:
                if _angle_diff(heading, entry["bearing"]) > LANE_HEADING_TOLERANCE_RAD:
                    continue
            candidates.append((dist, entry))
        iid, idist = self.nearest_intersection(x, z)
        result = {
            "lane_id": None, "road_id": None, "lane_direction": None,
            "lateral_offset_m": None, "lane_ambiguous": False,
            "distance_along_lane_m": None,
            "next_stop_intersection_id": None,
            "distance_to_stop_line_m": None, "approach_group": None,
            "nearest_intersection_id": iid,
            "distance_to_intersection_m": round(idist, 2),
            "in_intersection": idist <= INTERSECTION_ZONE_RADIUS_M,
            "intended_movement": None,
            "intended_movement_source": "not observable by LiDAR",
        }
        if not candidates:
            return result
        candidates.sort(key=lambda c: c[0])
        dist, entry = candidates[0]
        lane, road = entry["lane"], entry["road"]
        result["lane_ambiguous"] = (len(candidates) > 1
                                    and candidates[1][0] - dist < 0.75
                                    and not moving)
        try:
            t = self.rn.lane_frame_t(lane, road, (x, z))
        except Exception:
            t = None
        result.update({
            "lane_id": lane.id, "road_id": road.id,
            "lane_direction": entry["direction"],
            "lateral_offset_m": round(dist, 2),
        })
        if t is not None:
            result["distance_along_lane_m"] = round(t * entry["length"], 2)
            stop = self.rn.get_upcoming_stop(lane.id, t)
            if stop is not None:
                sid, st = stop
                result["next_stop_intersection_id"] = sid
                result["distance_to_stop_line_m"] = round(
                    (st - t) * entry["length"], 2)
                try:
                    result["approach_group"] = self.rn.get_lane_group(lane.id, sid)
                except Exception:
                    pass
        return result

    # ── pedestrians ─────────────────────────────────────────────────────
    def associate_pedestrian(self, x, z, velocity=(0.0, 0.0)):
        result = {"sidewalk_id": None, "crosswalk_id": None,
                  "crossing_direction": None, "on_carriageway": False,
                  "distance_to_carriageway_m": None}
        best = (None, float("inf"))
        for sid, geom, width in self.sidewalks:
            _t, d, _p = closest_point_on_polyline(geom, (x, z))
            if d <= width / 2 + SIDEWALK_MARGIN_M and d < best[1]:
                best = (sid, d)
        result["sidewalk_id"] = best[0]
        for cid, g in self.crossings.items():
            ax, az = g["a"][0], g["a"][1]
            bx, bz = g["b"][0], g["b"][1]
            dx, dz = bx - ax, bz - az
            L2 = dx * dx + dz * dz
            if L2 <= 0:
                continue
            s = ((x - ax) * dx + (z - az) * dz) / L2
            if not -0.05 <= s <= 1.05:
                continue
            px, pz = ax + s * dx, az + s * dz
            if math.hypot(x - px, z - pz) > CROSSING_CORRIDOR_HALF_WIDTH_M:
                continue
            result["crosswalk_id"] = cid
            along = velocity[0] * dx + velocity[1] * dz
            if abs(along) > 0.2 * math.sqrt(L2):
                result["crossing_direction"] = "a_to_b" if along > 0 else "b_to_a"
            result["crossing_progress"] = round(max(0.0, min(1.0, s)), 3)
            break
        d_lane, _lane = self.rn.distance_to_nearest_lane((x, z))
        lane_half = 1.75
        result["distance_to_carriageway_m"] = round(max(0.0, d_lane - lane_half), 2)
        result["on_carriageway"] = d_lane <= lane_half
        return result

    # ── queues ──────────────────────────────────────────────────────────
    @staticmethod
    def queues(vehicle_tracks):
        """
        Standing queues per lane from associated VEHICLE tracks: slow
        (< QUEUE_SPEED_MPS) vehicles within QUEUE_REACH_M of a stop line,
        chained back from the line with gaps <= QUEUE_MAX_GAP_M.
        Returns {lane_id: {count, length_m, intersection_id, track_ids}}
        and sets association["queue_position"] on members.
        """
        by_lane = {}
        for t in vehicle_tracks:
            a = t.association or {}
            d = a.get("distance_to_stop_line_m")
            if (a.get("lane_id") and d is not None and 0 <= d <= QUEUE_REACH_M
                    and t.speed < QUEUE_SPEED_MPS):
                by_lane.setdefault(a["lane_id"], []).append((d, t))
        out = {}
        for lane_id, items in by_lane.items():
            items.sort(key=lambda it: it[0])
            chain = []
            last = 0.0
            for d, t in items:
                if d - last > QUEUE_MAX_GAP_M:
                    break
                chain.append((d, t))
                last = d
            if not chain:
                continue
            for pos, (_d, t) in enumerate(chain):
                t.association["queue_position"] = pos + 1
            out[lane_id] = {
                "count": len(chain),
                "length_m": round(chain[-1][0], 2),
                "intersection_id": chain[0][1].association.get(
                    "next_stop_intersection_id"),
                "track_ids": [t.track_id for _d, t in chain],
            }
        return out
