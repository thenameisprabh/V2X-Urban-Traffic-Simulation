"""
Road network data structures and file loading.
Defines roads, lanes, intersections, and spawn points.
"""

import json
import math
from pathlib import Path

# Tolerance (m) for matching a crosswalk to the road it crosses / the
# sidewalks it connects, by perpendicular distance from the crosswalk's
# recorded position to that geometry's polyline. Wide enough to cover this
# map's widest road+shoulder+sidewalk offset, narrow enough that a
# same-orientation crosswalk/road pair on a *different* street two blocks
# away never matches.
CROSSWALK_ROAD_TOL_M     = 12.0
CROSSWALK_SIDEWALK_TOL_M = 20.0

# |cos| of the angle a candidate sidewalk's own run must hold with the road
# a crossing spans before that sidewalk is accepted as one of the crossing's
# two kerbs (see RoadNetwork._straddling_pair). 0.95 ~= within 18 degrees of
# parallel: enough to accept a kerb that bends slightly with its street,
# tight enough to reject a different street diverging from a shared junction.
CROSSWALK_SIDEWALK_ALIGN_MIN = 0.95

# How far back from a junction a pedestrian crossing has to be for that
# junction's stop line to be pulled behind it (see
# RoadNetwork._stop_t_behind_crossing). The map places junction crossings
# JUNCTION_CROSSING_SETBACK_M (10 m) out; 25 m covers that with margin
# while never reaching a crossing belonging to the previous block.
STOP_LINE_CROSSING_LOOKBACK_M = 25.0

# Gap (m) left between the pulled-back stop line and the near edge of the
# crossing. Slightly more than the painted crossing's own half-depth
# (CROSSING_DEPTH_M / 2 = 2 m in crosswalk-renderer.js) so a stopped
# vehicle's stop line never overlaps the zebra itself.
STOP_LINE_CROSSING_CLEARANCE_M = 3.0

# How far back from a junction's own centre point every stop line is set,
# whether or not that approach carries a pedestrian crossing.
#
# Measured defect this fixes: a lane's stop line began life as the bare
# projection of the intersection position onto the road -- the junction
# CENTRE -- and was pulled back only where a crossing happened to sit on
# that approach. On this map that left 18 live approaches (46 of 78 raw
# entries, 28 of them degenerate stops at a lane's own t=0) stopping
# vehicles with their bodies inside the junction box. lane_satama_2's stop
# line at intersection_mid_n was literally t=1.0, the last point of the
# lane.
#
# That is not a tuning issue, it is what made "do not block the box"
# unenforceable: a vehicle obeying a red light was already standing in the
# conflict area, so at 50 vehicles / seed 1234 four cars came to rest in a
# rosette around (330, 480) --
#
#     vehicle_0037 -> vehicle_0009 -> vehicle_0023 -> vehicle_0045 -> ...
#
# -- a closed wait-for ring with 0.32-0.52 m gaps that no arbitration can
# break, because every member closes its gap to the next by moving
# forward, and it held for 207 s.
#
# The value has to clear INTERSECTION_ZONE_RADIUS_M (10 m in
# simulation_engine), which is the radius inside which the engine stops
# gating a vehicle at all ("already inside the box -- must be free to
# leave"). A stop line inside that radius parks waiting traffic in the one
# place the entry gate cannot govern.
#
# 13 m is not a new number: it is exactly what this map's 32 crossing-
# bearing approaches already resolved to, and those are the approaches
# that were not wedging. Every junction crosswalk on the map is placed
# 10.0 m back from its junction centre (measured, all 32 identical), so
# _stop_t_behind_crossing was producing 10 + STOP_LINE_CROSSING_CLEARANCE_M
# = 13 m. Adopting it map-wide extends the geometry that already worked to
# the 18 approaches that had none, rather than introducing a separate
# tuning constant, and it keeps the same 3 m of clearance behind the zebra
# on approaches that carry one -- a smaller universal setback would
# actually erode that, since a line set back past the crossing stops
# _stop_t_behind_crossing from applying at all.
#
# A vehicle waiting here rests with its front bumper about 11.8 m from the
# junction centre and its centre about 14 m out: clear of the 10 m zone,
# so the entry gate governs it, and clear of the ~4.25 m carriageway
# half-width that is the actual conflict area.
JUNCTION_STOP_LINE_SETBACK_M = 13.0


def polyline_length(points):
    """Total length (m) of a [[x, z], ...] polyline."""
    length = 0.0
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dz = points[i][1] - points[i - 1][1]
        length += math.hypot(dx, dz)
    return length


# Backward-compatible internal alias (used elsewhere in this module).
_polyline_length = polyline_length


def polyline_point_at_fraction(points, t):
    """World [x, z] at fractional position t (0..1) along a polyline."""
    if not points:
        return [0.0, 0.0]
    if len(points) == 1:
        return [points[0][0], points[0][1]]

    t = max(0.0, min(1.0, t))
    total = _polyline_length(points)
    if total <= 0:
        return [points[0][0], points[0][1]]

    target = t * total
    acc = 0.0
    for i in range(1, len(points)):
        seg = math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
        if acc + seg >= target or i == len(points) - 1:
            local_t = 0.0 if seg <= 0 else (target - acc) / seg
            x = points[i - 1][0] + (points[i][0] - points[i - 1][0]) * local_t
            z = points[i - 1][1] + (points[i][1] - points[i - 1][1]) * local_t
            return [x, z]
        acc += seg
    return [points[-1][0], points[-1][1]]


def closest_point_on_polyline(points, point):
    """
    Closest point on a [[x, z], ...] polyline to `point` [x, z].

    Returns (t_fraction, distance_m, [x, z]) — t_fraction is 0..1 along the
    polyline's own length, distance_m the perpendicular (clamped) distance.
    """
    if not points:
        return (0.0, float('inf'), [0.0, 0.0])
    if len(points) == 1:
        d = math.hypot(points[0][0] - point[0], points[0][1] - point[1])
        return (0.0, d, [points[0][0], points[0][1]])

    total = _polyline_length(points)
    best = None
    acc = 0.0
    for i in range(1, len(points)):
        sx, sz = points[i - 1]
        ex, ez = points[i]
        dx, dz = ex - sx, ez - sz
        seg_len = math.hypot(dx, dz)
        if seg_len <= 0:
            continue
        tt = ((point[0] - sx) * dx + (point[1] - sz) * dz) / (seg_len * seg_len)
        tt = max(0.0, min(1.0, tt))
        px, pz = sx + dx * tt, sz + dz * tt
        dist = math.hypot(point[0] - px, point[1] - pz)
        frac = (acc + seg_len * tt) / total if total > 0 else 0.0
        if best is None or dist < best[1]:
            best = (frac, dist, [px, pz])
        acc += seg_len
    return best if best is not None else (0.0, float('inf'), [points[0][0], points[0][1]])


# Two approaches at a junction belong to the SAME traffic movement when
# their axes (bearing mod 180 deg) lie within this angle of each other.
#
# The axis, not the raw bearing: an approach and the approach directly
# opposite it on the same street arrive 180 deg apart and are obviously one
# movement, so bearings are reduced mod 180 before comparison. 35 deg
# separates this map's real cases cleanly -- Torikatu meets Itakatu at 24
# deg (one street continuing through a bend) while Hameenkatu meets Itakatu
# at 66 deg (two streets genuinely crossing) -- with both a long way from
# the threshold.
APPROACH_AXIS_MERGE_DEG = 35.0

# Signal group name for a phase that stops EVERY vehicle approach so a
# crossing can be walked under protection.
#
# It is deliberately a group no vehicle approach is ever assigned to, which
# is what makes it work with no other change anywhere: get_signal_state()
# already returns RED for every group except the active phase's own, so a
# phase on this group reads RED to NS, to EW, and to any future group,
# while a crossing's pedestrians -- who wait for their road's group to read
# RED -- are released. The frontend, which asks for NS and EW by name, sees
# both red and needs to know nothing about it.
PEDESTRIAN_PHASE_GROUP = 'PED'

# Durations used when repairing a signal plan that never gives a crossing a
# protected interval (see _validate_signal_plans). The walk interval covers
# the widest crossing on this map (19.1 m, ~16.6 s at
# PEDESTRIAN_CROSS_SPEED_MPS) with margin; the vehicle green is the same
# length the map's own healthy two-movement junctions use.
# Signal group name for an ALL-RED clearance interval (intergreen) between
# one group's yellow and the opposing group's green.
#
# Same mechanism as PEDESTRIAN_PHASE_GROUP: a group no vehicle approach is
# ever assigned to, so get_signal_state() reports RED to NS, to EW and to
# anything added later, and no caller needs to know it exists.
CLEARANCE_PHASE_GROUP = 'ALLRED'

# Length of that interval.
#
# Without one, a vehicle that legally entered on yellow has only the
# yellow's own remaining time to clear the junction, and the moment it
# expires the conflicting approach is given green -- straight into a box
# that may still be occupied. Nothing in the driving model can prevent
# that, because neither driver did anything wrong: the plan simply never
# reserved any time for the junction to empty.
#
# Measured, before this existed (50 vehicles / 25 pedestrians / seed 1234,
# 600 s): vehicle_0005 crossed its stop line at intersection_pohjois_b on
# YELLOW at t=440.22 s doing 6.12 m/s, was delayed inside the box, and was
# still in it at t=445.75 s. vehicle_0037 was given EW GREEN at t=444.33 s
# -- 4.1 s after the yellow entry, the entire NS yellow and not one second
# more -- entered at 8.09 m/s, and the two met. Both obeyed their signals
# exactly.
#
# Sized against the geometry rather than convention: a vehicle may commit
# to the junction from YELLOW_COMMIT_DISTANCE_M (10 m) before a stop line
# that is itself set back ~13 m from the junction centre, so the worst
# legally-committed vehicle still has the box to cross when yellow ends.
# 2.5 s covers that traversal for this map's box sizes at ordinary entry
# speeds, and covers the 1.4 s that were missing in the trace above with
# margin. It costs 5 s per full cycle, which lengthens pedestrian waits by
# about the same and is the price of the junction actually being cleared.
INTERGREEN_CLEARANCE_S = 2.5

REPAIR_GREEN_S = 26.0
REPAIR_YELLOW_S = 4.0
REPAIR_PEDESTRIAN_S = 18.0


class SignalPhase:
    """Represents a yic signal phase (Red, Green, Yellow)"""

    def __init__(self, name, duration, state, direction=None, min_green=None):
        """
        Args:
            name: Phase name (e.g., "Green NS")
            duration: How long phase lasts in seconds
            state: Signal state ("red", "green", "yellow")
            direction: Approach group this phase governs ("NS" or "EW").
                Vehicles on the other group are implicitly RED while this
                phase is active.
            min_green: Optional per-phase minimum green, in seconds. None
                means the controller's SignalTimingPolicy floor applies
                (see src/intersection_manager.py). Only meaningful on a
                GREEN phase; it is the shortest this green may be served
                even when an emergency vehicle is requesting a conflicting
                movement.
        """
        self.name = name
        self.duration = duration
        self.state = state
        self.direction = direction.upper() if direction else None
        self.min_green = min_green
    
    def __repr__(self):
        return f"SignalPhase({self.name}, {self.duration}s, {self.state})"


class Lane:
    """Represents a single traffic lane"""

    def __init__(self, id, road_id, direction, centerline=None,
                 width=3.5, speed_limit=0):
        """
        Args:
            id: Unique lane identifier
            road_id: ID of parent road
            direction: Direction of travel (e.g., "north", "east")
            centerline: Optional list of coordinates for lane centerline
            width: Lane width in metres (default 3.5)
            speed_limit: Speed limit in km/h (default 0 = unknown)
        """
        self.id = id
        self.road_id = road_id
        self.direction = direction
        self.centerline = centerline or []
        self.width = width
        self.speed_limit = speed_limit
        self.vehicles = []

    def __repr__(self):
        return f"Lane({self.id}, road={self.road_id}, dir={self.direction})"


class Road:
    """Represents a road with multiple lanes"""

    def __init__(self, id, name, start, end, geometry=None, speed_limit=0):
        """
        Args:
            id: Unique road identifier
            name: Road name (e.g., "Main Street")
            start: Starting coordinate [x, y]
            end: Ending coordinate [x, y]
            geometry: Optional polyline representing the road centerline
            speed_limit: Road-level speed limit in km/h (default 0 = unknown)
        """
        self.id = id
        self.name = name
        self.start = start
        self.end = end
        self.geometry = geometry or [start, end]
        self.speed_limit = speed_limit
        self.lanes = []

    def add_lane(self, lane):
        """Add a lane to this road"""
        self.lanes.append(lane)

    def __repr__(self):
        return f"Road({self.id}, {self.name}, {len(self.lanes)} lanes)"


class Intersection:
    """Represents a traffic intersection with signals"""
    
    def __init__(self, id, name, position, traffic_signal_id=None,
                 incoming_lanes=None, outgoing_lanes=None):
        """
        Args:
            id: Unique intersection identifier
            name: Intersection name
            position: Position coordinate [x, y]
            traffic_signal_id: ID of the linked entry in RoadNetwork.traffic_signals
            incoming_lanes: Lane IDs that approach this intersection (controlled by its signal)
            outgoing_lanes: Lane IDs that leave this intersection
        """
        self.id = id
        self.name = name
        self.position = position
        self.traffic_signal_id = traffic_signal_id
        self.incoming_lanes = incoming_lanes or []
        self.outgoing_lanes = outgoing_lanes or []
        self.phases = []
        self.current_phase = 0
        self.roads = []
    
    def add_phase(self, phase):
        """Add a signal phase to this intersection"""
        self.phases.append(phase)
    
    def add_road(self, road):
        """Add a connected road"""
        self.roads.append(road)
    
    def __repr__(self):
        return f"Intersection({self.id}, {self.name}, {len(self.phases)} phases)"


class SpawnPoint:
    """Represents where vehicles spawn"""
    
    def __init__(self, id, lane_id, position):
        """
        Args:
            id: Unique spawn point identifier
            lane_id: ID of lane where vehicles spawn
            position: Position along lane [0-1]
        """
        self.id = id
        self.lane_id = lane_id
        self.position = position
    
    def __repr__(self):
        return f"SpawnPoint({self.id}, lane={self.lane_id})"


class RoadNetwork:
    """
    Manages the entire road network structure.
    Handles loading from JSON files and querying network elements.
    """
    
    def __init__(self):
        """Initialize empty road network"""
        self.roads = []
        self.lanes = []
        self.intersections = []
        self.spawn_points = []
        self.traffic_signals = []
        self.sidewalks = []
        self.crosswalks = []
        self.bounds = None
        self.metadata = {}
        self.lane_stops = {}
        # Pedestrian network geometry (see _build_crosswalk_geometry /
        # _build_lane_crosswalks) — populated after roads/sidewalks/
        # crosswalks are all loaded.
        self.crosswalk_geometry = {}   # crosswalk_id -> {a,b,sidewalk_a,sidewalk_b,t_a,t_b,direction,intersection_id}
        self.sidewalk_crosswalks = {}  # sidewalk_id -> sorted [(crosswalk_id, t, endpoint_key), ...]
        self.lane_crosswalks = {}      # lane_id -> sorted [(crosswalk_id, t), ...]
        # Signal/approach model, derived from geometry at load time. See
        # _build_approach_groups and _validate_signal_plans.
        self.intersection_movements = {}   # intersection_id -> [{axis, group, lanes}]
        self.lane_approach_groups = {}     # (intersection_id, lane_id) -> 'NS'/'EW'
        self.signal_plan_repairs = []      # plans repaired at load, for reporting
        self.intergreen_repairs = []       # all-red clearances inserted at load

    def load_from_json(self, filepath):
        """
        Load complete network from JSON file.
        
        Args:
            filepath: Path to JSON network file
            
        Raises:
            FileNotFoundError: If file doesn't exist
            json.JSONDecodeError: If JSON is invalid
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Network file not found: {filepath}")
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)

            self.metadata = data.get('metadata', {})
            
            # Load roads and lanes
            for road_data in data.get('roads', []):
                geometry = road_data.get('geometry', [])
                start = geometry[0] if isinstance(geometry, list) and len(geometry) >= 1 else road_data.get('start', [0, 0])
                end = geometry[-1] if isinstance(geometry, list) and len(geometry) >= 2 else road_data.get('end', [100, 100])
                road = Road(
                    id=road_data['id'],
                    name=road_data.get('name', f"Road {road_data['id']}"),
                    start=start,
                    end=end,
                    geometry=geometry if isinstance(geometry, list) and len(geometry) >= 2 else [start, end],
                    speed_limit=road_data.get('speed_limit', 0)
                )

                # Add lanes to road
                for lane_data in road_data.get('lanes', []):
                    centerline = lane_data.get('centerline') or road.geometry
                    lane = Lane(
                        id=lane_data['id'],
                        road_id=road.id,
                        direction=lane_data.get('direction', 'unknown'),
                        centerline=centerline,
                        width=lane_data.get('width', 3.5),
                        speed_limit=lane_data.get('speed_limit', 0)
                    )

                    road.add_lane(lane)
                    self.lanes.append(lane)
                
                self.roads.append(road)
            
            # Load intersections and phases
            for intersection_data in data.get('intersections', []):
                intersection = Intersection(
                    id=intersection_data['id'],
                    name=intersection_data.get('name', intersection_data.get('id', f"Intersection {intersection_data['id']}")),
                    position=intersection_data.get('position', intersection_data.get('pos', [0, 0])),
                    traffic_signal_id=intersection_data.get('traffic_signal_id'),
                    incoming_lanes=intersection_data.get('incoming_lanes', []),
                    outgoing_lanes=intersection_data.get('outgoing_lanes', [])
                )
                
                # Add phases to intersection
                for phase_data in intersection_data.get('phases', []):
                    phase = SignalPhase(
                        name=phase_data.get('name', 'Unknown'),
                        duration=phase_data.get('duration', 30.0),
                        state=phase_data.get('state', 'red'),
                        direction=phase_data.get('direction'),
                        min_green=phase_data.get('min_green'),
                    )
                    intersection.add_phase(phase)
                
                self.intersections.append(intersection)
            
            # Load sidewalks
            for sidewalk_data in data.get('sidewalks', []):
                self.sidewalks.append({
                    'id': sidewalk_data.get('id', ''),
                    'geometry': sidewalk_data.get('geometry', []),
                    'width': sidewalk_data.get('width', 2.0)
                })

            # Load crosswalks.
            #
            # `road_id` (the street this crossing actually spans) and `kind`
            # ("junction" / "midblock") come straight from the map. road_id
            # is what lets _build_crosswalk_geometry pick one sidewalk on
            # EACH side of the crossed street instead of the two nearest
            # sidewalks overall — at a junction where two streets meet at a
            # shallow angle, "two nearest" can pick two sidewalks on the
            # same side and produce a 5 m crossing that never reaches the
            # far kerb. Both fields are optional: a map without them still
            # loads and falls back to the old proximity-only matching.
            for crosswalk_data in data.get('crosswalks', []):
                self.crosswalks.append({
                    'id': crosswalk_data.get('id', ''),
                    'pos': crosswalk_data.get('pos', [0, 0]),
                    'signal_id': crosswalk_data.get('traffic_signal_id') or crosswalk_data.get('signal_id'),
                    'direction': crosswalk_data.get('direction', 'NS'),
                    'road_id': crosswalk_data.get('road_id'),
                    'kind': crosswalk_data.get('kind', 'junction'),
                })

            # Load spawn points
            for spawn_data in data.get('spawn_points', []):
                spawn_position = spawn_data.get('position', None)
                if spawn_position is None:
                    offset = spawn_data.get('offset', None)
                    lane = self.get_lane(spawn_data.get('lane_id', ''))
                    if offset is not None and lane and lane.centerline:
                        total_length = 0.0
                        for i in range(1, len(lane.centerline)):
                            prev = lane.centerline[i - 1]
                            cur = lane.centerline[i]
                            dx = cur[0] - prev[0]
                            dy = cur[1] - prev[1]
                            total_length += math.hypot(dx, dy)
                        if total_length > 0:
                            spawn_position = min(max(offset / total_length, 0.0), 1.0)
                        else:
                            spawn_position = 0.0
                    else:
                        spawn_position = 0.0

                spawn = SpawnPoint(
                    id=spawn_data['id'],
                    lane_id=spawn_data.get('lane_id', ''),
                    position=spawn_position
                )
                self.spawn_points.append(spawn)

            # Load traffic signals
            for signal_data in data.get('traffic_signals', []):
                signal = {
                    'id': signal_data.get('id', ''),
                    'pos': signal_data.get('pos', [0, 0]),
                    'state': (signal_data.get('phases', [{}])[0].get('state', 'RED') if isinstance(signal_data.get('phases', None), list) else signal_data.get('state', 'RED'))
                }
                self.traffic_signals.append(signal)
            
            # Index first: every builder below resolves lanes/roads/
            # sidewalks by id, and so does the whole engine afterwards.
            self._build_indexes()

            # Order matters: _build_lane_stops reads self.lane_crosswalks to
            # pull each stop line behind the crossing on its own approach.
            self._build_crosswalk_geometry()
            self._build_lane_crosswalks()
            self._build_lane_stops()

            # Signal model last: _validate_signal_plans needs to know which
            # crossings actually resolved (crosswalk_geometry) before it can
            # tell whether a plan starves one.
            self._build_approach_groups()
            self._validate_signal_plans()

            print(f"   ✅ Loaded {len(self.roads)} roads")
            print(f"   ✅ Loaded {len(self.lanes)} lanes")
            print(f"   ✅ Loaded {len(self.intersections)} intersections")
            print(f"   ✅ Loaded {len(self.spawn_points)} spawn points")
        
        except json.JSONDecodeError as e:
            print(f"   ❌ JSON parsing error: {e}")
            raise
        except KeyError as e:
            print(f"   ❌ Missing required field: {e}")
            raise
        except Exception as e:
            print(f"   ❌ Error loading network: {e}")
            raise
    
    def project_position_on_road(self, road, point):
        """
        Fractional position (0-1) along `road`'s start->end segment where
        `point` [x, z] projects, clamped to the segment. Shared projection
        formula: used both to precompute stop lines (_build_lane_stops)
        and, in SimulationEngine, to anchor a vehicle's position at the
        intersection it just turned at — rather than at its new lane's
        road.start — when that road is itself a long through-lane whose
        start is far from that particular intersection.
        """
        sx, sz = road.start[0], road.start[1]
        ex, ez = road.end[0], road.end[1]
        dx, dz = ex - sx, ez - sz
        length_sq = dx * dx + dz * dz
        if length_sq <= 0:
            return 0.0
        t = ((point[0] - sx) * dx + (point[1] - sz) * dz) / length_sq
        return max(0.0, min(1.0, t))

    def lane_frame_t(self, lane, road, point):
        """
        Fractional position (0-1) where `point` [x, z] projects onto
        `lane`'s parent road, expressed in `lane`'s OWN direction-of-travel
        frame — 0 where a vehicle starts traversing this lane, 1 where it
        finishes — rather than the shared road.start->road.end frame
        project_position_on_road always uses.

        A 'forward' lane's own frame IS the shared road frame (its
        vehicles travel road.start -> road.end, matching this map's
        forward-lane centerlines). A 'backward' lane's vehicles travel
        the opposite physical direction (road.end -> road.start — see
        SimulationEngine._lane_world_pos), so its own frame is the shared
        frame's mirror: own_t = 1 - shared_t. Every caller that compares
        a lane's own `vehicle.position` against a stop-line/crosswalk
        fraction (stop lines, turn anchoring, ICA lookahead, crosswalks)
        needs the value in THIS frame, not the raw shared one — otherwise
        a backward-lane vehicle's position (which really does increase
        from 0 at its own start to 1 at its own finish) gets compared
        against a threshold measured from the wrong end of the road.
        """
        shared_t = self.project_position_on_road(road, point)
        return (1.0 - shared_t) if getattr(lane, 'direction', None) == 'backward' else shared_t

    def _build_lane_stops(self):
        """
        Precompute, for every lane, the intersections it approaches and the
        fractional position (0-1 along the lane's road) of each stop line.

        A lane's stop line starts as the projection of the intersection
        point onto the road segment, is then set back clear of the junction
        box itself (JUNCTION_STOP_LINE_SETBACK_M), and is then — where a
        pedestrian crossing sits on that approach — pulled BACK further to
        just short of the crossing. Whichever of the two is further back
        wins, so an approach carrying a crossing keeps the crossing line.

        Without that pull-back, a vehicle held at a red stopped at the
        junction centre, which on an approach carrying a crossing means it
        came to rest several metres PAST the zebra it should have waited
        behind, standing in the middle of the crossing while pedestrians
        used it. Real approaches put the stop line before the crossing;
        this reproduces that, and it is the same value the frontend paints
        (see server.py's /api/road-network "stop_lines"), so what is drawn
        on the road and where vehicles actually stop cannot diverge.

        Requires self.lane_crosswalks, so _build_lane_crosswalks must run
        first (see load_from_json).

        Populates self.lane_stops: {lane_id: [(intersection_id, t), ...]}
        sorted ascending by t (in each lane's OWN direction-of-travel
        frame — see lane_frame_t — so a vehicle moving from position
        0 -> 1 encounters them in the order it actually reaches them,
        for forward and backward lanes alike).
        """
        self.lane_stops = {}

        for intersection in self.intersections:
            for lane_id in intersection.incoming_lanes:
                lane = self.get_lane(lane_id)
                if lane is None:
                    continue
                road = self.get_road(lane.road_id)
                if road is None:
                    continue

                t = self.lane_frame_t(lane, road, intersection.position)
                t = self._stop_t_clear_of_junction(road, t)
                t = self._stop_t_behind_crossing(lane_id, road, t)
                self.lane_stops.setdefault(lane_id, []).append((intersection.id, t))

        for lane_id in self.lane_stops:
            self.lane_stops[lane_id].sort(key=lambda pair: pair[1])

    def _stop_t_clear_of_junction(self, road, stop_t):
        """
        Set a stop line back from the junction centre so a vehicle waiting
        at it stands clear of the box rather than in it.

        See JUNCTION_STOP_LINE_SETBACK_M for the wedge this prevents and
        why the distance is tied to the engine intersection zone radius.

        A stop that lands at or below 0 is left at 0: those are the
        approaches where the junction sits at the START of the lane own
        direction of travel (a lane LEAVING the junction, listed as
        incoming for the opposite direction). get_upcoming_stop only ever
        returns stops ahead of a vehicle, so such an entry is already inert
        and clamping keeps it that way.
        """
        road_length = self.get_road_length(road)
        if road_length <= 0:
            return stop_t
        return max(0.0, stop_t - JUNCTION_STOP_LINE_SETBACK_M / road_length)

    def _stop_t_behind_crossing(self, lane_id, road, stop_t):
        """
        Pull a stop line back behind the pedestrian crossing on its own
        approach, if there is one within STOP_LINE_CROSSING_LOOKBACK_M.

        Returns the (possibly unchanged) fractional stop position.
        """
        road_length = self.get_road_length(road)
        if road_length <= 0:
            return stop_t

        for _cw_id, cw_t in self.lane_crosswalks.get(lane_id, []):
            gap_m = (stop_t - cw_t) * road_length
            if 0 < gap_m <= STOP_LINE_CROSSING_LOOKBACK_M:
                pulled = cw_t - (STOP_LINE_CROSSING_CLEARANCE_M / road_length)
                return max(0.0, min(stop_t, pulled))
        return stop_t

    def get_upcoming_stop(self, lane_id, position):
        """
        Return the next (intersection_id, t) ahead of `position` on this
        lane, or None if there is no signalled intersection further along
        this lap of the lane.
        """
        stops = getattr(self, 'lane_stops', None)
        if not stops:
            return None
        for intersection_id, t in stops.get(lane_id, []):
            if t > position:
                return (intersection_id, t)
        return None

    def get_last_stop(self, lane_id, position):
        """
        Return the most recent (intersection_id, t) at/behind `position` on
        this lane, or None if this lap hasn't passed one yet. The mirror of
        get_upcoming_stop — used by ICA conflict detection to recognise a
        straight-through vehicle that has just crossed a stop line and is
        still physically clearing that intersection's footprint (see
        SimulationEngine._detect_ica_conflicts Phase 14 fix note).
        """
        stops = getattr(self, 'lane_stops', None)
        if not stops:
            return None
        last = None
        for intersection_id, t in stops.get(lane_id, []):
            if t <= position:
                last = (intersection_id, t)
            else:
                break
        return last

    def _build_crosswalk_geometry(self):
        """
        For every crosswalk, resolve the two sidewalk points it actually
        connects — a pedestrian crossing it walks from one to the other.

        A crosswalk's `direction` ("NS"/"EW") names the orientation of the
        road it crosses (see crosswalk-renderer.js's identical convention
        on the frontend). The sidewalks it CONNECTS therefore belong to the
        perpendicular road: for a crossing over a north-south road,
        pedestrians stand on east-west-running sidewalks on either side of
        it. Found by scanning every sidewalk polyline for the closest point
        to the crosswalk's position, filtered to sidewalks whose own
        orientation matches that perpendicular, and keeping the 2 nearest
        (the flanking pair) — geometric matching rather than an assumed
        naming convention, so this holds for any map, not just this one.
        """
        self.crosswalk_geometry = {}
        self.sidewalk_crosswalks = {}

        signal_to_intersection = {}
        for intersection in self.intersections:
            if intersection.traffic_signal_id:
                signal_to_intersection[intersection.traffic_signal_id] = intersection.id

        for cw in self.crosswalks:
            pos = cw.get('pos')
            direction = (cw.get('direction') or 'NS').upper()
            if not pos:
                continue
            # Sidewalks connected by this crossing flank the road being
            # crossed on either side of it, running PARALLEL to that road
            # (a pedestrian walks perpendicular to them, straight across):
            # a north-south road's own two sidewalks run vertically, one
            # to its east and one to its west, so crossing it (direction
            # 'NS') needs the vertical pair; a crossing of an east-west
            # road (direction 'EW') needs the horizontal pair. This must
            # match the SAME convention _build_lane_crosswalks already
            # uses for which road's own lanes a crosswalk governs
            # (want_vertical = direction == 'NS' there too) -- confirmed
            # via soak trace as inverted here: crosswalk_main_ns (which
            # _build_lane_crosswalks correctly puts on road_main_ns's own
            # lanes) was pairing with sidewalk_main_ew_a/b, so its
            # pedestrians walked NORTH-SOUTH along Keskuskatu's own
            # corridor into road_main_ew's lanes instead of EAST-WEST
            # across Keskuskatu -- invisible to road_main_ew vehicles
            # (whose own upcoming-crosswalk lookup correctly resolves to
            # crosswalk_main_ew instead, a different id) and waiting on
            # the wrong signal group's red besides.
            want_vertical = (direction == 'NS')

            candidates = []
            for sw in self.sidewalks:
                geom = sw.get('geometry') or []
                if len(geom) < 2:
                    continue
                dx = geom[-1][0] - geom[0][0]
                dz = geom[-1][1] - geom[0][1]
                is_vertical = abs(dz) >= abs(dx)
                if is_vertical != want_vertical:
                    continue
                t, dist, pt = closest_point_on_polyline(geom, pos)
                if dist > CROSSWALK_SIDEWALK_TOL_M:
                    continue
                candidates.append((dist, sw['id'], t, pt))

            candidates.sort(key=lambda c: c[0])
            if len(candidates) < 2:
                continue  # no walkable pair found — crosswalk still renders, just unused by pedestrians

            pair = self._straddling_pair(cw, candidates)
            if pair is None:
                continue

            (_da, sw_a, t_a, pt_a), (_db, sw_b, t_b, pt_b) = pair

            geometry = {
                'a': pt_a, 'sidewalk_a': sw_a, 't_a': t_a,
                'b': pt_b, 'sidewalk_b': sw_b, 't_b': t_b,
                'direction': direction,
                'intersection_id': signal_to_intersection.get(cw.get('signal_id')),
            }
            self.crosswalk_geometry[cw['id']] = geometry
            self.sidewalk_crosswalks.setdefault(sw_a, []).append((cw['id'], t_a, 'a'))
            self.sidewalk_crosswalks.setdefault(sw_b, []).append((cw['id'], t_b, 'b'))

        for sw_id in self.sidewalk_crosswalks:
            self.sidewalk_crosswalks[sw_id].sort(key=lambda p: p[1])

    def _straddling_pair(self, cw, candidates):
        """
        Pick the two sidewalk candidates a pedestrian actually walks BETWEEN
        when using this crossing: the nearest one on each side of the street
        being crossed.

        `candidates` is the proximity/orientation-filtered list built by
        _build_crosswalk_geometry, sorted nearest-first, each entry
        (distance, sidewalk_id, t, point).

        When the crosswalk names the road it crosses (`road_id`, present on
        maps that record it) each candidate is classified by the SIGN of its
        perpendicular offset from that road's centreline, and the nearest
        candidate from each sign is returned — so the pair always straddles
        the carriageway. Without a road_id, or when every candidate happens
        to lie on one side, this falls back to the two nearest overall,
        which is the behaviour this function replaced.

        Returns a (entry_a, entry_b) tuple, or None if fewer than two
        candidates exist.
        """
        if len(candidates) < 2:
            return None

        road = self.get_road(cw.get('road_id')) if cw.get('road_id') else None
        if road is None or len(road.geometry) < 2:
            return candidates[0], candidates[1]

        # Unit tangent of the crossed road.
        dx = road.geometry[-1][0] - road.geometry[0][0]
        dz = road.geometry[-1][1] - road.geometry[0][1]
        length = math.hypot(dx, dz)
        if length <= 0:
            return candidates[0], candidates[1]
        tx, tz = dx / length, dz / length

        # A crossing's own two kerbs run ALONGSIDE the street being crossed.
        # Where two streets meet at a shallow angle (this map's Läntinenkatu
        # / Aleksanterinkatu fork), the other street's sidewalk can be the
        # nearest thing on one side even though a pedestrian stepping onto
        # it would not have crossed anything. Requiring near-parallelism
        # with the crossed road removes it from consideration.
        aligned = [e for e in candidates
                   if self._sidewalk_alignment(e[1], tx, tz) >= CROSSWALK_SIDEWALK_ALIGN_MIN]

        for pool in (aligned, candidates):
            pair = self._opposite_side_pair(pool, road, tx, tz)
            if pair is not None:
                return pair

        return candidates[0], candidates[1]

    def _sidewalk_alignment(self, sidewalk_id, tx, tz):
        """|cos| of the angle between a sidewalk's own run and (tx, tz).

        1.0 = exactly parallel to the crossed road, 0.0 = perpendicular.
        """
        sw = self.get_sidewalk(sidewalk_id)
        geom = (sw or {}).get('geometry') or []
        if len(geom) < 2:
            return 0.0
        dx = geom[-1][0] - geom[0][0]
        dz = geom[-1][1] - geom[0][1]
        length = math.hypot(dx, dz)
        if length <= 0:
            return 0.0
        return abs((dx * tx + dz * tz) / length)

    def _opposite_side_pair(self, pool, road, tx, tz):
        """Nearest entry from each side of `road`, or None if `pool` is
        entirely on one side. Side = sign of the 2-D cross product of the
        road tangent with (candidate - its own closest point on the road).
        """
        left = right = None
        for entry in pool:
            pt = entry[3]
            _t, _d, on_road = closest_point_on_polyline(road.geometry, pt)
            side = tx * (pt[1] - on_road[1]) - tz * (pt[0] - on_road[0])
            if side >= 0:
                left = left or entry
            else:
                right = right or entry
            if left and right:
                return left, right
        return None

    def _build_lane_crosswalks(self):
        """
        Precompute, for every lane, the crosswalks that cross its own road
        (same test _build_crosswalk_geometry uses: a lane's road orientation
        must match the crosswalk's `direction`), and the fractional position
        (0-1 along the lane's road) of each — mirrors _build_lane_stops so
        vehicle pedestrian-conflict checks reuse the exact same "upcoming
        thing on this lane" pattern as signal stop lines.
        """
        self.lane_crosswalks = {}

        for cw in self.crosswalks:
            pos = cw.get('pos')
            direction = (cw.get('direction') or 'NS').upper()
            if not pos:
                continue
            # When the map records which road this crossing spans, only that
            # road's own lanes stop for it. Without it, fall back to the
            # orientation + proximity match.
            named_road_id = cw.get('road_id')
            for lane in self.lanes:
                if named_road_id and lane.road_id != named_road_id:
                    continue
                road = self.get_road(lane.road_id)
                if road is None or len(road.geometry) < 2:
                    continue
                if not named_road_id:
                    dx = road.geometry[-1][0] - road.geometry[0][0]
                    dz = road.geometry[-1][1] - road.geometry[0][1]
                    road_is_vertical = abs(dz) >= abs(dx)
                    want_vertical = (direction == 'NS')
                    if road_is_vertical != want_vertical:
                        continue
                t, dist, _pt = closest_point_on_polyline(road.geometry, pos)
                if dist > CROSSWALK_ROAD_TOL_M:
                    continue
                # road.geometry is always in the shared road.start->end
                # order regardless of lane direction — flip into this
                # lane's OWN direction-of-travel frame (see lane_frame_t)
                # so backward-lane vehicles compare against a threshold
                # measured from the end they actually approach from.
                own_t = (1.0 - t) if getattr(lane, 'direction', None) == 'backward' else t
                self.lane_crosswalks.setdefault(lane.id, []).append((cw['id'], own_t))

        for lane_id in self.lane_crosswalks:
            self.lane_crosswalks[lane_id].sort(key=lambda pair: pair[1])

    def get_upcoming_crosswalk(self, lane_id, position):
        """Next (crosswalk_id, t) ahead of `position` on this lane, or None."""
        entries = self.lane_crosswalks.get(lane_id)
        if not entries:
            return None
        for crosswalk_id, t in entries:
            if t > position:
                return (crosswalk_id, t)
        return None

    def get_upcoming_crosswalk_for_sidewalk(self, sidewalk_id, position, walk_dir):
        """
        Next (crosswalk_id, t, endpoint_key) a pedestrian walking `sidewalk_id`
        in `walk_dir` (+1 toward t=1, -1 toward t=0) will reach, or None.
        """
        entries = self.sidewalk_crosswalks.get(sidewalk_id)
        if not entries:
            return None
        if walk_dir >= 0:
            for crosswalk_id, t, key in entries:
                if t > position:
                    return (crosswalk_id, t, key)
        else:
            for crosswalk_id, t, key in reversed(entries):
                if t < position:
                    return (crosswalk_id, t, key)
        return None

    def distance_to_nearest_lane(self, point):
        """
        Perpendicular distance (m) from `point` [x, z] to the nearest
        vehicle lane centreline, and that lane's id.

        Returns:
            (distance_m, lane_id) — (inf, None) if the network has no lane
            geometry at all.
        """
        best_dist, best_lane = float('inf'), None
        for road in self.roads:
            for lane in getattr(road, 'lanes', []):
                centerline = lane.centerline
                if not centerline or len(centerline) < 2:
                    centerline = [road.start, road.end]
                if not centerline or len(centerline) < 2:
                    continue
                _t, dist, _pt = closest_point_on_polyline(centerline, point)
                if dist < best_dist:
                    best_dist, best_lane = dist, lane.id
        return best_dist, best_lane

    def point_is_on_vehicle_lane(self, point, margin=0.0):
        """
        True if `point` lies inside a vehicle lane's driveable corridor
        (its own width plus `margin`).

        This is the authoritative geometric test behind the rule that a
        pedestrian is never placed in the road. It exists because this
        map's sidewalks are drawn as one continuous straight polyline per
        road for the road's whole length, so a perfectly ordinary fraction
        along a real sidewalk can still land inside a CROSSING road's lane
        corridor where the two roads meet -- a genuinely valid sidewalk id
        and a genuinely invalid position. Nothing about the sidewalk id
        itself reveals that; only the geometry does.
        """
        for road in self.roads:
            for lane in getattr(road, 'lanes', []):
                centerline = lane.centerline
                if not centerline or len(centerline) < 2:
                    centerline = [road.start, road.end]
                if not centerline or len(centerline) < 2:
                    continue
                _t, dist, _pt = closest_point_on_polyline(centerline, point)
                if dist <= (getattr(lane, 'width', 3.5) / 2.0) + margin:
                    return True
        return False

    def sidewalk_paved_segments(self, sidewalk_id, margin=1.0, sample_m=1.0):
        """
        The stretches of a sidewalk that are genuinely PAVEMENT, as a list of
        [start_t, end_t] fractions along its polyline.

        This map draws each sidewalk as one continuous straight line for a
        road's whole length, so every sidewalk runs clean through the
        carriageway of every road that crosses it. Drawn as-is, that paints
        a pale band straight over each junction from all four directions and
        the result reads as an overlaid wireframe rather than a street --
        the single strongest "network diagram, not a city" artefact in the
        rendered map.

        The stretches removed here are exactly the ones the simulation
        already refuses to place or walk a pedestrian on (see
        SimulationEngine._sidewalk_road_mask, which asks the same
        point_is_on_vehicle_lane question). Serving them means the pavement
        an evaluator sees drawn is the pavement pedestrians actually use,
        rather than two independent notions of where the footway is.

        Cached: pure geometry, fixed for the life of the loaded map.
        """
        cache = getattr(self, '_paved_segment_cache', None)
        if cache is None:
            cache = self._paved_segment_cache = {}
        key = (sidewalk_id, margin, sample_m)
        if key in cache:
            return cache[key]

        sw = self.get_sidewalk(sidewalk_id)
        geom = (sw or {}).get('geometry') or []
        if len(geom) < 2:
            cache[key] = []
            return []
        total = polyline_length(geom)
        if total <= 0:
            cache[key] = []
            return []

        steps = max(2, int(total / sample_m))
        segments = []
        run_start = None
        for i in range(steps + 1):
            t = i / steps
            on_road = self.point_is_on_vehicle_lane(
                polyline_point_at_fraction(geom, t), margin=margin)
            if not on_road and run_start is None:
                run_start = t
            elif on_road and run_start is not None:
                segments.append([run_start, t])
                run_start = None
        if run_start is not None:
            segments.append([run_start, 1.0])

        # Drop slivers too short to read as a piece of pavement; they are
        # sampling artefacts at grazing crossings, not real footway.
        min_fraction = 2.0 * sample_m / total
        segments = [seg for seg in segments if (seg[1] - seg[0]) > min_fraction]
        cache[key] = segments
        return segments

    def get_sidewalk(self, sidewalk_id):
        """Get sidewalk dict by ID."""
        index = getattr(self, '_sidewalk_index', None)
        if index is not None:
            return index.get(sidewalk_id)
        for sw in self.sidewalks:
            if sw.get('id') == sidewalk_id:
                return sw
        return None

    def list_locations(self):
        """
        Named places a scenario can refer to: every signalised junction,
        with its id, human name and position.

        This is the vocabulary the prompt/AI layer is allowed to target —
        see src/ai/schemas.py. Keeping it derived from the loaded map means
        a scenario can never name a place that does not exist.
        """
        return [
            {
                "id":       ix.id,
                "name":     getattr(ix, 'name', ix.id),
                "position": list(getattr(ix, 'position', [0, 0])),
            }
            for ix in self.intersections
        ]

    def resolve_location(self, query):
        """
        Resolve a free-text location to one of this map's intersections.

        Matching, in order:
          1. exact intersection id
          2. exact (case/space-insensitive) intersection name
          3. one of the generic aliases below, which resolve to the junction
             the map itself nominates in metadata.default_view
          4. substring match against id or name
          5. a road name — resolves to the junction nearest that road's midpoint

        Returns the Intersection, or None when nothing matches. Returning
        None rather than guessing is deliberate: a scenario that names an
        unknown place should be reported as invalid, not silently redirected
        somewhere else.
        """
        if not query:
            return None

        needle = str(query).strip().lower().replace('-', ' ').replace('_', ' ')
        if not needle:
            return None

        def norm(value):
            return str(value).strip().lower().replace('-', ' ').replace('_', ' ')

        for ix in self.intersections:
            if norm(ix.id) == needle:
                return ix
        for ix in self.intersections:
            if norm(getattr(ix, 'name', '')) == needle:
                return ix

        # Generic ways of saying "the main junction". The map decides which
        # one that is (metadata.default_view.center); the renderer opens on
        # the same point, so "the central intersection" in a prompt and the
        # junction on screen at startup are guaranteed to be the same place.
        aliases = {
            'central intersection', 'main intersection', 'centre', 'center',
            'city centre', 'city center', 'downtown', 'main junction',
            'central junction', 'main square', 'town centre', 'town center',
            'central',
        }
        if needle in aliases:
            return self.primary_intersection()

        for ix in self.intersections:
            if needle in norm(ix.id) or needle in norm(getattr(ix, 'name', '')):
                return ix

        for road in self.roads:
            if needle in norm(getattr(road, 'name', '')) or needle in norm(road.id):
                mid = polyline_point_at_fraction(road.geometry, 0.5)
                return self.nearest_intersection(mid)

        return None

    def primary_intersection(self):
        """
        The junction the map nominates as its centre
        (metadata.default_view.center), or the one nearest the centroid of
        all junctions when the map declares nothing.
        """
        if not self.intersections:
            return None

        view = (self.metadata or {}).get('default_view') or {}
        centre = view.get('center')
        if isinstance(centre, (list, tuple)) and len(centre) >= 2:
            return self.nearest_intersection(centre)

        mean_x = sum(ix.position[0] for ix in self.intersections) / len(self.intersections)
        mean_z = sum(ix.position[1] for ix in self.intersections) / len(self.intersections)
        return self.nearest_intersection([mean_x, mean_z])

    def nearest_intersection(self, point):
        """Intersection whose position is closest to `point` [x, z]."""
        if not self.intersections:
            return None
        return min(
            self.intersections,
            key=lambda ix: math.hypot(ix.position[0] - point[0],
                                      ix.position[1] - point[1]),
        )

    def lane_travel_bearing(self, lane):
        """
        Bearing (degrees, 0 = +x, CCW) a vehicle on this lane is actually
        travelling, taken from the lane's own centreline in its own
        direction of travel.

        This is the per-approach quantity the signal model is built on, and
        it is not the same thing as the parent road's orientation: a lane's
        centreline is stored already reversed for a 'backward' lane, so the
        two lanes of one street differ by 180 degrees here while sharing a
        single road vector.
        """
        centerline = getattr(lane, 'centerline', None)
        if not centerline or len(centerline) < 2:
            road = self.get_road(lane.road_id)
            if road is None:
                return None
            centerline = [road.start, road.end]
        dx = centerline[-1][0] - centerline[0][0]
        dz = centerline[-1][1] - centerline[0][1]
        if dx == 0 and dz == 0:
            return None
        return math.degrees(math.atan2(dz, dx)) % 360.0

    @staticmethod
    def _axis_delta_deg(a, b):
        """Smallest angle between two AXES (each already reduced mod 180)."""
        d = abs(a - b) % 180.0
        return min(d, 180.0 - d)

    def _build_approach_groups(self):
        """
        Derive, per intersection, the traffic movements that physically
        exist there, and assign each incoming lane to one of them.

        Why this exists. The approach group was previously read off the
        parent road alone — "does this road run more north-south than
        east-west" — which answers a question about the WORLD's axes, not
        about the junction. Two streets meeting at 24 degrees (Torikatu
        into Itakatu: one street continuing through a bend) and two streets
        meeting at 66 degrees (Hameenkatu across Itakatu: a real crossing)
        are completely different junctions, and a rule that only asks which
        world axis each road leans towards cannot tell them apart. Audited
        lane by lane, it happened to land on the right answer for every
        lane on this map — but by coincidence of layout rather than by
        construction, and it left the controller with no way to know
        whether a junction has one traffic movement or two, which is
        exactly what a phase plan has to be built from.

        What is built:
          self.intersection_movements[intersection_id]
              list of {axis, group, lanes} — one entry per distinct
              movement, ordered most-approaches-first.
          self.lane_approach_groups[(intersection_id, lane_id)]
              NS/EW for that lane AT that intersection.

        Movements are clustered by approach axis at APPROACH_AXIS_MERGE_DEG
        (see that constant). Each movement is then named in the NS/EW
        vocabulary the rest of the system speaks: the movement whose axis
        lies nearer the world north-south axis becomes NS and the other EW,
        so opposing movements always receive opposing phases. A junction
        with a single movement gets the name its own axis implies, and no
        second vehicle group is invented for it — see _validate_signal_plans
        for what such a junction does need.
        """
        self.intersection_movements = {}
        self.lane_approach_groups = {}

        for intersection in self.intersections:
            clusters = []          # [[(lane_id, axis), ...], ...]
            for lane_id in intersection.incoming_lanes:
                lane = self.get_lane(lane_id)
                if lane is None:
                    continue
                bearing = self.lane_travel_bearing(lane)
                if bearing is None:
                    continue
                axis = bearing % 180.0
                for cluster in clusters:
                    if any(self._axis_delta_deg(axis, other) <= APPROACH_AXIS_MERGE_DEG
                           for _lid, other in cluster):
                        cluster.append((lane_id, axis))
                        break
                else:
                    clusters.append([(lane_id, axis)])

            if not clusters:
                self.intersection_movements[intersection.id] = []
                continue

            # Representative axis per movement, as a proper circular mean:
            # a plain average of 169 and 13 degrees is 91, which names an
            # axis perpendicular to both of the things it averages.
            movements = []
            for cluster in clusters:
                sin_sum = sum(math.sin(2 * math.radians(a)) for _l, a in cluster)
                cos_sum = sum(math.cos(2 * math.radians(a)) for _l, a in cluster)
                axis = (math.degrees(math.atan2(sin_sum, cos_sum)) / 2.0) % 180.0
                movements.append({'axis': axis,
                                  'lanes': [lid for lid, _a in cluster]})

            # Name them. "How north-south is this movement" is how close its
            # axis lies to 90 degrees, +z being north in this map's frame.
            movements.sort(key=lambda m: -self._axis_delta_deg(m['axis'], 0.0))
            for index, movement in enumerate(movements):
                if len(movements) == 1:
                    near_ns = self._axis_delta_deg(movement['axis'], 90.0)
                    near_ew = self._axis_delta_deg(movement['axis'], 0.0)
                    movement['group'] = 'NS' if near_ns < near_ew else 'EW'
                else:
                    movement['group'] = 'NS' if index == 0 else 'EW'
                for lane_id in movement['lanes']:
                    key = (intersection.id, lane_id)
                    self.lane_approach_groups[key] = movement['group']

            movements.sort(key=lambda m: -len(m['lanes']))
            self.intersection_movements[intersection.id] = movements

    def _validate_signal_plans(self):
        """
        Check every signalised junction's phase plan against the movements
        that actually exist there, and repair a plan that cannot work.

        Two independent defects are repaired here, both of them a phase
        plan failing to reserve an interval it needs.

        (1) NO CLEARANCE BETWEEN OPPOSING GREENS. A plan that runs one
        group's YELLOW straight into the opposing group's GREEN gives the
        junction no time to empty. A vehicle that entered legally on that
        yellow is still crossing when its conflicting traffic is released,
        and neither driver has broken any rule. 14 of this map's 18
        junctions were in that state, and it is what put two vehicles in
        the box together at intersection_pohjois_b -- see
        INTERGREEN_CLEARANCE_S for the trace. Repaired by inserting an
        all-red CLEARANCE_PHASE_GROUP interval after any yellow that is
        followed by a different group's green.

        (2) A STARVED PEDESTRIAN CROSSING. A plan is broken when a crossing
        at that junction waits on a
        vehicle group that is GREEN in every phase of the cycle. Such a
        crossing never receives a protected interval, so the only way a
        pedestrian ever gets across it is the PEDESTRIAN_MAX_WAIT_S safety
        cap — a fallback, firing as the normal case, on that crossing,
        forever. Measured before this existed: 60 s of waiting plus ~11 s
        of walking, repeating, on four of this map's crossings.

        Four junctions were in exactly that state, each carrying a single
        phase of EW GREEN with a duration of 9999 s. All four are two-arm
        nodes — a street bending or continuing into another — so they have
        ONE traffic movement and no opposing vehicle stream to alternate
        with. That is a real property of the geometry, not an error, and no
        phantom second vehicle movement is invented here: the approach
        model above reports one movement and the repaired plan still has
        one vehicle group. What the plan was missing is the pedestrian. A
        signalised crossing over a single-direction carriageway is a
        pelican crossing, and it works by periodically stopping that one
        direction — so the repair appends a clearance interval and a
        PEDESTRIAN_PHASE_GROUP phase, during which every vehicle group
        reads RED and the crossing can be walked under protection.

        Junctions with two genuine movements are left exactly as the map
        specifies them. This only ever adds phases to a plan that starves a
        crossing, and every repair is recorded in self.signal_plan_repairs.
        """
        self.signal_plan_repairs = []
        self.intergreen_repairs = []

        # (1) Intergreen clearance. Done first and independently of
        # crossings: it is about vehicles clearing the box, so it applies
        # to every signalised junction whether or not anyone walks there.
        for intersection in self.intersections:
            phases = intersection.phases
            if len(phases) < 2:
                continue

            rebuilt = []
            inserted = 0
            for index, phase in enumerate(phases):
                rebuilt.append(phase)
                state = (phase.state or '').upper()
                if state != 'YELLOW':
                    continue
                nxt = phases[(index + 1) % len(phases)]
                next_state = (nxt.state or '').upper()
                next_dir = (nxt.direction or '').upper()
                this_dir = (phase.direction or '').upper()
                # Only where the very next thing is the OTHER group being
                # released. A yellow followed by an all-red or a pedestrian
                # interval already has its clearance.
                if next_state == 'GREEN' and next_dir != this_dir:
                    rebuilt.append(SignalPhase(
                        name='Clearance', duration=INTERGREEN_CLEARANCE_S,
                        state='RED', direction=CLEARANCE_PHASE_GROUP))
                    inserted += 1

            if inserted:
                before = [(p.direction, p.state, p.duration) for p in phases]
                intersection.phases = rebuilt
                self.intergreen_repairs.append({
                    'intersection_id': intersection.id,
                    'inserted': inserted,
                    'phases_before': before,
                    'phases_after': [(p.direction, p.state, p.duration)
                                     for p in rebuilt],
                })

        crosswalk_groups = {}
        for geometry in self.crosswalk_geometry.values():
            intersection_id = geometry.get('intersection_id')
            if intersection_id is None:
                continue
            crosswalk_groups.setdefault(intersection_id, set()).add(
                (geometry.get('direction') or 'NS').upper())

        for intersection in self.intersections:
            phases = intersection.phases
            if not phases:
                continue
            groups = crosswalk_groups.get(intersection.id)
            if not groups:
                continue    # no crossing here: nothing depends on a red

            green = {(p.direction or '').upper() for p in phases
                     if (p.state or '').upper() == 'GREEN'}
            other = {(p.direction or '').upper() for p in phases
                     if (p.state or '').upper() != 'GREEN'}

            starved = sorted(g for g in groups
                             if green == {g} and not (other - {g}))
            if not starved:
                continue

            vehicle_group = next(iter(green))
            # A permanent-green duration is part of the same defect: left
            # in place, the cycle would take 9999 s to reach the phase
            # being added and the repair would change nothing observable.
            for phase in phases:
                if (phase.state or '').upper() == 'GREEN' and phase.duration > 120.0:
                    phase.duration = REPAIR_GREEN_S

            movements = self.intersection_movements.get(intersection.id, [])
            before = [(p.direction, p.state, p.duration) for p in phases]

            if not any((p.state or '').upper() == 'YELLOW'
                       and (p.direction or '').upper() == vehicle_group
                       for p in phases):
                intersection.add_phase(SignalPhase(
                    name="Yellow " + vehicle_group, duration=REPAIR_YELLOW_S,
                    state='YELLOW', direction=vehicle_group))
            intersection.add_phase(SignalPhase(
                name="Pedestrian", duration=REPAIR_PEDESTRIAN_S,
                state='RED', direction=PEDESTRIAN_PHASE_GROUP))

            self.signal_plan_repairs.append({
                'intersection_id': intersection.id,
                'starved_groups': starved,
                'vehicle_group': vehicle_group,
                'movements': len(movements),
                'phases_before': before,
                'phases_after': [(p.direction, p.state, p.duration)
                                 for p in intersection.phases],
            })

        if self.intergreen_repairs:
            total = sum(r['inserted'] for r in self.intergreen_repairs)
            print("   Inserted " + str(total) + " all-red clearance interval(s) "
                  "across " + str(len(self.intergreen_repairs))
                  + " junction(s) with no intergreen")
        if self.signal_plan_repairs:
            names = [r['intersection_id'] for r in self.signal_plan_repairs]
            print("   Repaired " + str(len(names)) + " signal plan(s) that "
                  "starved a pedestrian crossing: " + str(names))

    def get_lane_group(self, lane_id, intersection_id=None):
        """
        Resolve the NS/EW approach group for a lane.

        Given an intersection_id, the answer comes from that junction's real
        approach geometry (_build_approach_groups) — the movement this lane
        belongs to AT that junction, which is what its signal plan is built
        around.

        Without one, falls back to the parent road's own orientation (|dz|
        >= |dx| is NS). That fallback is for callers with no junction in
        hand; it describes a road, not an approach, and it cannot tell a
        bend from a crossing.

        Returns 'NS', 'EW', or None if the lane/road can't be resolved.
        """
        if intersection_id is not None:
            group = self.lane_approach_groups.get((intersection_id, lane_id))
            if group is not None:
                return group
        lane = self.get_lane(lane_id)
        if lane is None:
            return None
        road = self.get_road(lane.road_id)
        if road is None:
            return None
        dx = abs(road.end[0] - road.start[0])
        dz = abs(road.end[1] - road.start[1])
        return 'NS' if dz >= dx else 'EW'

    def get_road_length(self, road):
        """Straight-line length of a road's start->end segment, in metres.

        Memoised on the road object: road geometry is immutable once
        loaded, and this is called several times per vehicle per tick.
        """
        cached = getattr(road, '_length_m', None)
        if cached is not None:
            return cached
        dx = road.end[0] - road.start[0]
        dz = road.end[1] - road.start[1]
        length = math.hypot(dx, dz)
        try:
            road._length_m = length
        except AttributeError:
            pass
        return length

    def _build_indexes(self):
        """
        id -> object lookup tables for lanes, roads and sidewalks.

        These three getters are the hottest lookups in the whole engine:
        every vehicle resolves its pose, following gap, stop line, crossing
        band and clearance checks through them many times per tick, and each
        was a linear scan over the full list. Rebuilt once after load, so the
        index can never drift from the lists it indexes.
        """
        self._lane_index = {lane.id: lane for lane in self.lanes}
        self._road_index = {road.id: road for road in self.roads}
        self._sidewalk_index = {
            sw.get('id'): sw for sw in self.sidewalks if sw.get('id')
        }

    def get_lane(self, lane_id):
        """Get lane by ID"""
        index = getattr(self, '_lane_index', None)
        if index is not None:
            return index.get(lane_id)
        for lane in self.lanes:
            if lane.id == lane_id:
                return lane
        return None
    
    def get_road(self, road_id):
        """Get road by ID"""
        index = getattr(self, '_road_index', None)
        if index is not None:
            return index.get(road_id)
        for road in self.roads:
            if road.id == road_id:
                return road
        return None
    
    def get_intersection(self, intersection_id):
        """Get intersection by ID"""
        for intersection in self.intersections:
            if intersection.id == intersection_id:
                return intersection
        return None
    
    def get_spawn_point(self, spawn_id):
        """Get spawn point by ID"""
        for spawn in self.spawn_points:
            if spawn.id == spawn_id:
                return spawn
        return None
    
    def __repr__(self):
        return (f"RoadNetwork({len(self.roads)} roads, {len(self.lanes)} lanes, "
                f"{len(self.intersections)} intersections, {len(self.spawn_points)} spawns)")
