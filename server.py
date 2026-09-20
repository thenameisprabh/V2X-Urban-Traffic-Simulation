"""
KESKUSTORI V2X - Traffic Simulation Server
Production-ready FastAPI implementation
UPDATED: Fixed state serialization and road network endpoint
"""

import asyncio
import math
import time
import os
import sys
from pathlib import Path
from typing import Optional

# Windows consoles default stdout/stderr to cp1252, which can't encode the
# emoji used in startup/log prints below and crashes the process before it
# ever binds a port. Force UTF-8 so the server boots the same on every OS.
for _stream in (sys.stdout, sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        _reconfigure(encoding="utf-8", errors="replace")

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Add src to Python path
base_dir = Path(__file__).resolve().parent
src_path = base_dir / 'src'

# Support both direct module imports and package-style imports
sys.path.insert(0, str(base_dir))
if src_path.exists():
    sys.path.insert(0, str(src_path))

# Import simulation modules
try:
    from src.simulation_engine import SimulationEngine
    from src.road_network import RoadNetwork, polyline_point_at_fraction
    from src.prompt_parser import PromptParser
    from src.scenario_manager import ScenarioManager
    from src.metrics import MetricsAggregator
    from src.core.application import ApplicationContext
    from src.ai import ScenarioInterpreter
except ImportError as e:
    print(f"❌ CRITICAL: Import error: {e}")
    print("   Make sure these files exist in src/:")
    print("   - simulation_engine.py")
    print("   - road_network.py")
    print("   - prompt_parser.py")
    print("   - scenario_manager.py")
    print("   - metrics.py")
    sys.exit(1)

# ============================================================
# FASTAPI INITIALIZATION
# ============================================================

# Report of the most recent LiDAR pipeline run, or None when no scan
# has been ingested this session. /api/lidar/status then reports
# "scan_loaded": false rather than implying a dataset that is not there.
lidar_last_run = None

# The sensor manager for the most recent /api/sensors/sense call, or
# None. Rebuilt per request so a stale suite cannot report readings
# for vehicles that have since left the simulation.
sensor_manager = None

app = FastAPI(
    title="KESKUSTORI V2X",
    description="Traffic Simulation Engine",
    version="2.0"
)

# ============================================================
# MIDDLEWARE (CORS)
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# GLOBAL STATE
# ============================================================

road_network: Optional[RoadNetwork] = None
simulation_engine: Optional[SimulationEngine] = None
prompt_parser: Optional[PromptParser] = None
scenario_manager: Optional[ScenarioManager] = None
metrics_aggregator: Optional[MetricsAggregator] = None
app_context: Optional[ApplicationContext] = None
scenario_interpreter: Optional[ScenarioInterpreter] = None

SIMULATION_TICK_RATE = 60
DELTA_TIME = 1.0 / SIMULATION_TICK_RATE


def _raise_timer_resolution():
    """
    Ask Windows for 1 ms timer resolution, and report whether it was granted.

    This is the actual reason the loop could not hold 60 Hz, and it is not a
    simulation problem at all. Windows' default system timer granularity is
    15.6 ms, and every sleep -- including asyncio's -- rounds UP to it.
    Measured here: `await asyncio.sleep(0.005)` really slept 15.75 ms. With
    a ~12 ms tick that put the real period at ~18.6 ms (53.7 Hz) no matter
    how fast the engine itself ran, and shrinking the simulation to fit
    would have been optimising the wrong thing entirely. After
    timeBeginPeriod(1) the same sleep measures 5.92 ms and the loop paces
    correctly.

    Returns True if the resolution was raised (and so must be released with
    _restore_timer_resolution), False everywhere else -- on non-Windows
    platforms this is unnecessary and simply does nothing.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return ctypes.WinDLL("winmm").timeBeginPeriod(1) == 0
    except Exception as exc:
        print(f"   ⚠️  Could not raise timer resolution: {exc}")
        return False


def _restore_timer_resolution():
    """Release the 1 ms timer request (system-wide setting; always paired)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.WinDLL("winmm").timeEndPeriod(1)
    except Exception:
        pass


_timer_resolution_raised = False

is_running = False
simulation_task = None
speed_multiplier = 1.0

# ============================================================
# STARTUP EVENT
# ============================================================

@app.on_event("startup")
async def startup_event():
    """Initialize simulation on server startup"""
    global road_network, simulation_engine, prompt_parser, scenario_manager
    global metrics_aggregator, app_context, scenario_interpreter
    
    print("\n" + "="*70)
    print("🚀 KESKUSTORI V2X - TRAFFIC SIMULATION ENGINE v2.0")
    print("="*70)
    
    # Load road network
    print("\n📍 [STARTUP] Loading road network...")
    road_network = RoadNetwork()
    
    network_paths = [
        'data/maps/keskustori.json',
        'maps/keskustori.json',
        './keskustori.json',
    ]
    
    loaded = False
    for path in network_paths:
        if os.path.exists(path):
            print(f"   ✅ Found: {path}")
            try:
                road_network.load_from_json(path)
                loaded = True
                print(f"   ✅ Loaded: {len(road_network.roads)} roads")
                break
            except Exception as e:
                print(f"   ⚠️  Error loading {path}: {e}")
    
    if not loaded:
        print(f"   ⚠️  Road network file not found. Using empty network.")
    
    # Initialize core application context
    print("\n🎯 [STARTUP] Initializing application context...")
    app_context = ApplicationContext()
    app_context.boot()

    # Initialize simulation engine
    print("\n🎮 [STARTUP] Initializing simulation engine...")
    simulation_engine = SimulationEngine(road_network)
    
    # Initialize utilities
    print("📊 [STARTUP] Initializing utilities...")
    prompt_parser = PromptParser()
    scenario_manager = ScenarioManager()
    metrics_aggregator = MetricsAggregator()

    # AI scenario interpreter. Constructing it never fails and never blocks:
    # with no provider configured it reports itself unavailable and every
    # prompt is handled by the deterministic parser instead (see
    # src/ai/scenario_interpreter.py).
    scenario_interpreter = ScenarioInterpreter(
        fallback_parser=prompt_parser,
        road_network=road_network,
    )
    print(f"🧠 [STARTUP] AI scenario interpreter: {scenario_interpreter.describe()}")
    
    print("\n✅ [STARTUP] Server initialization complete")
    print("="*70)
    print(f"🌐 API available at http://localhost:8000/api")
    print(f"🎨 Dashboard available at http://localhost:8000")
    print("="*70 + "\n")

    # A 60 Hz loop needs a timer finer than Windows' 15.6 ms default -- see
    # _raise_timer_resolution for the measurement.
    global _timer_resolution_raised
    _timer_resolution_raised = _raise_timer_resolution()
    print(f"⏱️  [STARTUP] 1 ms timer resolution: "
          f"{'granted' if _timer_resolution_raised else 'not needed/unavailable'}")

    # ── Phase 9: auto-start simulation loop on boot ──────────────────────
    global is_running, simulation_task
    # Opening population.
    #
    # Sized against two measured limits rather than picked. The network is
    # 10.8 lane-km, so what lands inside the 300 m opening frame is roughly
    # 9% of whatever is spawned: at the previous 22 vehicles the frame
    # measured ZERO vehicles on the live server, which is the honest reason
    # the application "looked empty". At 70 it measures 6-10 vehicles and
    # 5-8 pedestrians moving through the square, which is what a 300 m
    # stretch of a small Nordic city centre actually looks like.
    #
    # The ceiling is the tick budget: the engine sustains ~104 Hz at 70
    # vehicles / 25 pedestrians (9.6 ms per tick against a 16.7 ms budget),
    # leaving real headroom for the HTTP server sharing this event loop.
    # 90 vehicles measured 72 Hz -- inside the budget but with almost none
    # to spare, so 70 is where this sits.
    spawned = simulation_engine.spawn_agents({
        "vehicles": 70,
        "pedestrians": 40,
        "vehicle_types": {"car": 58, "truck": 6, "bus": 6},
    })
    print(f"🚗 [STARTUP] Auto-spawned {spawned['vehicles']} vehicles, {spawned['pedestrians']} pedestrians")
    is_running = True
    simulation_task = asyncio.create_task(simulation_loop())
    print("▶️  [STARTUP] Simulation loop started automatically")
    # ─────────────────────────────────────────────────────────────────────

@app.on_event("shutdown")
async def shutdown_event():
    """Stop the loop and release the system-wide timer resolution request."""
    global is_running
    is_running = False
    if _timer_resolution_raised:
        _restore_timer_resolution()


# ============================================================
# HEALTH & INFO ENDPOINTS
# ============================================================

@app.get("/")
async def root():
    """Root endpoint - serves dashboard"""
    static_path = Path(__file__).parent / "static" / "index.html"
    if static_path.exists():
        return FileResponse(
            static_path,
            media_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    return JSONResponse({
        "status": "ok",
        "message": "KESKUSTORI V2X Traffic Simulation",
        "api": "http://localhost:8000/api"
    })

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse({
        "status": "ok",
        "service": "KESKUSTORI V2X",
        "version": "2.0",
        "timestamp": time.time()
    })

# ============================================================
# ROAD NETWORK ENDPOINT - NEW
# ============================================================

@app.get("/api/road-network")
async def get_road_network():
    """Get road network data for frontend rendering"""
    global road_network

    try:
        if road_network is None:
            return JSONResponse({
                "status": "error",
                "message": "Road network not initialized"
            }, status_code=500)

        # ------------------------------------------------------------------
        # Serialize road network
        # ------------------------------------------------------------------
        network_data = {
            "status": "ok",
            "roads": [],
            "intersections": [],
            "traffic_signals": [],
            "sidewalks": [],
            "crosswalks": [],
            "stop_lines": [],
            "spawn_points": [],
            "bounds": None,
            "metadata": {}
        }

        # ------------------------------------------------------------------
        # ROADS — preserve all existing fields, add lane width/speed/centerline
        # ------------------------------------------------------------------
        all_geometry_points = []  # collect for bounds computation

        if hasattr(road_network, 'roads'):
            for i, road in enumerate(road_network.roads):
                geometry = getattr(road, 'geometry', [
                    getattr(road, 'start', [0, 0]),
                    getattr(road, 'end', [0, 0])
                ])

                # Collect every point for bounds
                for pt in geometry:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        all_geometry_points.append(pt)

                lanes = []
                for lane in getattr(road, 'lanes', []):
                    centerline = getattr(lane, 'centerline', None)
                    # Normalise centerline — accept list of lists or list of tuples
                    if centerline is not None and not isinstance(centerline, list):
                        centerline = None

                    lanes.append({
                        # --- existing fields (unchanged) ---
                        "id":        getattr(lane, 'id', ''),
                        "road_id":   getattr(lane, 'road_id', ''),
                        "direction": getattr(lane, 'direction', ''),
                        # --- new fields ---
                        "width":       getattr(lane, 'width', 3.5),
                        "speed_limit": getattr(lane, 'speed_limit', 0),
                        "centerline":  centerline if centerline is not None else []
                    })

                network_data["roads"].append({
                    # --- existing fields (unchanged) ---
                    "id":       getattr(road, 'id', f"road_{i}"),
                    "name":     getattr(road, 'name', ''),
                    "geometry": geometry,
                    "lanes":    lanes,
                    # --- new fields ---
                    "speed_limit": getattr(road, 'speed_limit', 0),
                    "type":        getattr(road, 'type', '')
                })

        # ------------------------------------------------------------------
        # INTERSECTIONS — preserve existing fields, add lanes + signal link
        # ------------------------------------------------------------------
        if hasattr(road_network, 'intersections'):
            for i, intersection in enumerate(road_network.intersections):
                pos = getattr(intersection, 'position', [0, 0])

                network_data["intersections"].append({
                    # --- existing fields (unchanged) ---
                    "id":  getattr(intersection, 'id', f"intersection_{i}"),
                    "pos": pos,
                    "x":   pos[0] if len(pos) > 0 else 0,
                    "z":   pos[1] if len(pos) > 1 else 0,
                    # --- new fields ---
                    "signal_id":      getattr(intersection, 'traffic_signal_id', None),
                    "incoming_lanes": getattr(intersection, 'incoming_lanes', []),
                    "outgoing_lanes": getattr(intersection, 'outgoing_lanes', [])
                })

        # ------------------------------------------------------------------
        # TRAFFIC SIGNALS — split into one entry per approach group (NS/EW)
        # for signals linked to an intersection, so each approach's light
        # can be identified and rendered independently. Signals with no
        # linked intersection are passed through unchanged.
        # ------------------------------------------------------------------
        if hasattr(road_network, 'traffic_signals'):
            signal_to_intersection_geo = {
                getattr(intersection, "traffic_signal_id", None): intersection.id
                for intersection in getattr(road_network, "intersections", [])
                if getattr(intersection, "traffic_signal_id", None)
            }
            for i, signal in enumerate(road_network.traffic_signals):
                is_dict = isinstance(signal, dict)
                signal_id    = getattr(signal, 'id',    signal.get('id',    f"signal_{i}"))  if is_dict else getattr(signal, 'id',    f"signal_{i}")
                signal_pos   = getattr(signal, 'pos',   signal.get('pos',   [0, 0]))         if is_dict else getattr(signal, 'pos',   [0, 0])
                signal_state = getattr(signal, 'state', signal.get('state', 'RED'))          if is_dict else getattr(signal, 'state', 'RED')

                if signal_id in signal_to_intersection_geo:
                    for group in ("NS", "EW"):
                        network_data["traffic_signals"].append({
                            "id":        f"{signal_id}_{group}",
                            "pos":       signal_pos,
                            "state":     signal_state,
                            "direction": group,
                        })
                else:
                    network_data["traffic_signals"].append({
                        "id":    signal_id,
                        "pos":   signal_pos,
                        "state": signal_state
                    })

        # ------------------------------------------------------------------
        # SIDEWALKS
        # ------------------------------------------------------------------
        if hasattr(road_network, 'sidewalks'):
            for i, sw in enumerate(road_network.sidewalks):
                is_dict = isinstance(sw, dict)
                sw_id = (sw.get('id', f"sidewalk_{i}") if is_dict
                         else getattr(sw, 'id', f"sidewalk_{i}"))
                entry = {
                    "id":       sw_id,
                    "geometry": (sw.get('geometry', [])              if is_dict else getattr(sw, 'geometry', [])),
                    "width":    (sw.get('width',    2.0)             if is_dict else getattr(sw, 'width',    2.0))
                }
                # `paved_segments` are the stretches that are genuinely
                # footway rather than carriageway — the same stretches the
                # simulation places and walks pedestrians on. Without them
                # the renderer paints every sidewalk straight through every
                # junction it crosses (see
                # RoadNetwork.sidewalk_paved_segments).
                try:
                    entry["paved_segments"] = road_network.sidewalk_paved_segments(sw_id)
                except Exception as exc:
                    print(f"   ⚠️  sidewalk mask failed for {sw_id}: {exc}")
                network_data["sidewalks"].append(entry)

        # ------------------------------------------------------------------
        # CROSSWALKS
        # ------------------------------------------------------------------
        # `a`/`b` are the two kerb points a pedestrian actually walks
        # between, resolved by RoadNetwork._build_crosswalk_geometry from
        # the real sidewalk network. Sending them lets the renderer draw
        # the zebra exactly where crossing pedestrians will be, instead of
        # re-deriving a span from road proximity and drifting from it.
        if hasattr(road_network, 'crosswalks'):
            crosswalk_geometry = getattr(road_network, 'crosswalk_geometry', {}) or {}
            for i, cw in enumerate(road_network.crosswalks):
                is_dict = isinstance(cw, dict)
                cw_id = (cw.get('id', f"crosswalk_{i}") if is_dict
                         else getattr(cw, 'id', f"crosswalk_{i}"))
                geom = crosswalk_geometry.get(cw_id) or {}
                network_data["crosswalks"].append({
                    "id":        cw_id,
                    "pos":       (cw.get('pos',        [0, 0])          if is_dict else getattr(cw, 'pos',        [0, 0])),
                    "signal_id": (cw.get('signal_id',  None)            if is_dict else getattr(cw, 'signal_id',  None)),
                    "direction": (cw.get('direction',  'NS')            if is_dict else getattr(cw, 'direction',  'NS')),
                    "road_id":   (cw.get('road_id',    None)            if is_dict else getattr(cw, 'road_id',    None)),
                    "kind":      (cw.get('kind',       'junction')      if is_dict else getattr(cw, 'kind',       'junction')),
                    "a":         geom.get('a'),
                    "b":         geom.get('b'),
                })

        # ------------------------------------------------------------------
        # STOP LINES — the REAL positions vehicles stop at
        #
        # RoadNetwork._build_lane_stops decides where each approach's stop
        # line is, including pulling it back behind a pedestrian crossing on
        # that approach. Publishing those exact positions means the painted
        # stop line on the map is the same line the simulation enforces —
        # the renderer no longer re-derives one from a fixed setback that
        # could (and did) land on top of the zebra.
        # ------------------------------------------------------------------
        if hasattr(road_network, 'lane_stops'):
            for lane_id, entries in road_network.lane_stops.items():
                lane = road_network.get_lane(lane_id)
                if lane is None or len(getattr(lane, 'centerline', []) or []) < 2:
                    continue
                for intersection_id, t in entries:
                    point = polyline_point_at_fraction(lane.centerline, t)
                    # Tangent from a short step along the lane, so the drawn
                    # bar is perpendicular to the direction of travel.
                    ahead = polyline_point_at_fraction(lane.centerline, min(1.0, t + 0.002))
                    behind = polyline_point_at_fraction(lane.centerline, max(0.0, t - 0.002))
                    heading = math.atan2(ahead[1] - behind[1], ahead[0] - behind[0])
                    network_data["stop_lines"].append({
                        "lane_id":         lane_id,
                        "intersection_id": intersection_id,
                        "pos":             [round(point[0], 3), round(point[1], 3)],
                        "heading":         round(heading, 5),
                        "width":           getattr(lane, 'width', 3.5),
                    })

        # ------------------------------------------------------------------
        # SPAWN POINTS
        # ------------------------------------------------------------------
        if hasattr(road_network, 'spawn_points'):
            for i, sp in enumerate(road_network.spawn_points):
                is_dict = isinstance(sp, dict)
                network_data["spawn_points"].append({
                    "id":      (sp.get('id',      f"spawn_{i}") if is_dict else getattr(sp, 'id',      f"spawn_{i}")),
                    "lane_id": (sp.get('lane_id', '')           if is_dict else getattr(sp, 'lane_id', '')),
                    "type":    (sp.get('type',    'vehicle')    if is_dict else getattr(sp, 'type',    'vehicle')),
                    "offset":  (sp.get('offset',  0)            if is_dict else getattr(sp, 'offset',  0))
                })

        # ------------------------------------------------------------------
        # BOUNDS — compute from geometry if not stored on the road_network
        # ------------------------------------------------------------------
        stored_bounds = getattr(road_network, 'bounds', None)
        if stored_bounds:
            # Trust whatever the backend has stored
            network_data["bounds"] = {
                "min_x": getattr(stored_bounds, 'min_x', stored_bounds.get('min_x', 0) if isinstance(stored_bounds, dict) else 0),
                "max_x": getattr(stored_bounds, 'max_x', stored_bounds.get('max_x', 0) if isinstance(stored_bounds, dict) else 0),
                "min_z": getattr(stored_bounds, 'min_z', stored_bounds.get('min_z', 0) if isinstance(stored_bounds, dict) else 0),
                "max_z": getattr(stored_bounds, 'max_z', stored_bounds.get('max_z', 0) if isinstance(stored_bounds, dict) else 0)
            }
        elif all_geometry_points:
            # Derive bounds from collected road geometry points
            xs = [pt[0] for pt in all_geometry_points]
            zs = [pt[1] for pt in all_geometry_points]
            padding = 50  # metres — gives the renderer breathing room at edges
            network_data["bounds"] = {
                "min_x": min(xs) - padding,
                "max_x": max(xs) + padding,
                "min_z": min(zs) - padding,
                "max_z": max(zs) + padding
            }
        else:
            # Absolute fallback — matches Keskustori map known extents
            network_data["bounds"] = {
                "min_x": -100,
                "max_x":  800,
                "min_z": -300,
                "max_z":  800
            }

        # ------------------------------------------------------------------
        # METADATA
        # ------------------------------------------------------------------
        if hasattr(road_network, 'metadata'):
            network_data["metadata"] = road_network.metadata

        return JSONResponse(network_data)

    except Exception as e:
        print(f"❌ [ERROR] get_road_network: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)


# ============================================================
# STATE ENDPOINTS - IMPROVED SERIALIZATION
# ============================================================

@app.get("/api/state")
async def get_state():
    """Get current simulation state with proper serialization"""
    global simulation_engine, road_network
    
    try:
        if simulation_engine is None:
            return JSONResponse({
                "status": "error",
                "message": "Simulation engine not initialized",
                "tick": 0,
                "vehicles": [],
                "intersections": [],
                "traffic_lights": [],
                "roads": [],
                "lanes": []
            }, status_code=500)
        
        # Get raw state from engine
        raw_state = simulation_engine.get_state()

        # Ensure proper format
        state = {
            "status": "ok",
            "tick": raw_state.get("tick", 0),
            "vehicles": [],
            "intersections": [],
            "traffic_lights": raw_state.get("traffic_lights", []),
            "roads": [],
            "lanes": [],
            "weather": raw_state.get("weather", {}),
            "time_of_day": raw_state.get("time_of_day", 12),
            "messages": raw_state.get("messages", [])
        }

        # Populate traffic lights from the road network's static signal list
        # (id/pos are geometry and don't change), but source "state" live from
        # the IntersectionManager, which is the source of truth for signal
        # phases. Signals are matched to intersections via traffic_signal_id.
        if road_network is not None and hasattr(road_network, "traffic_signals"):
            signal_to_intersection = {
                getattr(intersection, "traffic_signal_id", None): intersection.id
                for intersection in getattr(road_network, "intersections", [])
                if getattr(intersection, "traffic_signal_id", None)
            }

            traffic_lights = []
            for idx, signal in enumerate(road_network.traffic_signals):
                if isinstance(signal, dict):
                    signal_id = signal.get("id", f"signal_{idx}")
                    signal_pos = signal.get("pos", [0, 0])
                    signal_state = signal.get("state", "RED")
                else:
                    signal_id = getattr(signal, "id", f"signal_{idx}")
                    signal_pos = getattr(signal, "pos", [0, 0])
                    signal_state = getattr(signal, "state", "RED")

                intersection_id = signal_to_intersection.get(signal_id)
                if intersection_id is not None:
                    # Split into one entry per approach group so NS and EW
                    # never collapse onto a single shared state.
                    for group in ("NS", "EW"):
                        group_state = simulation_engine.intersection_manager.get_signal_state(
                            intersection_id, group
                        )
                        traffic_lights.append({
                            "id": f"{signal_id}_{group}",
                            "pos": signal_pos if isinstance(signal_pos, (list, tuple)) else [0, 0],
                            "state": group_state or "RED",
                            "direction": group,
                        })
                else:
                    traffic_lights.append({
                        "id": signal_id or f"signal_{idx}",
                        "pos": signal_pos if isinstance(signal_pos, (list, tuple)) else [0, 0],
                        "state": signal_state or "RED",
                    })

            if traffic_lights:
                state["traffic_lights"] = traffic_lights

        # Populate map data from road network for legacy UI
        if road_network is not None:
            state["roads"] = [
                {
                    "id": getattr(road, 'id', f'road_{idx}'),
                    "name": getattr(road, 'name', ''),
                    "start": {
                        "x": road.start[0] if isinstance(road.start, (list, tuple)) and len(road.start) >= 2 else 0,
                        "z": road.start[1] if isinstance(road.start, (list, tuple)) and len(road.start) >= 2 else 0
                    },
                    "end": {
                        "x": road.end[0] if isinstance(road.end, (list, tuple)) and len(road.end) >= 2 else 0,
                        "z": road.end[1] if isinstance(road.end, (list, tuple)) and len(road.end) >= 2 else 0
                    },
                    "geometry": [
                        {"x": point[0], "z": point[1]}
                        for point in getattr(road, 'geometry', [])
                        if isinstance(point, (list, tuple)) and len(point) >= 2
                    ]
                }
                for idx, road in enumerate(road_network.roads)
            ]
            state["intersections"] = [
                {
                    "id": getattr(intersection, 'id', f'intersection_{idx}'),
                    "pos": getattr(intersection, 'position', [0, 0]),
                    "x": getattr(intersection, 'position', [0, 0])[0],
                    "z": getattr(intersection, 'position', [0, 0])[1]
                }
                for idx, intersection in enumerate(road_network.intersections)
            ]
            state["lanes"] = [
                {
                    "id": getattr(lane, 'id', ''),
                    "road_id": getattr(lane, 'road_id', ''),
                    "direction": getattr(lane, 'direction', ''),
                    "centerline": [
                        {"x": point[0], "z": point[1]}
                        for point in getattr(lane, 'centerline', [])
                        if isinstance(point, (list, tuple)) and len(point) >= 2
                    ]
                }
                for lane in road_network.lanes
            ]
        else:
            state["roads"] = raw_state.get("roads", [])
            state["intersections"] = raw_state.get("intersections", [])
            state["lanes"] = raw_state.get("lanes", [])
        
        # Serialize vehicles with proper format
        if "vehicles" in raw_state and isinstance(raw_state["vehicles"], list):
            for vehicle in raw_state["vehicles"]:
                try:
                    # Handle different position formats
                    if isinstance(vehicle.get("pos"), (list, tuple)) and len(vehicle["pos"]) >= 2:
                        pos = [float(vehicle["pos"][0]), float(vehicle["pos"][1])]
                    elif isinstance(vehicle.get("pos"), dict):
                        pos = [float(vehicle["pos"].get("x", 0)), float(vehicle["pos"].get("z", 0))]
                    else:
                        pos = [0, 0]
                    
                    # Build vehicle data
                    vehicle_data = {
                        "uid": vehicle.get("uid", vehicle.get("id", -1)),
                        "id": vehicle.get("id", vehicle.get("uid", -1)),
                        "type": vehicle.get("type", "car"),
                        "lane_id": vehicle.get("lane_id", ""),
                        "pos": pos,
                        "x": pos[0],
                        "z": pos[1],
                        "rotation": float(vehicle.get("rotation", 0)),
                        "speed": float(vehicle.get("speed", 0)),
                        "speed_mps": float(vehicle.get("speed_mps", 0)),
                        "is_emergency": bool(vehicle.get("is_emergency", False))
                    }
                    # Pedestrian FSM state (WAITING/CROSSING/etc, see
                    # SimulationEngine.get_state()) was computed every tick
                    # but dropped here before reaching any client -- no
                    # consumer could ever see it. Only present on
                    # pedestrian entries, matching the raw engine payload.
                    if "ped_state" in vehicle:
                        vehicle_data["ped_state"] = vehicle["ped_state"]
                    # Live V2X response state — which vehicles are currently
                    # slowed BECAUSE of a message they received this tick.
                    # This is what lets the map mark the same vehicles the
                    # V2X event panel names (see SimulationEngine
                    # ._record_v2x_responses).
                    if vehicle.get("yielding"):
                        vehicle_data["yielding"] = True
                        vehicle_data["yield_reason"] = vehicle.get("yield_reason")
                    state["vehicles"].append(vehicle_data)
                except Exception as e:
                    print(f"⚠️  Warning: Could not serialize vehicle: {e}")
                    continue

        return JSONResponse(state)
    
    except Exception as e:
        print(f"❌ [ERROR] get_state: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse({
            "status": "error",
            "message": str(e),
            "type": type(e).__name__
        }, status_code=500)

# ============================================================
# METRICS ENDPOINT
# ============================================================

@app.get("/api/metrics")
async def get_metrics():
    """
    Real simulation metrics — see SimulationEngine.get_metrics() for how
    every field is derived from actual engine state. Nothing here is
    randomised; PDR/latency are honestly scoped to what this simulation
    actually models (see that method's docstring).
    """
    global simulation_engine

    try:
        if simulation_engine is None:
            return JSONResponse({
                "status": "error",
                "message": "Simulation engine not initialized"
            }, status_code=500)

        m = simulation_engine.get_metrics()

        return JSONResponse({
            "status":           "ok",
            "timestamp":        time.time(),
            "simulation_time":  m["simulation_time"],
            "simulation_ticks": m["simulation_ticks"],
            # Wall-clock rate the loop is actually achieving right now (see
            # simulation_loop). null when nothing is pacing the engine.
            "tick_rate_hz":     m.get("tick_rate_hz"),
            "vehicles":         m["vehicles"],
            "pedestrians":      m["pedestrians"],
            "v2x":              m["v2x"],
            "safety":           m["safety"],
            # Live environmental conditions and the factors they are
            # scaling. Present even when clear, where every factor is
            # exactly 1.0 -- see src/conditions/weather.py.
            "weather":          m.get("weather", {}),
            # Tolerated rather than required: an engine build without the
            # emergency-mission model still serves metrics instead of 500ing
            # the whole endpoint over one absent section.
            "emergency":        m.get("emergency", {
                "active_missions": 0, "total_missions": 0, "missions": [],
            }),
        })

    except Exception as e:
        print(f"❌ [ERROR] get_metrics: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

# ============================================================
# SIMULATION CONTROL ENDPOINTS
# ============================================================
@app.post("/api/simulation/start")
async def start_simulation(request: Request):
    """Start simulation"""
    global is_running, simulation_task, scenario_manager, simulation_engine

    try:
        if simulation_engine is None:
            return JSONResponse({
                "status": "error",
                "message": "Simulation engine not initialized"
            }, status_code=500)

        request_data = {}
        try:
            request_data = await request.json()
        except Exception:
            request_data = {}

        vehicle_count = int(request_data.get('vehicle_count', 10) or 10)
        pedestrian_count = int(request_data.get('pedestrian_count', 10) or 10)
        scenario_name = request_data.get('scenario')

        spawned = {"total": 0, "vehicles": 0, "pedestrians": 0}
        if scenario_name and scenario_manager is not None:
            scenario_config = scenario_manager.get_scenario(scenario_name)
            spawned = simulation_engine.spawn_agents(scenario_config)
        else:
            spawned = simulation_engine.spawn_agents({
                "vehicles": vehicle_count,
                "pedestrians": pedestrian_count,
            })

        if not is_running:
            is_running = True
            simulation_task = asyncio.create_task(simulation_loop())

        print(f"▶️  [SIM] Simulation started, spawned {spawned['total']} vehicles")

        return JSONResponse({
            "status": "ok",
            "message": "Simulation started",
            "spawned": spawned
        })

    except Exception as e:
        print(f"❌ [ERROR] start_simulation: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)


@app.post("/api/simulation/reset")
async def reset_simulation():
    """Reset simulation and restart the loop cleanly."""
    global simulation_engine, is_running, simulation_task

    try:
        is_running = False

        if simulation_task is not None and not simulation_task.done():
            simulation_task.cancel()
            try:
                await simulation_task
            except asyncio.CancelledError:
                pass
            finally:
                simulation_task = None

        if simulation_engine:
            simulation_engine.clear()
            simulation_engine.tick = 0
            simulation_engine._msg_counter = 0

        if simulation_engine is None:
            return JSONResponse({
                "status": "error",
                "message": "Simulation engine not initialized"
            }, status_code=500)

        is_running = True
        simulation_task = asyncio.create_task(simulation_loop())

        print("🔄 [SIM] Simulation reset and loop restarted")

        return JSONResponse({
            "status": "ok",
            "message": "Simulation reset"
        })

    except Exception as e:
        print(f"❌ [ERROR] reset_simulation: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)


@app.post("/api/simulation/pause")
async def pause_simulation():
    """Pause the simulation loop in place — engine state is left untouched
    (unlike reset), so resuming continues exactly where it left off."""
    global is_running, simulation_task

    is_running = False
    if simulation_task is not None and not simulation_task.done():
        simulation_task.cancel()
        try:
            await simulation_task
        except asyncio.CancelledError:
            pass
        finally:
            simulation_task = None

    print("⏸️  [SIM] Simulation paused")
    return JSONResponse({"status": "ok", "message": "Simulation paused"})


@app.post("/api/simulation/resume")
async def resume_simulation():
    """Resume the simulation loop from its current engine state."""
    global is_running, simulation_task, simulation_engine

    if simulation_engine is None:
        return JSONResponse({
            "status": "error",
            "message": "Simulation engine not initialized"
        }, status_code=500)

    if not is_running:
        is_running = True
        simulation_task = asyncio.create_task(simulation_loop())

    print("▶️  [SIM] Simulation resumed")
    return JSONResponse({"status": "ok", "message": "Simulation resumed"})


@app.post("/api/simulation/speed")
async def set_simulation_speed(request: Request):
    """Set the simulation's real-time speed multiplier (0.25x-8x). Actually
    scales how much sim-time each engine tick advances — not just a display
    number — so vehicles/lights/pedestrians genuinely run faster or slower."""
    global speed_multiplier

    try:
        data = await request.json()
        multiplier = float(data.get("multiplier", 1.0))
    except Exception:
        return JSONResponse({
            "status": "error",
            "message": "Body must be JSON with a numeric 'multiplier'"
        }, status_code=400)

    speed_multiplier = max(0.25, min(multiplier, 8.0))
    return JSONResponse({"status": "ok", "multiplier": speed_multiplier})

# ============================================================
# AGENT SPAWN ENDPOINTS
# ============================================================

@app.post("/api/spawn")
async def spawn_agents(request: Request):
    """Spawn agents from JSON config"""
    global simulation_engine, prompt_parser, is_running, simulation_task
    
    try:
        data = await request.json()
        prompt = data.get('prompt', '')
        
        if not prompt:
            return JSONResponse({
                "status": "error",
                "message": "Prompt is required"
            }, status_code=400)
        
        if prompt_parser is None or simulation_engine is None:
            return JSONResponse({
                "status": "error",
                "message": "Server not initialized"
            }, status_code=500)
        
        print(f"\n📤 [SPAWN] Request: '{prompt}'")
        
        config = prompt_parser.parse(prompt)
        print(f"   Parsed: {config}")
        
        spawned = simulation_engine.spawn_agents(config)

        # Auto-start simulation loop if not already running
        if not is_running:
            is_running = True
            simulation_task = asyncio.create_task(simulation_loop())
            print("▶️  [SPAWN] Auto-started simulation loop")

        print(f"   ✅ Spawned: {spawned['total']} total")

        return JSONResponse({
            "status": "ok",
            "message": f"Spawned {spawned['total']} agents",
            "spawned": spawned
        })

    
    except Exception as e:
        print(f"❌ [ERROR] spawn_agents: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

@app.post("/api/clear")
async def clear_simulation():
    """Clear all agents"""
    global simulation_engine
    
    try:
        if simulation_engine is None:
            return JSONResponse({
                "status": "error",
                "message": "Simulation engine not initialized"
            }, status_code=500)
        simulation_engine.clear()
        print("🗑️  [SIM] Simulation cleared")
        
        return JSONResponse({
            "status": "ok",
            "message": "Simulation cleared"
        })
    
    except Exception as e:
        print(f"❌ [ERROR] clear_simulation: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

# ============================================================
# PROMPT / AI SCENARIO ENDPOINTS
# ============================================================

@app.get("/api/ai/status")
async def ai_status():
    """
    What the AI layer is and whether it is live right now.

    Reported honestly: with no provider configured this says so, and says
    that prompts are handled by the deterministic parser. The UI shows this
    verbatim rather than implying an AI is running when none is.
    """
    global scenario_interpreter

    if scenario_interpreter is None:
        return JSONResponse({"status": "error",
                             "message": "Interpreter not initialized"},
                            status_code=500)
    return JSONResponse({"status": "ok", **scenario_interpreter.describe()})


# ============================================================
# LiDAR ENVIRONMENT RECONSTRUCTION
# ============================================================

@app.get("/api/lidar/status")
async def lidar_status():
    """
    What the LiDAR subsystem is, and what it has actually done.

    Reported the same way /api/ai/status reports the AI layer: if no scan
    has been ingested this session, this says so plainly rather than
    showing a dataset that is not loaded. `last_run` is the real report
    from the last pipeline run, or null.
    """
    try:
        from src.lidar import SUPPORTED_EXTENSIONS
        from src.lidar.loaders import UNSUPPORTED_EXTENSIONS
        available = True
        reason = None
    except ImportError as error:              # numpy missing
        SUPPORTED_EXTENSIONS, UNSUPPORTED_EXTENSIONS = (), {}
        available = False
        reason = str(error)

    run = lidar_last_run
    return JSONResponse({
        "status":     "ok",
        "available":  available,
        "reason":     reason,
        "supported_formats":   list(SUPPORTED_EXTENSIONS),
        "unsupported_formats": dict(UNSUPPORTED_EXTENSIONS),
        "scan_loaded": run is not None,
        "dataset":     (run or {}).get("source"),
        "synthetic":   (run or {}).get("synthetic"),
        "point_count": (run or {}).get("points_in"),
        "objects":     (run or {}).get("objects"),
        "objects_by_class": (run or {}).get("objects_by_class"),
        "road_graph":  (run or {}).get("road_graph"),
        "map_status":  (run or {}).get("map_status"),
        "notes":       (run or {}).get("notes", []),
        "last_run":    run,
    })


@app.post("/api/lidar/scan")
async def lidar_scan(request: Request):
    """
    Ingest a point cloud and reconstruct an environment from it.

    Body (all optional):
        {"path": "scans/site.pcd"}       a point-cloud file on disk, or
        {"seed": 7, "density": 4.0}      a synthetic scan of the current
                                          map and its live traffic state
        {"config": {...}}                PipelineConfig overrides

    The reconstruction NEVER touches the running simulation or its map. It
    produces a candidate map, validated and reported, and that is all.
    """
    global lidar_last_run, simulation_engine

    try:
        from src.lidar import (PipelineConfig, build_candidate_map,
                               load_point_cloud, run_pipeline,
                               validate_candidate_map)
        from src.lidar.synthetic import (generate_from_map,
                                         pedestrians_from_engine,
                                         vehicles_from_engine)
    except ImportError as error:
        return JSONResponse({"status": "error",
                             "message": f"LiDAR subsystem unavailable: {error}"},
                            status_code=503)

    try:
        body = await request.json()
    except Exception:
        body = {}

    config = PipelineConfig(**(body.get("config") or {}))
    truth = None

    try:
        if body.get("path"):
            path = Path(body["path"])
            if not path.is_absolute():
                path = base_dir / path
            # Keep file reads inside the project: an API that will read any
            # path on the host is a different kind of feature.
            resolved = path.resolve()
            if base_dir.resolve() not in resolved.parents:
                return JSONResponse(
                    {"status": "error",
                     "message": "path must be inside the project directory"},
                    status_code=400)
            cloud = load_point_cloud(resolved)
        else:
            if simulation_engine is None or road_network is None:
                return JSONResponse({"status": "error",
                                     "message": "simulation not initialized"},
                                    status_code=500)
            vehicles = vehicles_from_engine(simulation_engine)
            pedestrians = pedestrians_from_engine(simulation_engine)
            cloud, truth = generate_from_map(
                road_network,
                seed=int(body.get("seed", 0)),
                ground_density=float(body.get("density", 4.0)),
                range_noise_m=float(body.get("noise", 0.02)),
                dropout=float(body.get("dropout", 0.0)),
                vehicles=vehicles, pedestrians=pedestrians,
                area=body.get("area"))

        result = run_pipeline(cloud, config)
        candidate, build_report = build_candidate_map(result.environment)
        map_validation = (validate_candidate_map(candidate) if candidate
                          else {"valid": False,
                                "problems": ["no candidate produced"]})

        scored = None
        if truth is not None:
            from src.lidar.validation import validate as validate_environment
            scored = validate_environment(
                result, truth,
                expected_junctions=len(road_network.intersections))

        environment = result.environment.summary()
        lidar_last_run = {
            "source":      cloud.source,
            "synthetic":   bool(cloud.meta.get("generator")),
            "points_in":   result.report["points_in"],
            "objects":     result.report["objects"],
            "objects_by_class": environment["objects_by_class"],
            "road_graph":  environment.get("road_graph"),
            "notes":       environment["notes"],
            "elapsed_s":   result.report["elapsed_s"],
            "map_status": {
                "candidate_built":  candidate is not None,
                "roads":            build_report.get("roads"),
                "intersections":    build_report.get("intersections"),
                "structurally_valid": map_validation.get("valid"),
                "connected":        map_validation.get("connected"),
                "usable_for_simulation": map_validation.get("usable_for_simulation"),
                "usable_reason":    map_validation.get("usable_reason"),
                "authoritative_map_untouched": True,
            },
            "accuracy":    (scored or {}).get("headline"),
        }

        return JSONResponse({
            "status":      "ok",
            "report":      result.report,
            "environment": environment,
            "objects":     [obj.to_dict() for obj in result.objects][:200],
            "candidate_map": {"build": build_report,
                              "validation": map_validation},
            "accuracy":    scored,
            "summary":     lidar_last_run,
        })
    except FileNotFoundError as error:
        return JSONResponse({"status": "error",
                             "message": f"no such file: {error}"},
                            status_code=404)
    except Exception as error:
        print(f"[ERROR] lidar_scan: {error}")
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=500)


@app.post("/api/scenario/prompt")
async def run_prompt_scenario(request: Request):
    """
    The natural-language scenario pipeline, end to end:

        prompt -> ScenarioInterpreter (AI, or deterministic fallback)
               -> ScenarioRequest      (schema-validated)
               -> ScenarioManager      (deterministic execution)
               -> SimulationEngine     (observable result)

    The response reports which interpretation path ran, the exact structured
    scenario that was produced, and the list of actions that were actually
    performed on the engine. Nothing in that list is a message written for
    display: each entry corresponds to an engine call that happened.

    Body: {"prompt": "..."}
    """
    global scenario_interpreter, scenario_manager, simulation_engine
    global is_running, simulation_task

    if scenario_interpreter is None or scenario_manager is None or simulation_engine is None:
        return JSONResponse({"status": "error", "message": "Server not initialized"},
                            status_code=500)

    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"status": "error",
                             "message": "Body must be JSON with a 'prompt' field"},
                            status_code=400)

    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"status": "error", "message": "Prompt is required"},
                            status_code=400)

    print(f"🧠 [PROMPT] {prompt!r}")

    try:
        interpretation = scenario_interpreter.interpret(prompt)
    except ValueError as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=400)

    print(f"   interpreted via {interpretation.source}: {interpretation.scenario.summary()}")

    result = scenario_manager.execute(interpretation.scenario, simulation_engine)

    if result.get("status") != "ok":
        return JSONResponse({
            "status": "error",
            "message": result.get("message", "Scenario execution failed"),
            "known_locations": result.get("known_locations"),
            "interpretation": interpretation.to_dict(),
        }, status_code=400)

    if not is_running:
        is_running = True
        simulation_task = asyncio.create_task(simulation_loop())

    return JSONResponse({
        "status":         "ok",
        "prompt":         prompt,
        "interpretation": interpretation.to_dict(),
        "result":         result,
    })


# ============================================================
# V2X CAUSAL EVENT ENDPOINTS
# ============================================================

# ============================================================
# ENVIRONMENTAL CONDITIONS
# ============================================================

@app.get("/api/weather")
async def weather_status():
    """
    Live weather, exactly what it is scaling, and what it deliberately
    does not model. See src/conditions/weather.py.
    """
    global simulation_engine
    try:
        from src.conditions import describe_conditions
    except ImportError as error:
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=503)
    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)
    return JSONResponse({
        "status":    "ok",
        "current":   simulation_engine.weather.to_dict(),
        "available": describe_conditions(),
    })


@app.post("/api/weather")
async def set_weather(request: Request):
    """
    Set the weather.

    Body: {"condition": "rain", "intensity": 0.8}

    An unknown condition falls back to clear rather than erroring, and the
    response says what was actually applied, so a caller can never assume
    a condition that is not running.
    """
    global simulation_engine
    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)
    try:
        body = await request.json()
    except Exception:
        body = {}
    condition = body.get("condition", "clear")
    try:
        intensity = float(body.get("intensity", 1.0))
    except (TypeError, ValueError):
        intensity = 1.0

    applied = simulation_engine.set_weather(condition, intensity)
    payload = applied.to_dict()
    return JSONResponse({
        "status":    "ok",
        "requested": {"condition": condition, "intensity": intensity},
        "applied":   payload,
        "changed":   payload["condition"] == str(condition).lower(),
    })


# ============================================================
# V2X CHANNEL
# ============================================================

@app.get("/api/v2x/channel")
async def v2x_channel_status():
    """The V2X channel's configuration and what it actually delivered."""
    global simulation_engine
    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)
    return JSONResponse({"status": "ok",
                         **simulation_engine.v2x_channel.describe()})


@app.post("/api/v2x/channel")
async def configure_v2x_channel(request: Request):
    """
    Reconfigure the V2X channel.

    Body: any subset of ChannelConfig's fields, e.g.
        {"enabled": false}
        {"packet_loss": 0.2, "latency_ms": 50}

    With `enabled: false`, V2X-mediated behaviour falls back to a
    perception range rather than disappearing — a driver without V2X still
    sees the ambulance in front of them. See src/v2x_channel.py.
    """
    global simulation_engine
    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        applied = simulation_engine.configure_v2x(body)
    except TypeError as error:
        return JSONResponse({"status": "error",
                             "message": f"unknown channel setting: {error}"},
                            status_code=400)
    return JSONResponse({"status": "ok", "applied": applied.to_dict(),
                         **simulation_engine.v2x_channel.describe()})


# ============================================================
# SENSORS
# ============================================================

@app.get("/api/sensors")
async def sensors_status():
    """
    What the sensor layer is, and what it explicitly is not.

    The models degrade the simulation's ground truth by range, field of
    view, noise and weather. They are not physical sensor simulations, and
    every reading says so. See src/sensors/.
    """
    try:
        from src.sensors import SENSOR_TYPES, build_sensor
    except ImportError as error:
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=503)
    return JSONResponse({
        "status":  "ok",
        "types":   sorted(SENSOR_TYPES),
        "specs":   [build_sensor(name).describe()
                    for name in sorted(SENSOR_TYPES)],
        "attached": (sensor_manager.describe() if sensor_manager else None),
    })


@app.post("/api/sensors/sense")
async def sensors_sense(request: Request):
    """
    Take one sensor reading from one or more vehicles.

    Body: {"vehicles": ["vehicle_0001"], "types": ["lidar", "radar"]}
          {"count": 3}   attach to the first N vehicles instead

    Read-only with respect to the simulation.
    """
    global simulation_engine, sensor_manager
    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)
    try:
        from src.sensors import SensorManager
    except ImportError as error:
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=503)
    try:
        body = await request.json()
    except Exception:
        body = {}

    types = tuple(body.get("types") or ("lidar", "camera", "radar"))
    wanted = body.get("vehicles")
    if not wanted:
        count = int(body.get("count", 1))
        wanted = [v.id for v in simulation_engine.vehicles[:count]]

    sensor_manager = SensorManager(simulation_engine,
                                   seed=int(body.get("seed", 0)))
    for vehicle_id in wanted:
        try:
            sensor_manager.attach(vehicle_id, types=types)
        except ValueError as error:
            return JSONResponse({"status": "error", "message": str(error)},
                                status_code=400)

    readings = sensor_manager.sense_all()
    fused = {observer_id: SensorManager.fuse(observer_readings)
             for observer_id, observer_readings in readings.items()}
    return JSONResponse({
        "status":   "ok",
        "observers": sorted(readings),
        "summary":  sensor_manager.summary(readings),
        "fused":    fused,
    })


# ============================================================
# EXPERIMENTS
# ============================================================

@app.get("/api/experiments/conditions")
async def experiment_conditions():
    """
    The named experimental conditions, with the caveat attached to each.

    Two of them (AI, LiDAR) do not change how traffic behaves in this
    platform, and the response says so rather than letting a reader treat
    seed noise as an effect.
    """
    try:
        from src.experiments import describe_conditions
    except ImportError as error:
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=503)
    return JSONResponse({"status": "ok", **describe_conditions()})


@app.post("/api/experiments/run")
async def experiments_run(request: Request):
    """
    Run one experiment and return its metrics.

    Body: any subset of ExperimentConfig's fields, e.g.
        {"condition": "v2x", "seed": 1234, "vehicles": 40,
         "duration_s": 60, "weather": "fog", "emergency_at_s": 20}

    Runs headlessly in its own engine — it does NOT touch the live
    simulation the UI is watching. A long duration will block this
    request; that is deliberate, so a caller cannot read a partial result
    as a finished one.
    """
    try:
        from src.experiments import CONDITIONS, ExperimentConfig, run_experiment
    except ImportError as error:
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=503)
    try:
        body = await request.json()
    except Exception:
        body = {}

    condition_name = body.get("condition")
    try:
        config = ExperimentConfig.from_dict(body)
    except TypeError as error:
        # A mistyped setting must be refused, not silently ignored: a
        # response saying "ok" for a run that did not use the setting the
        # caller asked for is worse than an error.
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=400)
    if condition_name in CONDITIONS:
        config = CONDITIONS[condition_name].apply(config)

    if config.duration_s > 600:
        return JSONResponse(
            {"status": "error",
             "message": "duration_s above 600 would block this request for "
                        "minutes; run tools/run_experiments.py instead"},
            status_code=400)

    try:
        result = run_experiment(config)
    except Exception as error:
        print(f"[ERROR] experiments_run: {error}")
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=500)

    return JSONResponse({
        "status":  "ok",
        "result":  result.to_dict(),
        "row":     result.row(),
        "caveat":  (CONDITIONS[condition_name].caveat
                    if condition_name in CONDITIONS else None),
    })


@app.get("/api/v2x/events")
async def get_v2x_events(limit: int = 20, active_only: bool = False,
                         balance: bool = False):
    """
    The causal V2X ledger: which message caused which vehicle to change
    behaviour, with the real before/after speeds.

    Every entry is recorded at the tick the response actually happened (see
    src/v2x_events.py and SimulationEngine._record_v2x_responses) — there is
    no separate display path that could report a response the simulation did
    not make.
    """
    global simulation_engine

    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)

    limit = max(1, min(int(limit), 100))
    return JSONResponse({
        "status":  "ok",
        "tick":    simulation_engine.tick,
        "time":    round(simulation_engine.time, 2),
        "summary": simulation_engine.v2x_events.summary(),
        # `balance` stops one high-frequency type (in practice ICA) from
        # taking every visible slot in a short feed -- see
        # V2XEventLog.recent. It reorders which real events are shown, it
        # never filters or fabricates any.
        "events":  simulation_engine.v2x_events.recent(
            limit, active_only=active_only, balance=balance),
    })


# ============================================================
# EMERGENCY RESPONSE ENDPOINTS
# ============================================================

@app.get("/api/emergency")
async def get_emergency():
    """Active and historical emergency calls."""
    global simulation_engine

    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)

    status = simulation_engine.emergency_status()
    return JSONResponse({"status": "ok", **status})


@app.post("/api/emergency/dispatch")
async def dispatch_emergency(request: Request):
    """
    Dispatch an emergency vehicle to a named place on the map.

    Body: {"location": "central intersection", "kind": "ambulance"}
    Both fields optional; location defaults to the map's primary junction.
    """
    global simulation_engine, is_running, simulation_task

    if simulation_engine is None:
        return JSONResponse({"status": "error",
                             "message": "Simulation engine not initialized"},
                            status_code=500)

    try:
        data = await request.json()
    except Exception:
        data = {}

    result = simulation_engine.spawn_emergency_response(
        location=data.get("location"),
        kind=data.get("kind", "ambulance"),
    )

    if result.get("status") != "ok":
        return JSONResponse(result, status_code=400)

    if not is_running:
        is_running = True
        simulation_task = asyncio.create_task(simulation_loop())

    return JSONResponse(result)


@app.get("/api/locations")
async def get_locations():
    """
    Named places on the map a scenario may target.

    This is the same list RoadNetwork.resolve_location matches against and
    the same list the AI scenario interpreter is told about, so a prompt can
    never name a place the simulation does not have.
    """
    global road_network

    if road_network is None:
        return JSONResponse({"status": "error",
                             "message": "Road network not initialized"},
                            status_code=500)

    primary = road_network.primary_intersection()
    return JSONResponse({
        "status":    "ok",
        "primary":   primary.id if primary else None,
        "locations": road_network.list_locations(),
    })


# ============================================================
# SCENARIO ENDPOINTS
# ============================================================

@app.get("/api/scenarios")
async def list_scenarios():
    """Get available scenarios"""
    global scenario_manager
    
    try:
        if scenario_manager is None:
            return JSONResponse({
                "status": "error",
                "message": "Scenario manager not initialized"
            }, status_code=500)
        scenarios = scenario_manager.list_scenarios()
        
        return JSONResponse({
            "status": "ok",
            "scenarios": scenarios
        })
    
    except Exception as e:
        print(f"❌ [ERROR] list_scenarios: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

@app.post("/api/scenario/{scenario_name}")
async def load_scenario(scenario_name: str):
    """Load a predefined scenario"""
    global simulation_engine, scenario_manager
    
    try:
        if scenario_manager is None or simulation_engine is None:
            return JSONResponse({
                "status": "error",
                "message": "Server not initialized"
            }, status_code=500)
        
        print(f"\n📌 [SCENARIO] Loading: {scenario_name}")
        
        scenario_config = scenario_manager.get_scenario(scenario_name)
        # SET the population rather than adding to it. This endpoint used
        # spawn_agents, which never removed anything, so each press of a
        # preset-scenario button stacked another full scenario onto the
        # running one — the direct cause of a 106-vehicle, fully gridlocked
        # map after ordinary use of the UI.
        spawned = simulation_engine.set_population(
            vehicles=scenario_config.get("vehicles"),
            pedestrians=scenario_config.get("pedestrians"),
            vehicle_types=scenario_config.get("vehicle_types"),
        )
        
        print(f"   ✅ Loaded: {spawned['total']} agents")
        
        return JSONResponse({
            "status": "ok",
            "message": f"Loaded scenario: {scenario_name}",
            "spawned": spawned
        })
    
    except Exception as e:
        print(f"❌ [ERROR] load_scenario: {e}")
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

# ============================================================
# SIMULATION LOOP
# ============================================================

import asyncio  # 1. Ensure asyncio is imported


async def simulation_loop():
    """Main simulation loop"""
    global simulation_engine, metrics_aggregator, DELTA_TIME, is_running, speed_multiplier

    print("🔄 [LOOP] Starting simulation loop...")
    tick_count = 0

    # Wall-clock pacing. The loop previously slept a FIXED DELTA_TIME * 0.9
    # after each tick, so the real period was (compute + sleep): at 70
    # vehicles that is ~9.6 ms of work plus a full 15 ms sleep, i.e. the
    # simulation advanced 16.7 ms of its own time every 24.6 ms of real
    # time and visibly ran in slow motion. Sleeping for the REMAINDER of
    # the budget keeps simulated time locked to real time whenever a tick
    # fits inside it, and degrades to "as fast as it can" when it does not
    # -- which is also the honest thing to report, so the achieved rate is
    # measured here and published through /api/metrics rather than assumed.
    next_deadline = time.perf_counter()
    rate_window_start = next_deadline
    rate_window_ticks = 0

    while is_running:
        try:
            # 2. Wait briefly if engine isn't ready instead of breaking out
            if simulation_engine is None or metrics_aggregator is None:
                print("⚠️ [LOOP] Waiting for simulation engine initialization...")
                await asyncio.sleep(0.5)
                continue

            # Update simulation. speed_multiplier scales sim-time-per-tick
            # (set via POST /api/simulation/speed) so the UI's playback speed
            # control actually changes how fast the simulation itself runs,
            # not just a client-side clock display.
            simulation_engine.update(DELTA_TIME * speed_multiplier)

            # Update metrics
            metrics_aggregator.set_tick(simulation_engine.tick)
            metrics_aggregator.set_agent_counts(
                simulation_engine.get_vehicle_count(),
                simulation_engine.get_pedestrian_count(),
                simulation_engine.get_emergency_vehicle_count(),
            )

            tick_count += 1

            # Log every 60 ticks (1 second at 60Hz)
            if tick_count % 60 == 0:
                print(
                    f"   ⏱️  Tick: {simulation_engine.tick} | "
                    f"Vehicles: {simulation_engine.get_vehicle_count()} | "
                    f"Emergency: {simulation_engine.get_emergency_vehicle_count()}"
                )

            # ── Pacing + measured tick rate ──────────────────────────
            now = time.perf_counter()
            rate_window_ticks += 1
            window = now - rate_window_start
            if window >= 1.0:
                simulation_engine.measured_tick_rate_hz = round(
                    rate_window_ticks / window, 1)
                rate_window_start, rate_window_ticks = now, 0

            next_deadline += DELTA_TIME
            remaining = next_deadline - now
            if remaining > 0:
                await asyncio.sleep(remaining)
            else:
                # Behind schedule: give the event loop a turn (so HTTP
                # requests are still served) and stop trying to make up an
                # unbounded backlog.
                next_deadline = now
                await asyncio.sleep(0)

        except Exception as e:
            print(f"❌ [LOOP ERROR] {e}")
            await asyncio.sleep(0.1)

    print("🛑 [LOOP] Simulation loop stopped")

# ============================================================
# STATIC FILES
# ============================================================

# ============================================================
# STATIC FILES — no-cache for development
# ============================================================

static_path = Path(__file__).parent / "static"

if static_path.exists():
    @app.get("/static/{file_path:path}")
    async def serve_static_no_cache(file_path: str):
        """Serve static files with no-store headers so JS edits are
        picked up immediately without a browser hard-reload."""
        import mimetypes
        full_path = static_path / file_path
        if not full_path.exists() or not full_path.is_file():
            from fastapi import HTTPException
            raise HTTPException(status_code=404)
        mime, _ = mimetypes.guess_type(str(full_path))
        return FileResponse(
            str(full_path),
            media_type=mime or "application/octet-stream",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"}
        )
    print(f"✅ Static files mounted at /static (no-cache mode)")
else:
    print(f"⚠️  Warning: static/ directory not found")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    import uvicorn
    
    print("\n🚀 Starting KESKUSTORI V2X server...\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )