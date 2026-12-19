"""
KESKUSTORI V2X - Traffic Simulation Server
Production-ready FastAPI implementation
UPDATED: Fixed state serialization and road network endpoint
"""

import asyncio
import json
import math
import time
import os
import sys
from pathlib import Path
from typing import Any, Optional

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
    from src.ai.provider import load_dotenv
except ImportError as e:
    print(f"❌ CRITICAL: Import error: {e}")
    print("   Make sure these files exist in src/:")
    print("   - simulation_engine.py")
    print("   - road_network.py")
    print("   - prompt_parser.py")
    print("   - scenario_manager.py")
    print("   - metrics.py")
    sys.exit(1)

# keskustori-v2x/.env, before ANY configuration is read -- the AI settings
# below are module-level and used to be read before the provider factory
# loaded .env, so KESKUSTORI_AI_* lines in .env were silently ignored.
# Never overrides a variable already set in the shell.
DOTENV_LOADED_KEYS = load_dotenv(base_dir / ".env")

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

# The LiDAR import workflow's store for this process (see
# src/lidar/import_service.py). Created lazily by _get_import_service so a
# server running without numpy still starts and reports the subsystem
# unavailable, exactly as /api/lidar/status already does.
lidar_import_service = None

# Where uploaded scans and written candidate maps land. Both are inside the
# project and outside data/maps/, which holds exactly one file: the
# authoritative map.
LIDAR_UPLOAD_DIR = base_dir / "data" / "lidar" / "uploads"
LIDAR_CANDIDATE_DIR = base_dir / "data" / "lidar" / "candidates"


def _get_import_service():
    """
    The process-wide import store, or None when the LiDAR subsystem cannot
    be imported at all (numpy missing). Callers turn None into a 503 with
    the real reason rather than a generic failure.
    """
    global lidar_import_service
    if lidar_import_service is None:
        from src.lidar import LidarImportService
        lidar_import_service = LidarImportService(
            storage_dir=str(LIDAR_CANDIDATE_DIR))
    return lidar_import_service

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
    global road_network, simulation_engine, prompt_parser, scenario_manager, running_map_path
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
                running_map_path = path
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

    # AI decision layer: simulated LiDAR perception + V2X context + policy
    # (live model when one is configured, the deterministic FALLBACK when
    # not) + safety validator + bounded engine hooks. See src/ai/stack.py.
    _attach_ai_stack(simulation_engine)
    print(f"🧠 [STARTUP] AI config: {_safe_ai_config()}")
    if simulation_engine.ai_stack:
        _st = simulation_engine.ai_stack.runtime.status()
        print(f"🧠 [STARTUP] AI decision layer: mode={_st['mode']} "
              f"provider={_st['provider']} model={_st['model']} "
              f"state={_st['provider_state']} runtime={_st['runtime_mode']}"
              + (f" reason={_st['unavailable_reason']}" if _st['unavailable_reason'] else ""))
    else:
        print("🧠 [STARTUP] AI decision layer: not attached")
    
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
                    # Predicted-path pedestrian hazard and emergency driving
                    # state (SimulationEngine._pedestrian_hazard_factor /
                    # _set_emergency_state). Dropped here until 2026-09-25,
                    # which meant the map could never show them -- caught by
                    # tools/browser_realism.py seeing a car brake to 0 m/s
                    # with no hazard in /api/state.
                    if vehicle.get("ped_hazard"):
                        vehicle_data["ped_hazard"] = vehicle["ped_hazard"]
                    if vehicle.get("emergency_state"):
                        vehicle_data["emergency_state"] = vehicle["emergency_state"]
                        vehicle_data["emergency_cause"] = vehicle.get("emergency_cause")
                    # AI speed advisory in force (src/ai/executor.py) -- must
                    # be allowlisted here or no client can ever see it.
                    if vehicle.get("ai_advisory"):
                        vehicle_data["ai_advisory"] = vehicle["ai_advisory"]
                    # Driving realism (2026-10-16): turn signals, lateral
                    # offset / manoeuvre, emergency-yield strategy, turn
                    # direction on an arc. Allowlisted here or no client
                    # could ever draw them.
                    if "indicator" in vehicle:
                        vehicle_data["indicator"] = vehicle.get("indicator")
                        vehicle_data["indicator_age_s"] = vehicle.get("indicator_age_s")
                    if vehicle.get("lateral_offset"):
                        vehicle_data["lateral_offset"] = vehicle["lateral_offset"]
                    if vehicle.get("maneuver"):
                        vehicle_data["maneuver"] = vehicle["maneuver"]
                    if vehicle.get("emergency_yield"):
                        vehicle_data["emergency_yield"] = vehicle["emergency_yield"]
                    if vehicle.get("turn"):
                        vehicle_data["turn"] = vehicle["turn"]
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
            "signals":          m.get("signals"),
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

# ── AI decision layer ─────────────────────────────────────────────────────
AI_DECISIONS_ENABLED = os.environ.get("KESKUSTORI_AI_DECISIONS", "on").strip().lower() \
    not in ("off", "0", "false", "no")
AI_TIMEOUT_S = float(os.environ.get("KESKUSTORI_AI_TIMEOUT_S", "5.0"))
# Hard cap on model requests per server process (unset = no cap). A free or
# metered endpoint (OpenRouter's free tier has a small daily quota) must not
# be drained by a server left running; once used up, decisions fall back
# and /api/ai/status says "budget_exhausted".
_max_req = (os.environ.get("KESKUSTORI_AI_MAX_REQUESTS") or "").strip()
AI_MAX_REQUESTS = int(_max_req) if _max_req.isdigit() else None
AI_CADENCE_HZ = float(os.environ.get("KESKUSTORI_AI_CADENCE_HZ", "2.0"))


def _safe_ai_config():
    """What this process sees, without a single secret value."""
    present = lambda k: "PRESENT" if os.environ.get(k) else "MISSING"  # noqa: E731
    return {
        "env_file": str(base_dir / ".env"),
        "env_file_keys_loaded": list(DOTENV_LOADED_KEYS),
        "ANTHROPIC_API_KEY": present("ANTHROPIC_API_KEY"),
        "ANTHROPIC_AUTH_TOKEN": present("ANTHROPIC_AUTH_TOKEN"),
        "OPENAI_API_KEY": present("OPENAI_API_KEY"),
        "OPENROUTER_API_KEY": present("OPENROUTER_API_KEY"),
        "OPENAI_BASE_URL": os.environ.get("OPENAI_BASE_URL") or None,
        "OPENROUTER_BASE_URL": os.environ.get("OPENROUTER_BASE_URL") or None,
        "KESKUSTORI_AI_MAX_REQUESTS": AI_MAX_REQUESTS,
        "KESKUSTORI_AI_CADENCE_HZ": AI_CADENCE_HZ,
        "KESKUSTORI_AI_PROVIDER": os.environ.get("KESKUSTORI_AI_PROVIDER") or None,
        "KESKUSTORI_AI_MODEL": os.environ.get("KESKUSTORI_AI_MODEL") or None,
        "KESKUSTORI_AI_EFFORT": os.environ.get("KESKUSTORI_AI_EFFORT") or None,
        "OPENAI_SERVICE_TIER": os.environ.get("OPENAI_SERVICE_TIER") or None,
        "KESKUSTORI_AI_TIMEOUT_S": AI_TIMEOUT_S,
        "KESKUSTORI_AI_DECISIONS": "ON" if AI_DECISIONS_ENABLED else "OFF",
    }


def _attach_ai_stack(engine):
    """
    Give `engine` the AI decision layer. A live or local model, when one is
    configured, runs ASYNC (worker thread: the 60 Hz loop never waits on
    it, and late answers are rejected as stale by the validator); with no
    provider the deterministic FALLBACK runs synchronously, which costs
    milliseconds. The provider is resolved from the same configuration as
    the interpreter's, so "live" means the same thing for prompts and for
    decisions -- but it is its own instance: its per-call record
    (latency, served model, request id) is written on the worker thread and
    must not be overwritten by a concurrent prompt request.
    """
    if os.environ.get("KESKUSTORI_AI_STACK", "on").strip().lower() in ("off", "0", "false", "no"):
        engine.ai_stack = None              # no perception, no AI: the pre-AI engine
        return None
    from src.ai.provider import get_provider
    from src.ai.stack import AIStack
    provider: Any = get_provider()
    live = provider.is_available()
    engine.ai_stack = AIStack(engine, seed=0, provider=provider,
                              mode="async" if live else "sync",
                              timeout_s=AI_TIMEOUT_S,
                              cadence_hz=AI_CADENCE_HZ,
                              enabled=AI_DECISIONS_ENABLED,
                              max_llm_requests=AI_MAX_REQUESTS)
    return engine.ai_stack


def _ai_stack():
    return getattr(simulation_engine, "ai_stack", None) if simulation_engine else None


@app.get("/api/ai/status")
async def ai_status():
    """
    What the AI layer is and whether it is live right now -- for BOTH uses
    of AI in this application: the scenario interpreter (prompts) and the
    decision layer (perception -> decisions -> validator -> actions).

    `mode` is one of live | local | fallback | replay | off and is derived
    from the provider actually configured, never asserted: with no
    credential it says "fallback". The interpreter's own fields stay at the
    top level for the existing UI.
    """
    if scenario_interpreter is None:
        return JSONResponse({"status": "error",
                             "message": "Interpreter not initialized"},
                            status_code=500)
    out = {"status": "ok", **scenario_interpreter.describe(),
           "config": _safe_ai_config()}
    stack = _ai_stack()
    if stack is not None:
        st = stack.status()
        rt = st["ai"]
        c = rt["counts"]
        lat = rt["latency_ms"]
        out.update({
            "enabled": rt["enabled"],
            "decisions_enabled": rt["decisions_enabled"],
            "mode": rt["mode"],
            "provider": rt["provider"],
            "provider_state": rt["provider_state"],
            "model": rt["model"],
            "connected": rt["connected"],
            "fallback_active": rt["fallback_active"],
            "unavailable_reason": rt["unavailable_reason"],
            "provider_error": rt["provider_error"],
            "last_provider_error": rt["last_provider_error"],
            "provider_calls": rt["provider_calls"],
            "last_request_at": rt["last_request_at"],
            "last_request": rt["last_request_sim_time"],
            "last_decision": rt["last_decision_sim_time"],
            "last_decision_source": rt["last_decision_source"],
            "last_cycle_outcome": rt["last_cycle_outcome"],
            "llm_executing": rt["llm_executing"],
            "provider_detail": rt["provider_detail"],
            "last_latency_ms": rt["last_latency_ms"],
            "llm_budget": rt["llm_budget"],
            "rate_limit_cooldown_s": rt["rate_limit_cooldown_s"],
            "last_llm_block": rt["last_llm_block"],
            "latency_ms": lat,
            "latency_p50_ms": lat["p50"],
            "latency_p95_ms": lat["p95"],
            "decision_sources": rt["decision_sources"],
            "provider_errors": sum(v for k, v in c.items()
                                   if k in ("llm_timeout", "llm_provider_error")),
            "rejected_model_decisions": c.get("rejected_llm", 0),
            "fallback_count": c.get("fallback_decisions", 0),
            "stale_count": c.get("items_stale", 0),
            "stale_model_decisions": c.get("stale_llm", 0),
            "errors": sum(c.get(k, 0) for k in ("llm_timeout", "llm_provider_error",
                                                "malformed", "runtime_errors")),
            "decision_layer": st,
        })
    return JSONResponse(out)


@app.post("/api/ai/config")
async def ai_config(request: Request):
    """Turn the decision layer on/off, or force the deterministic fallback
    (for a live A/B). Body: {"enabled": bool, "force_fallback": bool,
    "cadence_hz": float}. Reports what is now in force."""
    stack = _ai_stack()
    if stack is None:
        return JSONResponse({"status": "error", "message": "no AI stack"}, status_code=503)
    try:
        body = await request.json()
    except Exception:
        body = {}
    rt = stack.runtime
    if "enabled" in body:
        rt.enabled = bool(body["enabled"])
        if not rt.enabled and stack.executor is not None:
            stack.executor.clear(simulation_engine)
    if "force_fallback" in body:
        rt.force_fallback = bool(body["force_fallback"])
    if "cadence_hz" in body:
        rt.cadence_hz = max(0.2, min(10.0, float(body["cadence_hz"])))
    return JSONResponse({"status": "ok", "enabled": rt.enabled,
                         "mode": rt.ai_mode, "force_fallback": rt.force_fallback,
                         "cadence_hz": rt.cadence_hz})


@app.get("/api/ai/decisions")
async def ai_decisions(limit: int = 20, actions_only: bool = False):
    """Recent AI decision records from the causal ledger, newest first:
    AI_PERCEPTION -> AI_PREDICTION -> AI_DECISION -> SAFETY_VALIDATION
    (-> ACTION_APPLIED -> ACTION_RESULT), all in simulation time."""
    stack = _ai_stack()
    if stack is None:
        return JSONResponse({"status": "ok", "decisions": [], "mode": "off"})
    led = stack.runtime.ledger
    return JSONResponse({"status": "ok", "mode": stack.runtime.ai_mode,
                         "event_counts": dict(led.counts),
                         "decisions": led.recent(limit=max(1, min(limit, 100)),
                                                 with_actions_only=actions_only)})


@app.get("/api/ai/decision/{decision_id}")
async def ai_decision(decision_id: str):
    stack = _ai_stack()
    rec = stack.runtime.ledger.get(decision_id) if stack else None
    if rec is None:
        return JSONResponse({"status": "error", "message": "unknown decision"},
                            status_code=404)
    return JSONResponse({"status": "ok", "decision": rec.to_dict(full=True)})


@app.get("/api/perception")
async def perception(points: bool = False, sensor: Optional[str] = None):
    """Latest SIMULATED-LiDAR perception frames: detections, confirmed
    tracks (with map association), queues, timings. `points=true` adds a
    subsampled point cloud for the UI's point view."""
    stack = _ai_stack()
    if stack is None:
        return JSONResponse({"status": "ok", "available": False, "frames": []})
    ps = stack.perception
    frames = [f.to_dict(include_points=points, max_points=3000)
              for sid, f in sorted(ps.latest.items())
              if sensor is None or sid == sensor]
    return JSONResponse({"status": "ok", "available": True,
                         "sensor_kind": "simulated_lidar",
                         "status_detail": ps.status(), "frames": frames})


@app.get("/api/perception/object/{track_id}")
async def perception_object(track_id: str):
    """One tracked object's chain: raw points -> cluster -> detection ->
    track -> prediction -> the AI decisions that cited it."""
    stack = _ai_stack()
    if stack is None:
        return JSONResponse({"status": "error", "message": "no perception"}, status_code=503)
    for sid, f in stack.perception.latest.items():
        for t in f.tracks:
            if t.track_id != track_id:
                continue
            det = t.last_detection
            d = t.to_dict()
            pred = stack.runtime.predictor.predict_object({
                "id": t.track_id, "cls": t.cls, "position": t.position,
                "velocity": t.velocity, "accel_long": d["longitudinal_accel_mps2"],
                "sigma_pos": d["position_sigma_m"], "sigma_vel": d["velocity_sigma_mps"],
                "association": t.association}, f.time)
            cited = []
            for rec in stack.runtime.ledger.recent(limit=100):
                raw = stack.runtime.ledger.get(rec["decision_id"])
                if raw is not None and raw.raw_response and track_id in raw.raw_response:
                    cited.append({"decision_id": rec["decision_id"],
                                  "sim_time": rec["sim_time"],
                                  "summary": rec["summary"]})
            pts = []
            if f.cloud is not None and det is not None and det.point_indices is not None:
                xyz = f.cloud.xyz[det.point_indices]
                pts = [[round(float(p[0]), 2), round(float(p[1]), 2),
                        round(float(p[2]), 2)] for p in xyz[:400]]
            return JSONResponse({"status": "ok", "sensor_id": sid,
                                 "sensor_kind": "simulated_lidar",
                                 "frame_time": round(f.time, 3),
                                 "raw_points": len(pts),
                                 "points": pts,
                                 "detection": det.to_dict() if det else None,
                                 "track": d, "prediction": pred.to_dict(),
                                 "cited_by_decisions": cited[:10]})
    return JSONResponse({"status": "error", "message": "track not in the latest frames"},
                        status_code=404)


# ============================================================
# LiDAR ENVIRONMENT RECONSTRUCTION
# ============================================================

# Which map file the running engine was built from. Set at startup and by
# a successful LiDAR apply; reported by /api/lidar/status so the import
# panel can show which map is authoritative and which one is running,
# instead of a hard-coded name.
running_map_path = None
AUTHORITATIVE_MAP_PATH = "data/maps/keskustori.json"


def _authoritative_map_status():
    meta = getattr(road_network, "metadata", None) or {}
    running = running_map_path
    return {
        "authoritative_path": AUTHORITATIVE_MAP_PATH,
        "running_path": running,
        "running_is_authoritative": (
            running is not None
            and os.path.normpath(running) == os.path.normpath(AUTHORITATIVE_MAP_PATH)),
        "city": meta.get("city"),
        "roads": len(getattr(road_network, "roads", []) or []),
        "intersections": len(getattr(road_network, "intersections", []) or []),
    }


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
        "authoritative_map": _authoritative_map_status(),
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
                expected_junctions=(len(road_network.intersections)
                                    if road_network is not None else 0))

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


# ============================================================
# LIDAR IMPORT WORKFLOW
#   upload -> import -> preview -> validate -> apply
#
# The authoritative map is never a step in this chain. Importing a scan
# produces a CANDIDATE map held in memory, previewing it renders that
# candidate, and applying it is a separate request that must name the
# import explicitly and passes through a gate that currently refuses every
# scan-derived candidate for a stated reason (no point cloud contains
# signal plans, sidewalks or spawn points). See src/lidar/import_service.py.
# ============================================================


def _lidar_unavailable_response(error):
    return JSONResponse(
        {"status": "error", "code": "subsystem_unavailable",
         "message": f"LiDAR subsystem unavailable: {error}"},
        status_code=503)


@app.get("/api/lidar/formats")
async def lidar_formats():
    """
    Exactly what this project can and cannot read, with the reason each
    refused format is refused. The UI reads this to populate its file
    picker's `accept` list, so the picker can never offer a format the
    server would then reject.
    """
    try:
        from src.lidar import supported_formats
    except ImportError as error:
        return _lidar_unavailable_response(error)
    return JSONResponse({"status": "ok", **supported_formats()})


@app.post("/api/lidar/upload")
async def lidar_upload(request: Request):
    """
    Receive a point-cloud file and import it.

        POST /api/lidar/upload?filename=site.pcd
        Content-Type: application/octet-stream
        <raw file bytes>

    A raw body rather than a multipart form on purpose: multipart needs
    `python-multipart`, and this project's dependency floor (numpy, scipy,
    fastapi) is a stated property of it -- a browser sends a File object as
    a raw body with one line of fetch, so the form encoding buys nothing
    here. `tools/import_lidar.py` posts the same way.

    The body is streamed to disk against the size cap as it arrives, so an
    oversized upload is refused during transfer rather than after it has
    been buffered in memory.
    """
    try:
        from src.lidar import MAX_FILE_BYTES, safe_upload_name
    except ImportError as error:
        return _lidar_unavailable_response(error)

    filename = safe_upload_name(request.query_params.get("filename")
                                or "upload.pcd")

    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_FILE_BYTES:
        return JSONResponse(
            {"status": "error", "code": "too_large",
             "message": (f"Upload is {int(declared) / (1024 * 1024):.1f} MiB; "
                         f"the limit is {MAX_FILE_BYTES // (1024 * 1024)} MiB."),
             "detail": {"limit_bytes": MAX_FILE_BYTES}},
            status_code=413)

    LIDAR_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = LIDAR_UPLOAD_DIR / f"{int(time.time() * 1000)}_{filename}"

    written = 0
    try:
        with open(target, "wb") as handle:
            async for chunk in request.stream():
                written += len(chunk)
                if written > MAX_FILE_BYTES:
                    handle.close()
                    target.unlink(missing_ok=True)
                    return JSONResponse(
                        {"status": "error", "code": "too_large",
                         "message": (f"Upload exceeded the "
                                     f"{MAX_FILE_BYTES // (1024 * 1024)} MiB "
                                     f"limit and was discarded."),
                         "detail": {"limit_bytes": MAX_FILE_BYTES}},
                        status_code=413)
                handle.write(chunk)
    except Exception as error:
        target.unlink(missing_ok=True)
        return JSONResponse({"status": "error", "code": "upload_failed",
                             "message": f"Upload failed: {error}"},
                            status_code=500)

    if written == 0:
        target.unlink(missing_ok=True)
        return JSONResponse(
            {"status": "error", "code": "empty_file",
             "message": f"{filename} is empty (0 bytes)."}, status_code=400)

    # A LiDAR unit's analytics export (one row per detected object) shares
    # the .csv extension with x,y,z point clouds but is a different thing
    # entirely; route it by its header, not its extension.
    from src.traffic_bins import report_kind as _report_kind
    if target.suffix.lower() in (".csv", ".txt") and _report_kind(target):
        return _run_traffic_flow_import(target, filename)

    try:
        config = _lidar_config_from_query(request)
    except ValueError as error:
        target.unlink(missing_ok=True)
        return JSONResponse({"status": "error", "code": "bad_config",
                             "message": str(error)}, status_code=400)

    return _run_import(target, original_name=filename, config=config,
                       cleanup_on_reject=target)


def _lidar_config_from_query(request):
    """Pipeline overrides passed as query parameters, typed and checked."""
    from src.lidar import PipelineConfig
    overrides = {}
    for key, value in request.query_params.items():
        if key == "filename":
            continue
        if key not in PipelineConfig.__slots__:
            raise ValueError(
                f"unknown pipeline setting {key!r}. Known settings: "
                f"{', '.join(sorted(PipelineConfig.__slots__))}")
        try:
            overrides[key] = float(value) if "." in value else int(value)
        except ValueError:
            overrides[key] = value
    return overrides


def _run_import(path, original_name, config=None, cleanup_on_reject=None):
    """
    Shared body of every import route: run the workflow, translate an
    ImportValidationError into a 400 carrying its own code and message, and
    let anything else surface as a 500 rather than be recorded as a bad file.
    """
    from src.lidar import ImportValidationError

    global lidar_last_run
    try:
        service = _get_import_service()
        record = service.import_file(str(path), config=config,
                                     original_name=original_name)
    except ImportValidationError as error:
        payload = error.to_dict()
        if (error.code == "too_few_points"
                and error.detail.get("points") == 0
                and Path(path).suffix.lower() in (".csv", ".txt")):
            # A text file with no numeric x,y,z rows at all is almost never
            # a tiny scan -- it is some other table. Say what it starts with
            # so the user (and we) can see why, instead of "0 points".
            from src.traffic_flow import first_line
            head = first_line(path)
            payload["code"] = "not_a_point_cloud"
            payload["message"] = (
                f"{original_name} has no numeric x,y,z rows, so it is not a "
                f"point cloud. It was not recognised as a LiDAR traffic-flow "
                f"report either (that needs an object-type column plus "
                f"entry/exit time, zone, lane, speed or presence time). "
                f"Its first line is: {head!r}")
            payload["detail"]["first_line"] = head
        if cleanup_on_reject is not None:
            Path(cleanup_on_reject).unlink(missing_ok=True)
        return JSONResponse(payload, status_code=400)
    except Exception as error:
        print(f"[ERROR] lidar import: {error}")
        return JSONResponse(
            {"status": "error", "code": "pipeline_failed",
             "message": f"The file was read, but the pipeline failed: {error}"},
            status_code=500)

    # Keep /api/lidar/status reporting the most recent run whichever route
    # produced it, so the existing telemetry panel does not go blank when a
    # scan arrives through the import workflow instead of /api/lidar/scan.
    stats = record.stats
    lidar_last_run = {
        "source":      record.filename,
        "synthetic":   False,
        "points_in":   stats.get("point_count"),
        "objects":     stats.get("objects"),
        "objects_by_class": stats.get("objects_by_class"),
        "road_graph":  (record.environment or {}).get("road_graph"),
        "notes":       record.notes,
        "elapsed_s":   stats.get("pipeline_elapsed_s"),
        "import_id":   record.import_id,
        "map_status": {
            "candidate_built":  stats.get("candidate_built"),
            "roads":            stats.get("road_segments"),
            "intersections":    stats.get("intersections"),
            "structurally_valid": stats.get("structurally_valid"),
            "connected":        (record.candidate_validation or {}).get("connected"),
            "usable_for_simulation": stats.get("usable_for_simulation"),
            "usable_reason":    stats.get("usable_reason"),
            "authoritative_map_untouched": True,
        },
        "accuracy":    None,
    }

    return JSONResponse({
        "status":     "ok",
        "import_id":  record.import_id,
        "filename":   record.filename,
        "import_status": record.status,
        "stats":      record.stats,
        "validation": record.candidate_validation,
        "notes":      record.notes,
        "environment": record.environment,
        "next_step":  (f"GET /api/lidar/imports/{record.import_id}/preview "
                       f"to inspect the candidate before deciding anything."),
        "authoritative_map_untouched": True,
    })


@app.post("/api/lidar/import")
async def lidar_import(request: Request):
    """
    Import a point-cloud file already on disk.

        {"path": "data/lidar/uploads/site.pcd", "config": {...}}

    The path must resolve inside the project directory -- an API that reads
    any path on the host is a different feature with a different threat
    model. Uploading is the other way in (/api/lidar/upload).
    """
    try:
        import src.lidar as _lidar_pkg                                # noqa: F401
    except ImportError as error:
        return _lidar_unavailable_response(error)

    try:
        body = await request.json()
    except Exception:
        body = {}

    raw_path = body.get("path")
    if not raw_path:
        return JSONResponse(
            {"status": "error", "code": "no_path",
             "message": ('Provide {"path": "..."} for a file already on '
                         'disk, or POST the bytes to /api/lidar/upload.')},
            status_code=400)

    path = Path(raw_path)
    if not path.is_absolute():
        path = base_dir / path
    resolved = path.resolve()
    if base_dir.resolve() not in resolved.parents:
        return JSONResponse(
            {"status": "error", "code": "path_outside_project",
             "message": "path must be inside the project directory"},
            status_code=400)

    return _run_import(resolved, original_name=resolved.name,
                       config=body.get("config"))


@app.get("/api/lidar/imports")
async def lidar_imports():
    """Every import this process holds, newest first."""
    try:
        service = _get_import_service()
    except ImportError as error:
        return _lidar_unavailable_response(error)
    return JSONResponse({
        "status":  "ok",
        "imports": [r.to_dict() for r in service.records()],
        "authoritative_map_untouched": True,
    })


@app.get("/api/lidar/imports/{import_id}")
async def lidar_import_detail(import_id: str):
    """One import's full record, including its candidate map."""
    try:
        from src.lidar import ImportValidationError
        service = _get_import_service()
    except ImportError as error:
        return _lidar_unavailable_response(error)
    try:
        record = service.require(import_id)
    except ImportValidationError as error:
        return JSONResponse(error.to_dict(), status_code=404)
    return JSONResponse({"status": "ok",
                         **record.to_dict(include_candidate=True)})


@app.get("/api/lidar/imports/{import_id}/preview")
async def lidar_import_preview(import_id: str):
    """
    The reconstructed road geometry, drawable, with its validation attached
    and `is_candidate_only: true` on the wire.

    This is the step the workflow exists for: look at what the scan produced
    before anyone decides whether it should replace anything.
    """
    try:
        from src.lidar import ImportValidationError
        service = _get_import_service()
    except ImportError as error:
        return _lidar_unavailable_response(error)
    try:
        preview = service.preview(import_id)
    except ImportValidationError as error:
        return JSONResponse(error.to_dict(), status_code=404)
    return JSONResponse({"status": "ok", **preview})


@app.post("/api/lidar/imports/{import_id}/apply")
async def lidar_import_apply(import_id: str, request: Request):
    """
    Apply a candidate map to the running simulation.

    Refuses unless the candidate is structurally valid and usable for
    simulation. A scan-derived candidate currently fails the second gate by
    construction, and the refusal says exactly why -- that is the designed
    outcome of this endpoint today, not an unfinished path.

    `{"confirm": true}` is required even when the gates pass: an apply that
    can happen by replaying a URL is not the explicit human decision this
    workflow is built around. `data/maps/keskustori.json` is not written by
    any branch of this route.
    """
    try:
        from src.lidar import ImportValidationError
        service = _get_import_service()
    except ImportError as error:
        return _lidar_unavailable_response(error)

    try:
        body = await request.json()
    except Exception:
        body = {}

    if not body.get("confirm"):
        return JSONResponse(
            {"status": "refused", "applied": False, "code": "not_confirmed",
             "message": ("Applying a candidate map replaces the network the "
                         "simulation is running on. Re-send with "
                         '{"confirm": true}.'),
             "authoritative_map_untouched": True},
            status_code=400)

    try:
        result = service.apply(import_id,
                               apply_callback=_apply_candidate_to_simulation,
                               force=bool(body.get("force")))
    except ImportValidationError as error:
        return JSONResponse(error.to_dict(), status_code=404)

    return JSONResponse(result,
                        status_code=200 if result.get("applied") else 409)


def _apply_candidate_to_simulation(candidate):
    """
    Swap the running simulation onto a candidate map.

    Reached only after every gate in LidarImportService.apply has passed.
    The candidate is written to data/lidar/candidates/ first and the engine
    is rebuilt from that file, so what ran is on disk and reproducible.
    data/maps/keskustori.json is not touched; a restart loads it again.
    """
    global road_network, simulation_engine, is_running, running_map_path

    from src.lidar import write_candidate_map

    LIDAR_CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    path = LIDAR_CANDIDATE_DIR / f"applied_{int(time.time())}.json"
    write_candidate_map(candidate, str(path))

    was_running = is_running
    is_running = False
    try:
        new_network = RoadNetwork()
        new_network.load_from_json(str(path))
        new_engine = SimulationEngine(new_network)
        _attach_ai_stack(new_engine)
        road_network = new_network
        simulation_engine = new_engine
        running_map_path = str(path)
    finally:
        is_running = was_running

    return {
        "candidate_path": str(path),
        "roads":          len(road_network.roads),
        "intersections":  len(road_network.intersections),
        "vehicles":       0,
        "note":           ("The engine was rebuilt on the candidate map and "
                           "starts empty. data/maps/keskustori.json is "
                           "unchanged on disk."),
    }


# ============================================================
# LIDAR TRAFFIC-FLOW REPORTS (src/traffic_flow.py)
#
#   POST /api/traffic-flow/upload?filename=...      raw body
#   GET  /api/traffic-flow/imports
#   GET  /api/traffic-flow/imports/{id}
#   POST /api/traffic-flow/imports/{id}/reclassify  {"type_map": {...}}
#   POST /api/traffic-flow/imports/{id}/apply       {"confirm": true, ...}
#   GET  /api/traffic-flow/imports/{id}/compare
#   POST /api/traffic-flow/calibration/clear
#
# /api/lidar/upload also lands here when the uploaded CSV is a report.
# ============================================================

traffic_flow_service = None


def _get_traffic_flow_service():
    global traffic_flow_service
    if traffic_flow_service is None:
        from src.traffic_flow import TrafficFlowService
        traffic_flow_service = TrafficFlowService()
    return traffic_flow_service


def _network_scale():
    """(lane_km, vehicle_capacity) of the running network, or (None, None)."""
    if simulation_engine is None:
        return None, None
    try:
        return (simulation_engine.network_lane_km(),
                simulation_engine.network_vehicle_capacity())
    except Exception:
        return None, None


def _traffic_flow_payload(record):
    payload = {"status": "ok", **record.to_dict()}
    payload["next_step"] = (
        f"POST /api/traffic-flow/imports/{record.import_id}/apply "
        f'{{"confirm": true}} to calibrate the running simulation.')
    return payload


def _run_traffic_flow_import(path, filename, type_map=None):
    from src.traffic_flow import TrafficFlowError
    lane_km, capacity = _network_scale()
    try:
        record = _get_traffic_flow_service().import_file(
            str(path), filename=filename, type_map=type_map,
            network_lane_km=lane_km, vehicle_capacity=capacity)
    except TrafficFlowError as error:
        payload = error.to_dict()
        payload["kind"] = "traffic_flow"
        return JSONResponse(payload, status_code=400)
    except Exception as error:
        print(f"[ERROR] traffic-flow import: {error}")
        return JSONResponse(
            {"status": "error", "kind": "traffic_flow",
             "code": "import_failed",
             "message": f"The report was read, but analysis failed: {error}"},
            status_code=500)
    return JSONResponse(_traffic_flow_payload(record))


def _traffic_flow_not_found(error):
    return JSONResponse(error.to_dict(), status_code=404)


@app.post("/api/traffic-flow/upload")
async def traffic_flow_upload(request: Request):
    """Upload a traffic-flow report (same raw-body convention as
    /api/lidar/upload). Optional ?type_map=<json> maps vendor class labels
    onto car/truck/bus/pedestrian/... ."""
    from src.traffic_flow import MAX_REPORT_BYTES, safe_filename
    filename = safe_filename(request.query_params.get("filename")
                             or "traffic_flow.csv")
    type_map = None
    raw_map = request.query_params.get("type_map")
    if raw_map:
        try:
            type_map = json.loads(raw_map)
            assert isinstance(type_map, dict)
        except Exception:
            return JSONResponse(
                {"status": "error", "code": "bad_type_map",
                 "message": 'type_map must be a JSON object, e.g. '
                            '{"Kategoria 1": "car"}'}, status_code=400)

    LIDAR_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = LIDAR_UPLOAD_DIR / f"{int(time.time() * 1000)}_{filename}"
    written = 0
    with open(target, "wb") as handle:
        async for chunk in request.stream():
            written += len(chunk)
            if written > MAX_REPORT_BYTES:
                handle.close()
                target.unlink(missing_ok=True)
                return JSONResponse(
                    {"status": "error", "code": "too_large",
                     "message": (f"Upload exceeded the "
                                 f"{MAX_REPORT_BYTES // (1024 * 1024)} MiB "
                                 f"limit and was discarded.")},
                    status_code=413)
            handle.write(chunk)
    return _run_traffic_flow_import(target, filename, type_map=type_map)


@app.get("/api/traffic-flow/imports")
async def traffic_flow_imports():
    service = _get_traffic_flow_service()
    return JSONResponse({"status": "ok", "imports": [
        {"import_id": r.import_id, "kind": r.kind, "filename": r.filename,
         "created": r.created, "detections": r.detections,
         "applied": r.applied is not None}
        for r in service.records()]})


@app.get("/api/traffic-flow/imports/{import_id}")
async def traffic_flow_import_detail(import_id: str):
    from src.traffic_flow import TrafficFlowError
    try:
        record = _get_traffic_flow_service().require(import_id)
    except TrafficFlowError as error:
        return _traffic_flow_not_found(error)
    return JSONResponse(_traffic_flow_payload(record))


@app.post("/api/traffic-flow/imports/{import_id}/reclassify")
async def traffic_flow_reclassify(import_id: str, request: Request):
    """Re-analyse a stored report with a label -> class map, producing a
    new import (the original stays as it was)."""
    from src.traffic_flow import TrafficFlowError
    try:
        record = _get_traffic_flow_service().require(import_id)
    except TrafficFlowError as error:
        return _traffic_flow_not_found(error)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if record.kind != "traffic_flow":
        return JSONResponse(
            {"status": "error", "code": "not_applicable",
             "message": "An aggregated count report has no object classes "
                        "to reclassify."}, status_code=400)
    type_map = body.get("type_map")
    if not isinstance(type_map, dict) or not type_map:
        return JSONResponse(
            {"status": "error", "code": "bad_type_map",
             "message": 'Provide {"type_map": {"<label>": "car"}}.'},
            status_code=400)
    if not record.source_path or not Path(record.source_path).exists():
        return JSONResponse(
            {"status": "error", "code": "source_gone",
             "message": "The uploaded file is no longer on disk; upload it "
                        "again with ?type_map=..."}, status_code=410)
    merged = {**record.type_map, **type_map}
    return _run_traffic_flow_import(record.source_path, record.filename,
                                    type_map=merged)


@app.post("/api/traffic-flow/imports/{import_id}/apply")
async def traffic_flow_apply(import_id: str, request: Request):
    """
    Calibrate the running simulation from a report.

        {"confirm": true,
         "vehicles": <int, optional override>,
         "pedestrians": <int, optional override>,
         "respawn": true}       # rebuild the population so the mix shows now

    Sets the engine's vehicle-type mix (every later spawn draws from it)
    and the population targets. `respawn: false` keeps the vehicles already
    on the map and only tops up/trims.
    """
    global is_running, simulation_task
    from src.traffic_flow import TrafficFlowError
    try:
        record = _get_traffic_flow_service().require(import_id)
    except TrafficFlowError as error:
        return _traffic_flow_not_found(error)
    if simulation_engine is None:
        return JSONResponse({"status": "error", "code": "not_ready",
                             "message": "Simulation engine not initialised"},
                            status_code=503)
    try:
        body = await request.json()
    except Exception:
        body = {}
    if body.get("confirm") is not True:
        return JSONResponse(
            {"status": "error", "code": "confirmation_required",
             "message": 'Applying changes the running population. Send '
                        '{"confirm": true}.'}, status_code=400)

    if record.kind == "traffic_bins":
        response = _apply_traffic_bins(record, body)
        if response.status_code == 200 and not is_running:
            is_running = True
            simulation_task = asyncio.create_task(simulation_loop())
        return response

    cal = record.calibration or {}

    def target(key):
        value = body.get(key, cal.get(key))
        if value is None:
            return None
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a whole number")

    try:
        vehicles = target("vehicles")
        pedestrians = target("pedestrians")
    except ValueError as error:
        return JSONResponse({"status": "error", "code": "bad_value",
                             "message": str(error)}, status_code=400)

    mix = cal.get("vehicle_mix")
    if not mix and vehicles is None and pedestrians is None:
        return JSONResponse(
            {"status": "error", "code": "nothing_to_apply",
             "message": "This report yields no vehicle mix and no "
                        "population targets.",
             "notes": cal.get("notes", [])}, status_code=400)

    engine = simulation_engine
    previous_mix = engine.traffic_snapshot().get("vehicle_mix")
    try:
        if mix:
            engine.set_vehicle_mix(mix)
    except ValueError as error:
        return JSONResponse({"status": "error", "code": "bad_mix",
                             "message": str(error)}, status_code=400)

    respawn = bool(body.get("respawn", True)) and bool(mix)
    if vehicles is None and respawn:
        vehicles = len(engine.vehicles)       # keep the size, change the mix
    removed = 0
    if respawn:
        removed = engine.set_population(vehicles=0)["removed_vehicles"]
    population = engine.set_population(vehicles=vehicles,
                                       pedestrians=pedestrians)

    record.applied = {
        "time": time.time(),
        "vehicle_mix": mix,
        "previous_mix": previous_mix,
        "vehicles_requested": vehicles,
        "pedestrians_requested": pedestrians,
        "respawned": respawn,
        "removed_for_respawn": removed,
        "population": population,
    }
    if not is_running:
        is_running = True
        simulation_task = asyncio.create_task(simulation_loop())
    return JSONResponse({"status": "ok", "applied": True,
                         "import_id": import_id, **record.applied})


def _apply_traffic_bins(record, body):
    """
    Apply an aggregated count report:

        {"confirm": true, "day_type": "weekday"|"weekend", "hour": 0-23,
         "vehicles": <optional override>, "apply_turns": true}

    Sets the population to the chosen hour's derived target and (unless
    apply_turns is false) the measured straight/left/right weights.
    Vehicles already on the map are kept; the population is topped up or
    trimmed to the target.
    """
    cal = record.calibration or {}
    default = cal.get("default") or {}
    day_type = body.get("day_type", default.get("day_type", "weekday"))
    if day_type not in ("weekday", "weekend"):
        return JSONResponse({"status": "error", "code": "bad_value",
                             "message": "day_type must be weekday or weekend"},
                            status_code=400)
    try:
        hour = int(body.get("hour", default.get("hour", 8)))
        if not 0 <= hour <= 23:
            raise ValueError
    except (TypeError, ValueError):
        return JSONResponse({"status": "error", "code": "bad_value",
                             "message": "hour must be a whole number 0-23"},
                            status_code=400)
    row = cal["by_hour"][day_type][hour]
    vehicles = body.get("vehicles", row.get("vehicles"))
    try:
        vehicles = None if vehicles is None else max(0, int(vehicles))
    except (TypeError, ValueError):
        return JSONResponse({"status": "error", "code": "bad_value",
                             "message": "vehicles must be a whole number"},
                            status_code=400)
    turns = cal.get("turn_weights") if body.get("apply_turns", True) else None
    if vehicles is None and not turns:
        return JSONResponse(
            {"status": "error", "code": "nothing_to_apply",
             "message": f"Nothing derivable for {day_type} {hour:02d}:00 and "
                        f"no turning counts in the report.",
             "notes": cal.get("notes", [])}, status_code=400)

    engine = simulation_engine
    if engine is None:
        return JSONResponse({"status": "error", "code": "not_ready",
                             "message": "Simulation engine not initialised"},
                            status_code=503)
    previous = engine.traffic_snapshot().get("turn_weights")
    try:
        engine.set_turn_weights(turns)
    except ValueError as error:
        return JSONResponse({"status": "error", "code": "bad_turns",
                             "message": str(error)}, status_code=400)
    population = (engine.set_population(vehicles=vehicles)
                  if vehicles is not None else None)
    record.applied = {
        "time": time.time(),
        "day_type": day_type, "hour": hour, "hour_figures": row,
        "vehicles_requested": vehicles,
        "turn_weights": turns, "previous_turn_weights": previous,
        "population": population,
    }
    return JSONResponse({"status": "ok", "applied": True,
                         "import_id": record.import_id, **record.applied})


@app.get("/api/traffic-flow/imports/{import_id}/compare")
async def traffic_flow_compare(import_id: str):
    from src.traffic_flow import TrafficFlowError, compare
    from src.traffic_bins import compare_bins
    try:
        record = _get_traffic_flow_service().require(import_id)
    except TrafficFlowError as error:
        return _traffic_flow_not_found(error)
    if simulation_engine is None:
        return JSONResponse({"status": "error", "code": "not_ready",
                             "message": "Simulation engine not initialised"},
                            status_code=503)
    snapshot = simulation_engine.traffic_snapshot()
    if record.kind == "traffic_bins":
        chosen = record.applied or (record.calibration or {}).get("default") or {}
        result = compare_bins(record.summary, record.calibration, snapshot,
                              chosen.get("day_type"), chosen.get("hour"))
    else:
        result = compare(record.summary, snapshot)
    return JSONResponse({"status": "ok", "import_id": import_id,
                         "kind": record.kind, **result})


@app.post("/api/traffic-flow/calibration/clear")
async def traffic_flow_clear():
    """Drop the measured vehicle mix and turn weights; later spawns go back
    to cars and turns back to the uniform choice. Agents already on the map
    are left as they are."""
    if simulation_engine is None:
        return JSONResponse({"status": "error", "code": "not_ready",
                             "message": "Simulation engine not initialised"},
                            status_code=503)
    simulation_engine.set_vehicle_mix(None)
    simulation_engine.set_turn_weights(None)
    return JSONResponse({"status": "ok", "vehicle_mix": None,
                         "turn_weights": None})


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


@app.post("/api/demo/realism")
async def load_realism_demo(request: Request):
    """
    Reset the live engine to the deterministic end-to-end realism scenario
    (src/experiments/realism.py): a car stopping at a red light, a car
    yielding at a zebra, a car yielding to a pedestrian in the carriageway,
    and an ambulance with EVA and signal preemption, among background
    traffic. The same builder tools/realism_scenario.py measures headless.

    Body (optional): {"seed": 2026}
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
    from src.experiments import realism
    try:
        subjects = realism.build(simulation_engine,
                                 seed=int(data.get("seed", realism.DEFAULT_SEED)))
    except Exception as error:
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=500)
    if not is_running:
        is_running = True
        simulation_task = asyncio.create_task(simulation_loop())
    return JSONResponse({"status": "ok", "subjects": subjects})


@app.post("/api/demo/corridor")
async def load_corridor_demo(request: Request):
    """
    Reset the live engine to a deterministic driving-realism scene
    (src/experiments/corridor.py): "queue" (ambulance behind a red-light
    queue), "moving" (ambulance behind moving traffic), "turn_left",
    "turn_right", "zebra" (ambulance held short of a zebra by a car pulled
    over beyond it). The same scenes tests/test_driving_realism.py measures.

    Body: {"scene": "queue"}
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
    from src.experiments import corridor
    try:
        subjects = corridor.build(simulation_engine, scene=str(data.get("scene", "queue")))
    except Exception as error:
        return JSONResponse({"status": "error", "message": str(error)},
                            status_code=400)
    if not is_running:
        is_running = True
        simulation_task = asyncio.create_task(simulation_loop())
    return JSONResponse({"status": "ok", "subjects": subjects})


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