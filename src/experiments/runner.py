"""
Running one experiment and collecting its metrics.

Every metric below is read from live engine state or from an independent
detector. Where a run cannot produce a figure — no emergency dispatched, so
no response time — the field is `None`, never 0, because a zero response
time would average into a comparison table as a very good result.
"""

import contextlib
import io
import math
import random
import time

from .config import ExperimentConfig, project_root


DEFAULT_MAP = "data/maps/keskustori.json"


class ExperimentResult:
    """One run's configuration, metrics and provenance."""

    def __init__(self, config, metrics, timeline=None, notes=None,
                 lidar=None, ai=None, wall_time_s=0.0):
        self.config = config
        self.metrics = metrics
        self.timeline = timeline or []
        self.notes = list(notes or [])
        self.lidar = lidar
        self.ai = ai
        self.wall_time_s = wall_time_s

    def to_dict(self, include_timeline=False):
        payload = {
            "config":      self.config.to_dict(),
            "metrics":     self.metrics,
            "notes":       self.notes,
            "lidar":       self.lidar,
            "ai":          self.ai,
            "wall_time_s": round(self.wall_time_s, 3),
        }
        if include_timeline:
            payload["timeline"] = self.timeline
        return payload

    def row(self):
        """One flat row, for a CSV or a comparison table."""
        metrics = self.metrics
        row = {
            "name":        self.config.name,
            "condition":   self.config.condition,
            "seed":        self.config.seed,
            "vehicles":    self.config.vehicles,
            "pedestrians": self.config.pedestrians,
            "weather":     self.config.weather,
            "duration_s":  self.config.duration_s,
        }
        for section in ("safety", "traffic", "v2x", "emergency",
                        "pedestrians", "performance"):
            for key, value in (metrics.get(section) or {}).items():
                if isinstance(value, (int, float, str, bool)) or value is None:
                    row[f"{section}.{key}"] = value
        if self.lidar:
            for key, value in (self.lidar.get("headline") or {}).items():
                row[f"lidar.{key}"] = value
        return row

    def __repr__(self):
        safety = self.metrics.get("safety", {})
        return (f"ExperimentResult({self.config.condition}/{self.config.seed}: "
                f"VV={safety.get('vehicle_vehicle_collisions')} "
                f"VP={safety.get('vehicle_pedestrian_collisions')})")


def run_experiment(config, progress=None):
    """
    Run one experiment and return an ExperimentResult.

    Args:
        config: an ExperimentConfig.
        progress: optional callable(fraction) for long runs.
    """
    if isinstance(config, dict):
        config = ExperimentConfig.from_dict(config)

    from src.road_network import RoadNetwork
    from src.simulation_engine import SimulationEngine

    started = time.perf_counter()
    notes = list(config.notes)

    map_path = config.map_path or str(project_root() / DEFAULT_MAP)
    random.seed(config.seed)
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(map_path)
        engine = SimulationEngine(network)

    # ── conditions ──────────────────────────────────────────────────────
    if config.v2x is not None:
        engine.configure_v2x(config.v2x)
    if config.weather and config.weather != "clear":
        engine.set_weather(config.weather, config.weather_intensity)

    # ── population ──────────────────────────────────────────────────────
    ai_report = None
    if config.ai_prompt:
        ai_report, prompt_notes = _apply_ai_prompt(engine, config)
        notes.extend(prompt_notes)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            engine.spawn_agents({"vehicles": config.vehicles,
                                 "pedestrians": config.pedestrians})

    # ── run ─────────────────────────────────────────────────────────────
    dt = config.dt
    warmup_ticks = int(config.warmup_s / dt)
    total_ticks = int((config.warmup_s + config.duration_s) / dt)
    emergency_tick = (int((config.warmup_s + config.emergency_at_s) / dt)
                      if config.emergency_at_s is not None else None)

    speeds = []
    stopped_ticks = 0
    vehicle_ticks = 0
    eva_yield_ticks = 0
    ica_yield_ticks = 0
    pvm_yield_ticks = 0
    eva_yielders = set()
    min_speed_mps = None
    timeline = []
    emergency_dispatch = None
    measure_started_at = None

    with contextlib.redirect_stdout(io.StringIO()):
        for tick in range(total_ticks):
            if emergency_tick is not None and tick == emergency_tick:
                emergency_dispatch = engine.spawn_emergency_response(
                    location=config.emergency_location)
            engine.update(dt)

            if tick < warmup_ticks:
                continue
            if measure_started_at is None:
                measure_started_at = engine.time

            for vehicle in engine.vehicles:
                speed = engine._vehicle_speed_mps(vehicle)
                speeds.append(speed)
                vehicle_ticks += 1
                if speed <= 0.15:
                    stopped_ticks += 1
                if min_speed_mps is None or speed < min_speed_mps:
                    min_speed_mps = speed

            for vehicle_id, reason in engine._yield_reasons.items():
                if reason == "EVA":
                    eva_yield_ticks += 1
                    eva_yielders.add(vehicle_id)
                elif reason == "ICA":
                    ica_yield_ticks += 1
                elif reason == "PVM":
                    pvm_yield_ticks += 1

            if tick % max(1, int(0.1 / dt)) == 0:
                # V2X messages are generated by get_state(), not by
                # update(). A headless run that never calls it would report
                # zero messages and a null PDR while the causal yielding
                # measured above plainly happened. Polling at 10 Hz matches
                # what the live server does and makes the throughput
                # figures comparable with it.
                engine.get_state()

            if tick % max(1, int(5.0 / dt)) == 0:
                live = engine.get_metrics()
                timeline.append({
                    "time":          round(engine.time, 2),
                    "vehicles":      live["vehicles"]["active"],
                    "average_speed_mps": live["vehicles"]["average_speed_mps"],
                    "stopped":       live["vehicles"]["stopped"],
                    "queue_length":  live["vehicles"]["queue_length"],
                    "pedestrians_waiting": live["pedestrians"]["waiting"],
                })
            if progress is not None and tick % 600 == 0:
                progress(tick / total_ticks)

    final = engine.get_metrics()
    compliance = final["safety"]["signal_compliance"]
    elapsed = time.perf_counter() - started
    measured_s = engine.time - (measure_started_at or engine.time)

    # ── emergency ───────────────────────────────────────────────────────
    emergency = _emergency_metrics(engine, emergency_dispatch, eva_yielders)

    metrics = {
        "safety": {
            "vehicle_vehicle_collisions":
                final["safety"]["vehicle_vehicle_collisions"],
            "vehicle_pedestrian_collisions":
                final["safety"]["vehicle_pedestrian_collisions"],
            "near_misses":        final["safety"]["near_misses"],
            "min_separation_m":   final["safety"]["min_separation_m"],
            # Independently detected, not asserted — src/safety/.
            "signal_violations":  compliance["red_light_violations"],
            "valid_stops":        compliance["valid_stops"],
            "green_releases":     compliance["green_releases"],
            "stop_line_crossings": compliance["stop_line_crossings"],
            "committed_yellow_crossings":
                compliance["committed_yellow_crossings"],
            "ica_conflicts":      final["safety"]["ica_conflicts"],
            "deadlocks_resolved": getattr(engine, "_deadlocks_resolved", 0),
            "progress_violations":
                getattr(engine, "_progress_violations_total", 0),
        },
        "traffic": {
            "average_speed_mps": (round(sum(speeds) / len(speeds), 3)
                                  if speeds else None),
            "min_speed_mps":     (round(min_speed_mps, 3)
                                  if min_speed_mps is not None else None),
            "max_speed_mps":     (round(max(speeds), 3) if speeds else None),
            "stopped_fraction":  (round(stopped_ticks / vehicle_ticks, 4)
                                  if vehicle_ticks else None),
            "final_vehicles":    final["vehicles"]["active"],
            "final_queue_length": final["vehicles"]["queue_length"],
            "vehicle_ticks":     vehicle_ticks,
        },
        "pedestrians": {
            "final_active":   final["pedestrians"]["active"],
            "crossing":       final["pedestrians"]["crossing"],
            "waiting":        final["pedestrians"]["waiting"],
            "vehicles_yielding": final["pedestrians"]["vehicles_yielding"],
            "pvm_yield_ticks": pvm_yield_ticks,
        },
        "v2x": {
            "enabled":          engine.v2x_channel.config.enabled,
            "messages_total":   final["v2x"]["messages_total"],
            "delivered":        final["v2x"]["delivered"],
            "pdr":              final["v2x"]["pdr"],
            "channel_offered":  engine.v2x_channel.statistics()["offered"],
            "channel_delivered": engine.v2x_channel.statistics()["delivered"],
            "channel_pdr":      engine.v2x_channel.statistics()["pdr"],
            "eva_yield_ticks":  eva_yield_ticks,
            "eva_yielding_vehicles": len(eva_yielders),
            "ica_yield_ticks":  ica_yield_ticks,
            # Causal ledger totals: how many message->response episodes
            # occurred and how many individual vehicle responses they
            # produced. See src/v2x_events.py V2XEventLog.summary.
            "causal_events":    final["v2x"]["events"].get("total_events"),
            "causal_responses": final["v2x"]["events"].get("total_responses"),
        },
        "emergency": emergency,
        "performance": {
            "wall_time_s":     round(elapsed, 3),
            "simulated_s":     round(engine.time, 2),
            "measured_s":      round(measured_s, 2),
            "ticks":           engine.tick,
            "ticks_per_wall_s": (round(engine.tick / elapsed, 1)
                                 if elapsed > 0 else None),
            "realtime_factor": (round(engine.time / elapsed, 2)
                                if elapsed > 0 else None),
        },
        "weather": final["weather"],
    }

    # ── optional LiDAR reconstruction of the final state ────────────────
    lidar_report = None
    if config.lidar_scan:
        lidar_report, lidar_notes = _lidar_scan(engine, network, config)
        notes.extend(lidar_notes)

    return ExperimentResult(config, metrics, timeline=timeline, notes=notes,
                            lidar=lidar_report, ai=ai_report,
                            wall_time_s=elapsed)


def _emergency_metrics(engine, dispatch, eva_yielders):
    """
    Emergency response figures, or None where the run produced none.

    A run with no emergency reports None for every field rather than 0 —
    a zero response time would average into a comparison as an excellent
    result.
    """
    if dispatch is None:
        return {"dispatched": False, "response_time_s": None,
                "time_to_destination_s": None, "arrived": None,
                "yielding_vehicles": None, "preemptions": None,
                "preemption_transition_s": None,
                "mission_state": None, "closest_distance_m": None}

    log = list(getattr(engine, "_emergency_log", []))
    active = list(engine.emergency_missions.values())
    mission = None
    vehicle_id = dispatch.get("vehicle_id")
    for candidate in active:
        if candidate.vehicle_id == vehicle_id:
            mission = candidate.to_dict()
            break
    if mission is None:
        for entry in reversed(log):
            entry_dict = entry.to_dict() if hasattr(entry, "to_dict") else entry
            if entry_dict.get("vehicle_id") == vehicle_id:
                mission = entry_dict
                break

    transitions = [episode["transition_time_s"]
                   for episode in engine.intersection_manager.preemption_log
                   if episode.get("transition_time_s") is not None]

    response_time = None
    if mission and mission.get("arrived_time") is not None:
        response_time = round(mission["arrived_time"]
                              - mission["dispatched_time"], 2)

    return {
        "dispatched":        True,
        "vehicle_id":        vehicle_id,
        "mission_state":     (mission or {}).get("state"),
        "arrived":           bool(mission and mission.get("arrived_time")),
        # Dispatch -> arrival at the scene. None when it never arrived,
        # which is itself a finding.
        "response_time_s":   response_time,
        "time_to_destination_s": response_time,
        "closest_distance_m": (mission or {}).get("closest_distance_m"),
        "yielding_vehicles": len(eva_yielders),
        # Completed preemption episodes. An episode still in progress at
        # the end of the run has not been logged yet, so 
        # is reported beside it rather than letting a live preemption read
        # as "no preemption happened".
        "preemptions":       len(engine.intersection_manager.preemption_log),
        "preemptions_active": sum(
            1 for state in engine.intersection_manager.preemption_states().values()
            if state != "NONE"),
        "preemption_transition_s": (round(sum(transitions) / len(transitions), 2)
                                    if transitions else None),
        "preempted_intersections": len((mission or {})
                                       .get("preempted_intersections", [])),
    }


def _apply_ai_prompt(engine, config):
    """
    Interpret a natural-language prompt and apply it.

    Records which path actually ran — a configured provider, or the
    deterministic fallback — so no report can imply an AI was active when
    none was.
    """
    from src.ai import ScenarioInterpreter
    from src.prompt_parser import PromptParser
    from src.scenario_manager import ScenarioManager

    notes = []
    interpreter = ScenarioInterpreter(
        fallback_parser=PromptParser(), road_network=engine.road_network)
    with contextlib.redirect_stdout(io.StringIO()):
        interpretation = interpreter.interpret(config.ai_prompt)
        outcome = ScenarioManager().execute(interpretation.scenario, engine)

    described = interpreter.describe()
    if described.get("fallback_active"):
        notes.append(
            "AI condition ran on the DETERMINISTIC FALLBACK parser: no "
            f"provider is configured ({described.get('provider')}). The "
            "scenario was still interpreted and validated, but no model "
            "was called.")
    return ({
        "prompt":        config.ai_prompt,
        "source":        interpretation.source,
        "provider":      described.get("provider"),
        "available":     described.get("available"),
        "fallback_active": described.get("fallback_active"),
        "scenario":      interpretation.scenario.model_dump(mode="json"),
        "outcome":       outcome,
    }, notes)


def _lidar_scan(engine, network, config):
    """
    Reconstruct the final traffic state from a synthetic scan and score it.

    Synthetic, from the authoritative map, so ground truth is exact — and
    labelled synthetic in the result, because a reconstruction figure from
    generated data must never read as a field measurement.
    """
    notes = []
    try:
        from src.lidar import PipelineConfig, run_pipeline
        from src.lidar.synthetic import (generate_from_map,
                                         pedestrians_from_engine,
                                         vehicles_from_engine)
        from src.lidar.validation import validate as validate_environment
    except ImportError as error:
        return None, [f"LiDAR condition requested but unavailable: {error}"]

    with contextlib.redirect_stdout(io.StringIO()):
        cloud, truth = generate_from_map(
            network, seed=config.seed, ground_density=4.0,
            vehicles=vehicles_from_engine(engine),
            pedestrians=pedestrians_from_engine(engine))
        result = run_pipeline(cloud, PipelineConfig(
            voxel_size=0.25, denoise=False, cluster_tolerance=0.6,
            seed=config.seed))
        scored = validate_environment(
            result, truth, expected_junctions=len(network.intersections))

    notes.append(
        "LiDAR figures come from a SYNTHETIC scan generated from the "
        "authoritative map (exact ground truth). See GENERATOR_LIMITATIONS "
        "in src/lidar/synthetic.py; they are not field measurements.")
    return {
        "synthetic":   True,
        "points":      len(cloud),
        "elapsed_s":   result.report["elapsed_s"],
        "objects":     result.report["objects"],
        "headline":    scored["headline"],
        "graph":       scored["graph"],
        "notes":       result.environment.notes,
    }, notes
