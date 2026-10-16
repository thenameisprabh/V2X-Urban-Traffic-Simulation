#!/usr/bin/env python
"""
Scenario traces read from real simulation state, tick by tick.

    python tools/trace_scenarios.py [out_dir]

Produces four traces, each a sequence of timestamped states the engine was
actually in, with the transition that makes it a trace called out:

  RED         approaches -> stops -> remains stopped -> GREEN -> proceeds
  PEDESTRIAN  pedestrian on crossing -> vehicle slows/stops -> pedestrian
              clears -> vehicle proceeds
  EMERGENCY   dispatched -> EVA -> vehicles yield -> preemption ->
              proceeds -> destination -> cleared
  LIDAR       file imported -> cloud processed -> environment -> road graph
              -> candidate previewed -> apply refused with its reason

Nothing is scripted to "pass". The RED and PEDESTRIAN traces control only
the input (a forced signal phase, a pedestrian placed on a crossing); every
vehicle state in them is the engine's own. The EMERGENCY trace controls
nothing after dispatch.
"""

import contextlib
import io
import json
import math
import os
import random
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)

from src.road_network import RoadNetwork                    # noqa: E402
from src.simulation_engine import SimulationEngine          # noqa: E402

DT = 1.0 / 60.0
OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts/traces"
os.makedirs(OUT, exist_ok=True)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def write(name, lines, data):
    with open(os.path.join(OUT, name + ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("\n".join(lines))
    print()


# ── RED ──────────────────────────────────────────────────────────────────

def trace_red():
    from test_signal_compliance_hard import Approach
    a = Approach(speed_mps=12.0, gap_m=60.0)
    rows, events = [], []
    phase = "RED"
    stopped_at = None
    for tick in range(60 * 40):
        if tick == 60 * 25:
            phase = "GREEN"
            events.append(f"t={tick * DT:6.2f}s  signal forced GREEN (input)")
        a.hold(phase)
        with quiet():
            a.engine.update(DT)
        speed = a.engine._vehicle_speed_mps(a.vehicle)
        gap = a.gap_m()
        state = a.manager.get_signal_state(a.intersection_id, a.group)
        if stopped_at is None and speed < 0.05 and state == "RED":
            stopped_at = tick
            events.append(f"t={tick * DT:6.2f}s  STOPPED {gap:.2f} m short of the line on RED")
        if tick % 60 == 0 or (phase == "GREEN" and tick % 15 == 0 and tick < 60 * 28):
            rows.append({"t": round(tick * DT, 2), "signal": state,
                         "speed_mps": round(speed, 3),
                         "gap_to_stop_line_m": round(gap, 2) if gap > -900 else "past line",
                         "lane": a.vehicle.lane_id})
    held = [r for r in rows if r["signal"] == "RED" and r["t"] >= (stopped_at or 0) * DT]
    proceeded = [r for r in rows if r["signal"] == "GREEN" and r["speed_mps"] > 1.0]
    lines = ["RED-LIGHT TRACE  (intersection %s, approach group %s)" % (a.intersection_id, a.group),
             "vehicle starts 60 m out at 12.0 m/s; signal held RED for 25 s, then GREEN",
             "-" * 72]
    lines += [f"t={r['t']:6.2f}s  {r['signal']:<6} speed {r['speed_mps']:7.3f} m/s   "
              f"gap {r['gap_to_stop_line_m']}" for r in rows]
    lines += ["-" * 72] + events
    lines.append(f"remained stopped on RED for {len(held)} consecutive 1-s samples; "
                 f"max speed while held {max([r['speed_mps'] for r in held] or [0]):.3f} m/s")
    lines.append("proceeded on GREEN: " + ("yes, first at t=%.2fs" % proceeded[0]["t"] if proceeded else "NO"))
    lines.append(f"independent detector: red-light violations = {a.violations}, "
                 f"stop-line guard holds = {a.engine.stop_line_guard_holds}")
    spat = [e for e in a.engine.v2x_events.recent(50) if e["type"] == "SPAT"]
    if spat:
        r = spat[0]["responders"][0]
        lines.append(f"SPaT ledger: {spat[0]['trigger_id']} -> {r['id']} {r['response']} "
                     f"{r['speed_before_mps']:.2f} -> {r['speed_after_mps']:.2f} m/s")
    write("red_light", lines, {"rows": rows, "events": events,
                               "violations": a.violations})


# ── PEDESTRIAN ───────────────────────────────────────────────────────────

def trace_pedestrian():
    from test_pedestrian_conflict import Crossing
    c = Crossing(speed_mps=10.0, gap_m=45.0)
    ped = c.pin(c.place_pedestrian(progress=0.5))
    rows, events = [], []
    released = False
    for tick in range(60 * 30):
        if tick == 60 * 15 and not released:
            c.unpin()
            released = True
            events.append(f"t={tick * DT:6.2f}s  pedestrian released to finish crossing (input)")
        c.run(1)
        speed = c.speed()
        if tick % 60 == 0:
            p = next((x for x in c.engine.pedestrians if x.id == ped.id), None)
            rows.append({"t": round(tick * DT, 2),
                         "ped_state": p.state if p else "gone",
                         "ped_progress": round(p.cross_progress, 2) if p and p.state == "CROSSING" else None,
                         "vehicle_speed_mps": round(speed, 3),
                         "gap_to_crossing_m": round(c.gap_to_crossing_m(), 2)
                         if c.gap_to_crossing_m() > -900 else "past",
                         "ped_factor": round(c.engine._last_pedestrian_factors.get("subject", 1.0), 3)})
    lines = ["PEDESTRIAN TRACE  (midblock crossing %s on %s)" % (c.crosswalk_id, c.lane_id),
             "vehicle 45 m out at 10 m/s; pedestrian pinned mid-crossing for 15 s, then released",
             "-" * 72]
    lines += [f"t={r['t']:6.2f}s  ped {r['ped_state']:<9} progress {str(r['ped_progress']):<5} "
              f"vehicle {r['vehicle_speed_mps']:6.3f} m/s  gap {r['gap_to_crossing_m']}  "
              f"ped factor {r['ped_factor']}" for r in rows]
    det = c.engine.pedestrian_conflict.summary()
    lines += ["-" * 72] + events
    lines.append(f"detector: conflicts {det['conflicts_detected']}, justified {det['justified_yields']}, "
                 f"under-yields {det['under_yields']}, encounters resolved "
                 f"{det['resolved_encounters']}/{det['distinct_encounters']}")
    lines.append(f"vehicle/pedestrian collisions: {c.engine.collision_count_vehicle_pedestrian}")
    pvm = [e for e in c.engine.v2x_events.recent(50) if e["type"] == "PVM"]
    if pvm:
        r = pvm[0]["responders"][0]
        lines.append(f"PVM ledger: {pvm[0]['trigger_id']} -> {r['id']} {r['response']} "
                     f"{r['speed_before_mps']:.2f} -> {r['speed_after_mps']:.2f} m/s")
    write("pedestrian", lines, {"rows": rows, "events": events, "detector": det})


# ── EMERGENCY ────────────────────────────────────────────────────────────

def trace_emergency(seed=1234):
    random.seed(seed)
    with quiet():
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        e = SimulationEngine(rn)
        e.spawn_agents({"vehicles": 40, "pedestrians": 25})
        for _ in range(60 * 15):
            e.update(DT)
        d = e.spawn_emergency_response()
    ev_id = d["vehicle_id"]
    t0 = e.time
    rows, events, seen = [], [], set()
    last_state = None
    for tick in range(60 * 180):
        with quiet():
            e.update(DT)
        ms = e.emergency_missions.get(ev_id)
        ev = next((v for v in e.vehicles if v.id == ev_id), None)
        rel = e.time - t0
        if ms and ms.state != last_state:
            events.append(f"t+{rel:6.2f}s  mission {ms.state}")
            last_state = ms.state
        for iid, st in e.intersection_manager.preemption_states().items():
            if st != "NONE" and (iid, st) not in seen:
                seen.add((iid, st))
                events.append(f"t+{rel:6.2f}s  preemption {iid}: {st}")
        if ev is None:
            events.append(f"t+{rel:6.2f}s  mission CLEARED, vehicle removed")
            break
        if tick % 120 == 0:
            rows.append({"t": round(rel, 2), "state": ms.state if ms else None,
                         "dist_to_target_m": round(ms.current_distance_m, 1)
                         if ms and ms.current_distance_m is not None else None,
                         "speed_mps": round(e._vehicle_speed_mps(ev), 2),
                         "vehicles_yielding": ms.vehicles_yielding if ms else None,
                         "eta_estimate_s": round(ms.eta_s, 1) if ms and ms.eta_s else None})
    m = e.get_metrics()
    eva = [x for x in e.v2x_events.recent(200) if x["type"] == "EVA"]
    lines = [f"EMERGENCY TRACE  (seed {seed}, 40 vehicles, 25 pedestrians, "
             f"{d.get('label')} dispatched to {d.get('target_id', 'primary junction')})",
             "-" * 72]
    lines += [f"t+{r['t']:6.2f}s  {str(r['state']):<11} dist {str(r['dist_to_target_m']):>6} m  "
              f"speed {r['speed_mps']:5.2f} m/s  yielding {r['vehicles_yielding']}  "
              f"ETA est {r['eta_estimate_s']}" for r in rows]
    lines += ["-" * 72] + events
    if eva:
        responders = [r for x in eva for r in x["responders"] if not r["id"].startswith("signal:")]
        slowed = [r for r in responders if r["speed_after_mps"] < r["speed_before_mps"]]
        lines.append(f"EVA ledger: {len(eva)} episode(s), {len(responders)} vehicle responses, "
                     f"{len(slowed)} with a measured slowdown")
        if slowed:
            r = slowed[0]
            lines.append(f"  e.g. {r['id']} at {r['distance_m']} m: "
                         f"{r['speed_before_mps']:.2f} -> {r['speed_after_mps']:.2f} m/s")
    em = m["emergency"]
    lines.append(f"preemption episodes {len(em['preemption_episodes'])}, withdrawals "
                 f"{em['preempt_withdrawal_count']}, emergency gate releases "
                 f"{em['emergency_gate_releases']}")
    s = m["safety"]
    lines.append(f"safety: VV {s['vehicle_vehicle_collisions']}  VP {s['vehicle_pedestrian_collisions']}  "
                 f"red violations {s['signal_violations']}  emergency exceptions "
                 f"{s['signal_compliance']['emergency_exceptions']}")
    write("emergency", lines, {"rows": rows, "events": events,
                               "emergency": em, "safety": s})


# ── LIDAR ────────────────────────────────────────────────────────────────

def trace_lidar():
    from src.lidar import LidarImportService, write_pcd
    from src.lidar.synthetic import generate_from_map
    with quiet():
        rn = RoadNetwork()
        rn.load_from_json("data/maps/keskustori.json")
        cloud, _truth = generate_from_map(rn, seed=7, ground_density=1.5)
    path = os.path.join(tempfile.gettempdir(), "trace_full_scan.pcd")
    write_pcd(cloud, path)
    svc = LidarImportService(storage_dir=os.path.join(tempfile.gettempdir(), "trace_cand"))
    rec = svc.import_file(path)
    st = rec.stats
    pv = svc.preview(rec.import_id)
    ap = svc.apply(rec.import_id, apply_callback=lambda c: "would swap")
    stages = [s["stage"] for s in rec.pipeline_report["stages"]]
    lines = ["LIDAR IMPORT TRACE  (SYNTHETIC full-city scan written to a real .pcd file)",
             "-" * 72,
             f"1 file imported      {os.path.basename(path)}  {st['file']['size_bytes'] / 1048576:.1f} MiB",
             f"2 cloud processed    {st['point_count']:,} points -> {st['points_after_preprocessing']:,} "
             f"after preprocessing; stages: {', '.join(stages)}",
             f"  bounding box       {st['bounding_box']['min']} .. {st['bounding_box']['max']}",
             f"3 environment        ground {st['ground_points']:,} pts, {st['road_regions']} road regions, "
             f"carriageway {st['carriageway_area_m2']} m2, {st['objects']} objects, {st['markings']} markings",
             f"4 road graph         {st['graph_nodes']} nodes, {st['graph_edges']} edges, "
             f"connected={st['graph_connected']}",
             f"5 candidate map      {st['road_segments']} road segments, {st['lanes']} lanes, "
             f"{st['intersections']} intersections, structurally valid={st['structurally_valid']}",
             f"6 preview            {len(pv['roads'])} roads drawable, is_candidate_only={pv['is_candidate_only']}",
             f"7 apply              {ap['status']} [{ap.get('code')}]: {ap.get('message')}",
             f"  authoritative map untouched: {ap['authoritative_map_untouched']}",
             f"  pipeline {st['pipeline_elapsed_s']} s, total {st['total_elapsed_s']} s"]
    write("lidar_import", lines, {"stats": st, "apply": ap})


if __name__ == "__main__":
    which = set(sys.argv[2:]) or {"red", "pedestrian", "emergency", "lidar"}
    if "red" in which:
        trace_red()
    if "pedestrian" in which:
        trace_pedestrian()
    if "emergency" in which:
        trace_emergency()
    if "lidar" in which:
        trace_lidar()
