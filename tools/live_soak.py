#!/usr/bin/env python
"""
Live-server soak, read only through the public HTTP API.

    python tools/live_soak.py [base_url] [minutes] [server_log] [out.json]

Polls /api/metrics every 5 s for `minutes` and reports, from the server's
own figures: ticks advanced, measured tick rate, collisions, red-light
violations (independent detector), pedestrian conflict buckets
(independent detector), V2X events and causal responses, and the number of
error lines the server wrote to its log during the window. Nothing is
inferred: every figure is the API's, sampled at the start and end.
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
LOG = sys.argv[3] if len(sys.argv) > 3 else None
OUT = sys.argv[4] if len(sys.argv) > 4 else None


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def log_errors():
    if not LOG:
        return None
    try:
        with open(LOG, encoding="utf-8", errors="replace") as fh:
            return sum(1 for line in fh if "❌" in line or "Traceback" in line
                       or "[ERROR]" in line)
    except OSError:
        return None


start = get("/api/metrics")
err0 = log_errors()
t0 = time.time()
samples, api_failures = [], 0
while time.time() - t0 < MINUTES * 60:
    time.sleep(5)
    try:
        m = get("/api/metrics")
        samples.append({"wall_s": round(time.time() - t0, 1),
                        "ticks": m.get("simulation_ticks"),
                        "tick_rate_hz": m.get("tick_rate_hz"),
                        "vehicles": m["vehicles"]["active"],
                        "collisions": m["safety"]["collisions"]})
    except Exception:
        api_failures += 1
end = get("/api/metrics")
err1 = log_errors()
wall = time.time() - t0

s0, s1 = start["safety"], end["safety"]
c1 = end["pedestrians"]["conflicts"]
rates = [x["tick_rate_hz"] for x in samples if x["tick_rate_hz"]]
report = {
    "window_wall_s": round(wall, 1),
    "ticks_advanced": end["simulation_ticks"] - start["simulation_ticks"],
    "sim_seconds_advanced": round(end["simulation_time"] - start["simulation_time"], 1),
    "measured_ticks_per_wall_s": round((end["simulation_ticks"] - start["simulation_ticks"]) / wall, 1),
    "server_tick_rate_hz_min_mean_max": (
        [round(min(rates), 1), round(sum(rates) / len(rates), 1), round(max(rates), 1)]
        if rates else None),
    "vehicles_end": end["vehicles"]["active"],
    "pedestrians_end": end["pedestrians"]["active"],
    "collisions_vv_new": s1["vehicle_vehicle_collisions"] - s0["vehicle_vehicle_collisions"],
    "collisions_vp_new": s1["vehicle_pedestrian_collisions"] - s0["vehicle_pedestrian_collisions"],
    "red_light_violations_new": (s1["signal_compliance"]["red_light_violations"]
                                 - s0["signal_compliance"]["red_light_violations"]),
    "pedestrian_conflicts_cumulative": {k: c1[k] for k in (
        "under_yields", "over_yields", "over_yields_hard", "justified_yields",
        "worst_unyielded_gap_m", "distinct_encounters", "resolved_encounters")},
    "v2x_events": {k: end["v2x"]["events"].get(k) for k in ("total_events", "total_responses")},
    "server_error_lines_new": (None if err0 is None or err1 is None else err1 - err0),
    "api_poll_failures": api_failures,
}
print(json.dumps(report, indent=2))
if OUT:
    with open(OUT, "w") as fh:
        json.dump({"report": report, "samples": samples}, fh, indent=1)
