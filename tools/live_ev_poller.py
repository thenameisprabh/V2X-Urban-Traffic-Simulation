#!/usr/bin/env python
"""
Poll a live server and log every emergency vehicle every 2 s.

    python tools/live_ev_poller.py http://localhost:8000 out.jsonl [minutes]

Read-only: GET /api/state and /api/metrics. For each emergency vehicle:
position, lane, speed, emergency state/cause if published, and the
stationary vehicles within 30 m of it; plus the mission record and the
independent observer's stops.
"""
import json
import math
import sys
import time
import urllib.request

BASE, OUT = sys.argv[1], sys.argv[2]
MINUTES = float(sys.argv[3]) if len(sys.argv) > 3 else 20


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read())


end = time.time() + MINUTES * 60
with open(OUT, "w") as fh:
    while time.time() < end:
        try:
            s = get("/api/state")
            evs = [v for v in s.get("vehicles", []) if v.get("is_emergency")]
            if evs:
                m = get("/api/metrics")
                rows = []
                for ev in evs:
                    near = [{"id": v["id"], "lane": v.get("lane_id"), "speed": v.get("speed_mps"),
                             "d": round(math.hypot(v["x"] - ev["x"], v["z"] - ev["z"]), 1),
                             "yield": v.get("yield_reason")}
                            for v in s["vehicles"] if v is not ev
                            and math.hypot(v["x"] - ev["x"], v["z"] - ev["z"]) < 30]
                    rows.append({"ev": ev, "near": sorted(near, key=lambda r: r["d"])[:8]})
                em = m.get("emergency", {})
                obs = [v for v in em.get("observer", {}).get("vehicles", [])]
                fh.write(json.dumps({"wall": round(time.time(), 1), "sim_t": m.get("simulation_time"),
                                     "evs": rows, "missions": em.get("missions"),
                                     "observer_stops": [o.get("stops") for o in obs][-1:],
                                     "gate_releases": em.get("emergency_gate_releases"),
                                     "beside_ignored": em.get("emergency_exit_beside_ignored")},
                                    default=str) + "\n")
                fh.flush()
        except Exception as exc:  # noqa: BLE001
            fh.write(json.dumps({"error": repr(exc)}) + "\n")
        time.sleep(2)
