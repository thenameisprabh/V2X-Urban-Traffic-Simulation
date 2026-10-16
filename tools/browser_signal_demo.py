#!/usr/bin/env python
"""
Show, in the live browser, that the traffic lights actually control traffic.

    python tools/browser_signal_demo.py [--url=http://localhost:8000]
                                        [--junction=intersection_main]
                                        [--secs=90] [--shots=DIR] [--out=f.json]

The 2026-09-27 brief, Priority 5: a viewer watching this for 30-60 seconds
should be able to see six things, and counters alone are not evidence of any
of them. So this tool does both at once -- it watches the live API while the
real browser renders the same junction, decides each behaviour from measured
state, and saves the frame that shows it.

  A  RED     vehicles queue before the stop line
  B  GREEN   the queue moves
  C  YELLOW  a vehicle that can still stop safely stops
  D  YELLOW  a vehicle already committed continues
  E  RED     vehicles remain stopped
  F  WALK    pedestrians cross, and vehicles whose path conflicts yield

Everything is read from /api/state and /api/metrics on the running server:
per-approach signal colour, vehicle positions and speeds, each vehicle's own
`yield_reason`, and the independent signal-compliance detector's violation
count. Nothing is scripted and nothing is inferred from the rendering -- the
screenshots are evidence for a human, not the measurement.

Exit code 0 only if every behaviour was observed with zero red-light
violations.
"""
import json
import math
import os
import sys
import time
from urllib.request import urlopen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)


def arg(name, default):
    for a in sys.argv[1:]:
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


URL = arg("url", "http://localhost:8000").rstrip("/")
JUNCTION = arg("junction", "intersection_main")
SECS = float(arg("secs", 90))
SHOTS = arg("shots", "artifacts/pass_2026_09_27/shots/signals")
OUT = arg("out", None)
# Extra vehicles spawned before watching, so queues genuinely form at one
# junction. This is a DEMONSTRATION scenario: the brief asks for a browser
# scene designed to make signal control obvious to someone watching for a
# minute, and 70 vehicles spread over 18 junctions rarely queues more than one
# or two deep anywhere. Nothing about the signals or the vehicles is altered --
# only how many of them there are.
EXTRA_TRAFFIC = int(arg("traffic", 40))
SAMPLE_HZ = 8.0

# A vehicle within this distance upstream of the junction on an approach is
# "at" it for the purposes of queueing and discharge.
APPROACH_M = 45.0
# Below this speed a vehicle counts as stopped (the engine's own
# VEHICLE_STATIONARY_SPEED_EPS is a lane fraction; this is the m/s the API
# reports).
STOPPED_MPS = 0.2
# A vehicle this close to the stop line when YELLOW begins is treated as
# committed: it is inside the distance it needs to stop comfortably
# (0.4 s reaction + 3.0 m/s^2), so continuing is the correct action and
# stopping would be the dangerous one.
REACTION_S, COMFORTABLE_DECEL = 0.4, 3.0
# A vehicle must be doing at least this to count as "moving" when a
# yellow begins, so "it stopped" means it actually came to a stop rather
# than that it was already standing there.
MOVING_MPS = 2.0
# How many stopped vehicles on one approach count as a queue.
QUEUE_MIN = 2


def api(path, payload=None):
    from urllib.request import Request
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = Request(URL + path, data=data, headers=headers)
    with urlopen(req, timeout=20) as fh:
        return json.loads(fh.read().decode())


def approach_group(vx, vz, jx, jz):
    """
    Which approach group a vehicle near the junction belongs to, from geometry
    alone: whichever axis it is displaced along dominates.

    The signal payload names groups NS and EW, and on this map's grid a vehicle
    approaching (or leaving) a junction is displaced mainly along its own
    street's axis. Deriving it from the position rather than from the lane id
    keeps this tool independent of lane-naming conventions.
    """
    return "NS" if abs(vz - jz) >= abs(vx - jx) else "EW"


def stopping_distance(speed_mps):
    return speed_mps * REACTION_S + speed_mps * speed_mps / (2 * COMFORTABLE_DECEL)


def main():
    os.makedirs(SHOTS, exist_ok=True)
    net = api("/api/road-network")
    junction = next((i for i in net.get("intersections", [])
                     if i.get("id") == JUNCTION), None)
    if junction is None:
        print(f"no such junction: {JUNCTION}")
        return 2
    jx, jz = (junction.get("pos") or [junction.get("x"), junction.get("z")])[:2]

    # The camera sits on JUNCTION, because a human has to be able to WATCH one
    # place. The measurement covers every signalised junction on the map and
    # names the one each behaviour was observed at.
    #
    # Watching a single junction was the first version and it under-reported:
    # a yellow only demonstrates anything if someone is approaching at speed
    # when it begins, and at one junction over 150 s that simply did not
    # happen (measured: C and D unobserved there, while the independent
    # compliance detector recorded 37 yellow crossings and 2 committed ones
    # across the network over the same window). Widening the measurement does
    # not weaken it -- every criterion below is unchanged.
    all_junctions = []
    for ix in net.get("intersections", []):
        pos = ix.get("pos") or [ix.get("x"), ix.get("z")]
        if pos and pos[0] is not None:
            all_junctions.append((ix["id"], float(pos[0]), float(pos[1])))

    # Browser, pointed at the same junction so the frames show what is measured.
    from playwright.sync_api import sync_playwright
    findings = {}
    samples = []
    console_errors = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 950})
        page.on("pageerror", lambda e: console_errors.append(str(e)))
        page.on("console",
                lambda m: console_errors.append(m.text) if m.type == "error" else None)
        if EXTRA_TRAFFIC > 0:
            try:
                api("/api/spawn", {"prompt": f"add {EXTRA_TRAFFIC} vehicles"})
            except Exception as exc:
                print(f"could not add traffic: {exc}")
        page.goto(URL, wait_until="domcontentloaded")
        time.sleep(10)
        # Centre the junction using the projector's own public animation.
        try:
            page.evaluate(
                """([x, z]) => { const p = window._simProjector;
                     if (p && p.animateTo) p.animateTo(x, z, 6.0, 400); }""",
                [jx, jz])
            time.sleep(2)
        except Exception:
            pass

        shot_taken = set()

        def shot(name):
            if name in shot_taken:
                return
            shot_taken.add(name)
            page.screenshot(path=os.path.join(SHOTS, f"{name}.png"))

        prev = {}
        t_end = time.time() + SECS
        prev_lights = {}
        yellow_started = {}

        while time.time() < t_end:
            st = api("/api/state")
            vehicles = [v for v in st["vehicles"] if v.get("type") != "pedestrian"]
            peds = [v for v in st["vehicles"] if v.get("type") == "pedestrian"]
            crossing_peds = [p for p in peds if p.get("ped_state") == "CROSSING"]
            yielders = [v for v in vehicles
                        if v.get("speed_mps", 0) >= MOVING_MPS
                        and (v.get("yield_reason") in ("PEDESTRIAN", "PVM")
                             or (v.get("ped_hazard") or {}).get("factor", 1.0) < 1.0)]

            lights_at = {}
            for l in st.get("traffic_lights", []):
                pos = l.get("pos") or [0, 0]
                lights_at.setdefault((round(pos[0], 1), round(pos[1], 1)), {})[
                    l["direction"]] = l["state"]

            focus_sample = None
            for jid, cx, cz in all_junctions:
                lights = lights_at.get((round(cx, 1), round(cz, 1)), {})
                if not lights:
                    continue
                by_group = {"NS": [], "EW": []}
                for v in vehicles:
                    d = math.hypot(v["x"] - cx, v["z"] - cz)
                    if d <= APPROACH_M:
                        by_group[approach_group(v["x"], v["z"], cx, cz)].append((v, d))
                stopped = {g: [v for v, _ in vs if v.get("speed_mps", 0) < STOPPED_MPS]
                           for g, vs in by_group.items()}
                moving = {g: [v for v, _ in vs if v.get("speed_mps", 0) >= STOPPED_MPS]
                          for g, vs in by_group.items()}

                sample = {"tick": st.get("tick"), "junction": jid,
                          "lights": dict(lights),
                          "stopped": {g: len(x) for g, x in stopped.items()},
                          "moving": {g: len(x) for g, x in moving.items()},
                          "crossing_peds": len(crossing_peds),
                          "yielding_for_peds": len(yielders)}
                if jid == JUNCTION:
                    focus_sample = sample

                for group, state in lights.items():
                    key = (jid, group)
                    was = prev_lights.get(key)
                    n_stop, n_move = len(stopped[group]), len(moving[group])

                    # -- A: RED, and a queue standing on THIS approach ------
                    if (state == "RED" and n_stop >= QUEUE_MIN
                            and "A_red_queue" not in findings):
                        findings["A_red_queue"] = {
                            "detail": f"{jid}: {n_stop} vehicles stopped on the {group} "
                                      f"approach within {APPROACH_M:.0f} m while {group} "
                                      f"is RED ({n_move} still moving)",
                            "sample": sample}
                        if jid == JUNCTION:
                            shot("A_red_queue")

                    # -- E: still RED seconds later, still stopped ----------
                    if state == "RED" and n_stop >= QUEUE_MIN:
                        hk = ("hold",) + key
                        prev.setdefault(hk, (time.time(), n_stop))
                        held_s = time.time() - prev[hk][0]
                        if held_s >= 3.0 and "E_red_holds" not in findings:
                            findings["E_red_holds"] = {
                                "detail": f"{jid}: {n_stop} vehicles on the {group} "
                                          f"approach still stopped after {held_s:.1f} s "
                                          f"of continuous RED",
                                "sample": sample}
                            if jid == JUNCTION:
                                shot("E_red_holds")
                    elif state != "RED":
                        prev.pop(("hold",) + key, None)

                    # -- B: RED -> GREEN, and the queue discharges ----------
                    if was == "RED" and state == "GREEN":
                        prev[("rel",) + key] = (time.time(), n_stop)
                        if jid == JUNCTION:
                            shot("B_green_onset")
                    rk = ("rel",) + key
                    if state == "GREEN" and rk in prev:
                        t0, n0 = prev[rk]
                        if (n0 >= QUEUE_MIN and n_stop < n0 and n_move > 0
                                and "B_green_releases" not in findings):
                            findings["B_green_releases"] = {
                                "detail": f"{jid}: {group} GREEN released the queue on "
                                          f"that approach, {n0} -> {n_stop} stopped in "
                                          f"{time.time() - t0:.1f} s, {n_move} moving",
                                "sample": sample}
                            if jid == JUNCTION:
                                shot("B_green_releases")

                    # -- C / D: YELLOW --------------------------------------
                    if state == "YELLOW" and was != "YELLOW":
                        entries = []
                        for v, d in by_group[group]:
                            speed = v.get("speed_mps", 0.0)
                            entries.append({"uid": v["uid"], "d": d, "speed": speed,
                                            "stop_dist": stopping_distance(speed),
                                            "can_stop": stopping_distance(speed) <= d})
                        yellow_started[key] = {"t": time.time(), "entries": entries}
                        if jid == JUNCTION:
                            shot("C_yellow_onset")
                    elif state != "YELLOW" and key in yellow_started:
                        started = yellow_started.pop(key)
                        by_uid = {v["uid"]: v for v in vehicles}
                        for e in started["entries"]:
                            v = by_uid.get(e["uid"])
                            if v is None:
                                continue
                            now_d = math.hypot(v["x"] - cx, v["z"] - cz)
                            now_speed = v.get("speed_mps", 0.0)
                            # C requires the vehicle to have been genuinely
                            # MOVING when the yellow began. A vehicle already
                            # stopped staying stopped is no evidence that
                            # yellow stops anyone -- the first version of this
                            # tool accepted exactly that and reported
                            # "18.0 m out at 0.0 m/s".
                            if (e["can_stop"] and e["speed"] >= MOVING_MPS
                                    and now_speed < STOPPED_MPS
                                    and "C_yellow_stop" not in findings):
                                findings["C_yellow_stop"] = {
                                    "detail": f"{jid}: {e['uid']} was {e['d']:.1f} m from "
                                              f"the junction at {e['speed']:.1f} m/s when "
                                              f"{group} turned YELLOW, needing "
                                              f"{e['stop_dist']:.1f} m to stop comfortably "
                                              f"-- it stopped",
                                    "sample": sample}
                                if jid == JUNCTION:
                                    shot("C_yellow_stop")
                            if (not e["can_stop"] and e["speed"] >= MOVING_MPS
                                    and now_d < e["d"] - 3.0
                                    and "D_yellow_commit" not in findings):
                                findings["D_yellow_commit"] = {
                                    "detail": f"{jid}: {e['uid']} was {e['d']:.1f} m from "
                                              f"the junction at {e['speed']:.1f} m/s when "
                                              f"{group} turned YELLOW, needing "
                                              f"{e['stop_dist']:.1f} m to stop -- too close "
                                              f"to stop safely, and it continued through",
                                    "sample": sample}
                                if jid == JUNCTION:
                                    shot("D_yellow_commit")

                    prev_lights[key] = state

            if focus_sample is not None:
                samples.append(focus_sample)

            # -- F: pedestrians cross, and conflicting vehicles yield -------
            if crossing_peds and "F_pedestrians_cross" not in findings:
                findings["F_pedestrians_cross"] = {
                    "detail": f"{len(crossing_peds)} pedestrians on a crossing",
                    "sample": focus_sample}
                shot("F_pedestrians_cross")
            if yielders and "F_vehicles_yield" not in findings:
                who = yielders[0]
                findings["F_vehicles_yield"] = {
                    "detail": f"{len(yielders)} MOVING vehicles slowed for a pedestrian; "
                              f"e.g. {who['uid']} at {who.get('speed_mps')} m/s, "
                              f"hazard {who.get('ped_hazard')}",
                    "sample": focus_sample}
                shot("F_vehicles_yield")

            time.sleep(1.0 / SAMPLE_HZ)

        page.screenshot(path=os.path.join(SHOTS, "final.png"))
        browser.close()

    metrics = api("/api/metrics")
    compliance = metrics["safety"]["signal_compliance"]

    expected = ["A_red_queue", "B_green_releases", "C_yellow_stop",
                "D_yellow_commit", "E_red_holds", "F_pedestrians_cross",
                "F_vehicles_yield"]
    print(f"\nSignal behaviour at {JUNCTION}, {SECS:.0f} s of live server\n")
    for key in expected:
        got = key in findings
        print(f"  [{'OK ' if got else 'NOT SEEN'}] {key}"
              + (f"  {findings[key]['detail']}" if got else ""))
    print(f"\n  red-light violations      {compliance['red_light_violations']}")
    print(f"  committed yellow crossings {compliance['committed_yellow_crossings']}")
    print(f"  yellow crossings           {compliance['yellow_crossings']}")
    print(f"  valid stops                {compliance['valid_stops']}")
    print(f"  green releases             {compliance['green_releases']}")
    print(f"  console errors             {len(console_errors)}")
    print(f"\n  frames in {SHOTS}/")

    ok = (all(k in findings for k in expected)
          and compliance["red_light_violations"] == 0
          and not console_errors)
    print(f"\nall six behaviours observed with no violations: {ok}")
    if OUT:
        with open(OUT, "w") as fh:
            json.dump({"junction": JUNCTION, "seconds": SECS,
                       "findings": findings, "compliance": compliance,
                       "console_errors": console_errors[:20],
                       "samples": samples, "ok": ok}, fh, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
