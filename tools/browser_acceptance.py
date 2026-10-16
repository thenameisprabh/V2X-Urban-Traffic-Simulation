"""
Browser acceptance run against the LIVE application.

Every check below is decided from what the page and the API actually report
at the moment it runs -- there is no scripted "pass". Checks that cannot be
decided say so rather than defaulting to pass.

    python tools/browser_acceptance.py [base_url] [shot_dir]
"""

import json
import math
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
SHOTS = Path(sys.argv[2] if len(sys.argv) > 2 else "artifacts/shots")
SHOTS.mkdir(parents=True, exist_ok=True)

results = []
console_errors = []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""),
          flush=True)
    return ok


def api(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def _focus(page, x, z, scale):
    """Move the live camera onto a world point, via the renderer's own
    projector (window.mapRenderer, exposed by rendering-bootstrap.js)."""
    page.evaluate("""([x, z, s]) => {
        const r = window.mapRenderer;
        if (!r || !r.projector) return false;
        r.projector.animateTo(x, z, s, 400);
        r.layerManager && r.layerManager.markDirty();
        return true;
    }""", [x, z, scale])


def _frame_variety(png_path):
    """
    How much drawn content is in the map region of a screenshot.

    A rendered city has many tones (asphalt, kerbs, markings, roofs, foliage,
    vehicles); an empty void has one or two. The dashboard panels are cropped
    out so their own chrome cannot carry the check.
    """
    from PIL import Image

    im = Image.open(png_path).convert("RGB")
    w, h = im.size
    # Map region only: the panels occupy roughly the outer fifths.
    box = im.crop((int(w * 0.22), 0, int(w * 0.80), h))
    px = list(box.getdata())[::37]
    quant = [(r >> 4, g >> 4, b >> 4) for r, g, b in px]
    tones = set(quant)
    counts = {}
    for t in quant:
        counts[t] = counts.get(t, 0) + 1
    base = max(counts, key=counts.get)
    ink = len(quant) - counts[base]
    return {"distinct_tones": len(tones), "samples": len(quant),
            "ink_fraction": ink / max(1, len(quant))}


def _signal_model():
    """The signal controller's own model of the map the server loads.

    Returns (road_network, intersection_id -> signal_id, observation window
    in sim-seconds, intersection_id -> worst-case cycle seconds). The
    worst case is every phase at the duration IntersectionManager would
    actually give it with vehicles queued (green extension applied).
    """
    import contextlib
    import io
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    with contextlib.redirect_stdout(io.StringIO()):
        from src.intersection_manager import IntersectionManager
        from src.road_network import RoadNetwork
        rn = RoadNetwork()
        rn.load_from_json(str(root / "data" / "maps" / "keskustori.json"))
        im = IntersectionManager(rn.intersections)
    cycles = {}
    for ix in rn.intersections:
        im.set_queue_count(ix.id, 1)
        cycles[ix.id] = sum(im._effective_duration(ix.id, i)
                            for i in range(len(ix.phases)))
    signal_of = {ix.id: ix.traffic_signal_id for ix in rn.intersections
                 if ix.traffic_signal_id}
    return rn, signal_of, max(cycles.values()) + SIGNAL_WINDOW_MARGIN_S, cycles


SIGNAL_WINDOW_MARGIN_S = 15.0


def _advance_red_green(tr, obs):
    """One vehicle's observed RED -> stop -> hold -> GREEN -> proceed chain.

    stage 0  nothing yet
    stage 1  approaching its stop line under RED (moving >= 2 m/s, <= 80 m out)
    stage 2  stopped (< 0.3 m/s) within 45 m of that stop line, still RED,
             and not held by a pedestrian/EVA yield instead of the signal
    stage 3  remained stopped under RED for >= 2 sim-s   (red stops traffic)
    stage 4  its own group turned GREEN while it was held
    stage 5  under GREEN it accelerated (> 1.5 m/s) and advanced >= 1.5 m
             toward or past the stop line              (green releases it)

    Any break in the chain (a different junction/lane, a green before it
    stopped) resets it, so a pass is one continuous observed sequence.
    """
    stage, log = tr["stage"], tr["log"]
    if stage == 5:
        return

    if stage == 4:
        onset = next(e for e in reversed(log) if e["event"] == "group turned GREEN")
        passed = obs["iid"] != onset["iid"] or obs["lane"] != onset["lane"]
        advanced = passed or (onset["dist_m"] - obs["dist_m"]) >= 1.5
        if obs["speed"] > 1.5 and advanced and (passed or obs["state"] == "GREEN"):
            entry = dict(obs, event="accelerated and proceeded"
                         + (" through the junction" if passed else ""))
            if passed:
                # obs now describes the NEXT stop line ahead; report this one.
                entry.update(iid=onset["iid"], light=onset["light"],
                             state="GREEN at the line crossed", dist_m="past")
            log.append(entry)
            tr["stage"] = 5
        elif not passed and obs["state"] == "RED":
            tr["stage"] = 3
        return

    if obs["state"] is None:
        # No signalled stop line ahead. Before a release that means the
        # chain broke (or the line was crossed without a green): start over.
        tr["stage"], tr["log"] = 0, []
        return
    same = bool(log) and obs["iid"] == log[-1]["iid"] and obs["lane"] == log[-1]["lane"]

    if stage == 0:
        if obs["state"] == "RED" and obs["speed"] >= 2.0 and 0 < obs["dist_m"] <= 80:
            tr["stage"], tr["log"] = 1, [dict(obs, event="approaching on RED")]
        return

    if not same:
        tr["stage"], tr["log"] = 0, []
        _advance_red_green(tr, obs)
        return

    if stage == 1:
        if obs["state"] != "RED":
            tr["stage"], tr["log"] = 0, []
        elif obs["speed"] < 0.3 and 0 < obs["dist_m"] <= 45 and \
                obs["yield"] not in ("PVM", "EVA"):
            log.append(dict(obs, event="stopped at RED"))
            tr["stage"] = 2
    elif stage in (2, 3):
        if obs["state"] == "RED" and obs["speed"] < 0.3:
            stopped_at = next(e for e in log if e["event"] == "stopped at RED")
            if stage == 2 and obs["t"] - stopped_at["t"] >= 2.0:
                log.append(dict(obs, event="still stopped at RED"))
                tr["stage"] = 3
        elif obs["state"] == "GREEN" and stage == 3:
            log.append(dict(obs, event="group turned GREEN"))
            tr["stage"] = 4
        elif obs["state"] == "RED" and obs["speed"] >= 0.3 and obs["dist_m"] > 3.0:
            pass  # creeping up the queue behind the line
        else:
            tr["stage"], tr["log"] = 0, []


def _describe_track(uid, tr, upto):
    wanted = {3: ("approaching on RED", "stopped at RED", "still stopped at RED"),
              5: ("approaching on RED", "stopped at RED", "still stopped at RED",
                  "group turned GREEN", "accelerated")}[upto]
    steps = [e for e in tr["log"] if e["event"].startswith(wanted)]
    return f"{uid} at {steps[0]['iid']} ({steps[0]['light']}): " + " -> ".join(
        f"t+{e['t']}s {e['event']} [{e['state']}, {e['speed']} m/s, "
        f"{e['dist_m']} m to stop line]" for e in steps)


def in_view(state, view):
    """Agents inside the map's own default camera frame."""
    cx, cz = view["center"]
    w = view["width_m"]
    h = w * 950 / 1600
    return [v for v in state["vehicles"]
            if abs(v["x"] - cx) <= w / 2 and abs(v["z"] - cz) <= h / 2]


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 950})
    page.on("console", lambda m: m.type == "error" and console_errors.append(m.text))
    page.on("pageerror", lambda e: console_errors.append(f"PAGEERROR: {e}"))

    print("\n--- 1-3: load, city, vehicles at default camera ---")
    # networkidle never fires: the dashboard polls /api/state continuously.
    page.goto(BASE, wait_until="domcontentloaded")
    time.sleep(10)
    check("1. Application loads cleanly", page.title() != "" and not console_errors,
          f"title={page.title()!r} console_errors={len(console_errors)}")

    page.screenshot(path=str(SHOTS / "A_default_city_view.png"))
    # Judged on the COMPOSITED frame a viewer actually sees, not on one
    # canvas element's backing store: the page stacks a map canvas and a
    # transparent overlay canvas, and reading whichever one querySelector
    # returns first measures the overlay's empty alpha — it reported "1
    # distinct tone" while the screenshot beside it plainly showed a city.
    city = _frame_variety(SHOTS / "A_default_city_view.png")
    check("2. City is immediately visible",
          city["distinct_tones"] >= 25 and city["ink_fraction"] > 0.15,
          f"{city['distinct_tones']} distinct tones over {city['samples']} sampled "
          f"pixels of the map area; {city['ink_fraction']:.0%} of it is drawn "
          f"content rather than flat background")

    net = api("/api/road-network")
    view = net["metadata"]["default_view"]
    state = api("/api/state")
    framed = in_view(state, view)
    veh_framed = [v for v in framed if v["type"] != "pedestrian"]
    ped_framed = [v for v in framed if v["type"] == "pedestrian"]
    px_per_m = 1600 / view["width_m"]
    car_px = 4.5 * px_per_m
    check("3. Vehicles visible without extreme zoom",
          len(veh_framed) >= 3 and car_px >= 18,
          f"{len(veh_framed)} vehicles + {len(ped_framed)} pedestrians in the "
          f"{view['width_m']} m default frame; a 4.5 m car draws {car_px:.0f} px long")

    print("\n--- 4: traffic moves ---")
    s1 = api("/api/state")
    time.sleep(4)
    s2 = api("/api/state")
    p1 = {v["uid"]: (v["x"], v["z"]) for v in s1["vehicles"] if v["type"] != "pedestrian"}
    moved = sum(1 for v in s2["vehicles"]
                if v["type"] != "pedestrian" and v["uid"] in p1
                and math.hypot(v["x"] - p1[v["uid"]][0], v["z"] - p1[v["uid"]][1]) > 1.0)
    m = api("/api/metrics")
    check("4. Traffic moves", moved >= 5,
          f"{moved} vehicles moved >1 m in 4 s; network average "
          f"{m['vehicles']['average_speed_mps']} m/s")

    print("\n--- 5-7: signals cycle, red stops a vehicle, green releases it ---")
    # The window is one COMPLETE worst-case signal cycle plus a margin, in
    # SIMULATION seconds, computed by the controller's own duration rule
    # (IntersectionManager._effective_duration with a queue present, i.e.
    # green extension applied) over the map the server loads. A fixed
    # wall-clock window shorter than the 65 s main cycle (91 s extended)
    # could simply end before a queued vehicle's group came round to green.
    rn, signal_of, window_s, cycles = _signal_model()
    print(f"    worst-case cycles: main {cycles['intersection_main']:.0f} s, "
          f"longest {max(cycles.values()):.0f} s -> observing {window_s:.0f} sim-s")

    seen_states, green_onsets, prev_light = {}, {}, {}
    tracks = {}          # uid -> per-vehicle red/green state machine
    red_stop = release = None
    red_shot = green_shot = False
    t_start = api("/api/metrics")["simulation_time"]
    wall_start = time.time()
    sim_t = t_start
    while True:
        st = api("/api/state")
        sim_t = api("/api/metrics")["simulation_time"]
        lights = {tl["id"]: tl["state"] for tl in st["traffic_lights"]}
        for lid, s in lights.items():
            seen_states.setdefault(lid, set()).add(s)
            if s == "GREEN" and prev_light.get(lid) not in (None, "GREEN"):
                green_onsets.setdefault(lid, []).append(sim_t)
            prev_light[lid] = s

        for v in st["vehicles"]:
            if v["type"] in ("pedestrian", "emergency"):
                continue
            lane = rn.get_lane(v["lane_id"])
            road = rn.get_road(lane.road_id) if lane else None
            if road is None:
                continue
            # /api/state carries world position, not the lane fraction:
            # project it into the lane's own travel frame the way the
            # engine measures stop-line distance.
            frac = rn.lane_frame_t(lane, road, [v["x"], v["z"]])
            up = rn.get_upcoming_stop(v["lane_id"], frac)
            tr = tracks.setdefault(v["uid"], {"stage": 0, "log": []})
            if up is None:
                obs = {"t": round(sim_t - t_start, 1), "iid": None, "group": None,
                       "light": None, "state": None, "dist_m": None,
                       "speed": v["speed_mps"], "lane": v["lane_id"],
                       "yield": v.get("yield_reason"), "x": v["x"], "z": v["z"]}
            else:
                iid, stop_t = up
                length = rn.get_road_length(road)
                group = rn.get_lane_group(v["lane_id"], iid)
                obs = {"t": round(sim_t - t_start, 1), "iid": iid, "group": group,
                       "light": f"{signal_of.get(iid)}_{group}",
                       "state": lights.get(f"{signal_of.get(iid)}_{group}"),
                       "dist_m": round((stop_t - frac) * length, 1),
                       "speed": v["speed_mps"], "lane": v["lane_id"],
                       "yield": v.get("yield_reason"), "x": v["x"], "z": v["z"]}
            _advance_red_green(tr, obs)
            if tr["stage"] >= 3 and red_stop is None:
                red_stop = (v["uid"], {"stage": tr["stage"], "log": list(tr["log"])})
            if tr["stage"] >= 3 and not red_shot and obs:
                _focus(page, obs["x"], obs["z"], 7.0)
                time.sleep(1.0)
                page.screenshot(path=str(SHOTS / "G_red_light_queue.png"))
                red_shot = True
            if tr["stage"] == 5 and release is None:
                release = (v["uid"], {"stage": 5, "log": list(tr["log"])})
                if not green_shot and obs:
                    _focus(page, obs["x"], obs["z"], 7.0)
                    time.sleep(1.0)
                    page.screenshot(path=str(SHOTS / "H_green_release.png"))
                    green_shot = True

        elapsed = sim_t - t_start
        full_cycle_seen = elapsed >= window_s
        # A vehicle already held at red when the window closes is followed
        # until its own green arrives (bounded by a second cycle), so the
        # release is captured rather than cut off by the clock.
        pending = release is None and any(t["stage"] in (3, 4) for t in tracks.values())
        if full_cycle_seen and (release is not None or not pending):
            break
        if elapsed >= 2 * window_s or time.time() - wall_start > 6 * window_s:
            break
        time.sleep(0.8)

    observed_s = sim_t - t_start
    if release is not None:
        red_stop = release   # report 6 and 7 from one continuous chain
    approach_groups = {f"{signal_of[iid]}_{m['group']}"
                       for iid, ms in rn.intersection_movements.items()
                       if iid in signal_of for m in ms}
    cycled = [lid for lid, states in seen_states.items() if len(states) >= 2]
    stuck = sorted(lid for lid in approach_groups if len(seen_states.get(lid, ())) < 2)
    full = [lid for lid, on in green_onsets.items() if len(on) >= 2]
    check("5. Traffic light changes",
          observed_s >= window_s and len(cycled) >= 2 and not stuck,
          f"observed {observed_s:.0f} sim-s (>= worst-case cycle {max(cycles.values()):.0f} s "
          f"+ margin); {len(cycled)}/{len(seen_states)} signal groups changed state, "
          f"every one of the {len(approach_groups)} groups with an approach did"
          + ("" if not stuck else f" EXCEPT {stuck}")
          + f"; {len(full)} groups seen through a complete green-to-green cycle")
    check("6. Red stops traffic", red_stop is not None,
          _describe_track(*red_stop, upto=3) if red_stop
          else f"no vehicle observed approaching, stopping and holding at red in "
               f"{observed_s:.0f} sim-s")
    check("7. Green releases traffic", release is not None,
          _describe_track(*release, upto=5) if release
          else f"no held vehicle was observed released by green in {observed_s:.0f} sim-s")

    print("\n--- 8-11: pedestrian approaches, waits, crosses; vehicle yields ---")
    ped_hist, waited, crossed, yielded_for = {}, None, None, None
    cross_shot_taken = False
    for _ in range(60):
        st = api("/api/state")
        peds = [v for v in st["vehicles"] if v["type"] == "pedestrian"]
        for p in peds:
            h = ped_hist.setdefault(p["uid"], [])
            h.append((p.get("ped_state"), p["x"], p["z"]))
            states = [s for s, _, _ in h]
            if "WAITING" in states:
                waited = waited or (p["uid"], states.count("WAITING"))
            # A completed crossing: WAITING/SIDEWALK -> CROSSING -> back off
            # the road, having actually changed position across the street.
            if "CROSSING" in states and states[-1] != "CROSSING":
                i = len(states) - 1 - states[::-1].index("CROSSING")
                j = states.index("CROSSING")
                d = math.hypot(h[i][1] - h[j][1], h[i][2] - h[j][2])
                if d > 6.0:
                    crossed = crossed or (p["uid"], round(d, 2))
        crossing_now = [p for p in peds if p.get("ped_state") == "CROSSING"]
        if crossing_now and not cross_shot_taken:
            # Centre the camera on a pedestrian mid-crossing for the shot.
            c = crossing_now[0]
            _focus(page, c["x"], c["z"], 9.0)
            time.sleep(1.2)
            page.screenshot(path=str(SHOTS / "B_pedestrian_crossing.png"))
            cross_shot_taken = True
        for v in st["vehicles"]:
            if v["type"] != "pedestrian" and v.get("yield_reason") == "PVM":
                near_ped = min(
                    (math.hypot(v["x"] - p["x"], v["z"] - p["z"]) for p in peds),
                    default=None)
                if near_ped is not None and near_ped < 30:
                    yielded_for = yielded_for or (v["uid"], round(near_ped, 1),
                                                  v["speed_mps"])
        time.sleep(0.6)

    check("8. Pedestrian approaches a crosswalk",
          any("WAITING" in [s for s, _, _ in h] or "CROSSING" in [s for s, _, _ in h]
              for h in ped_hist.values()),
          f"{sum(1 for h in ped_hist.values() if any(s in ('WAITING','CROSSING') for s,_,_ in h))}"
          f" of {len(ped_hist)} tracked pedestrians reached a crossing")
    check("9. Pedestrian waits at the kerb", waited is not None,
          f"{waited[0]} observed WAITING in {waited[1]} polls" if waited else "none seen")
    check("10. Pedestrian visibly crosses the road", crossed is not None,
          f"{crossed[0]} completed a crossing, {crossed[1]} m of travel across the street"
          if crossed else "no completed crossing in the window")
    check("11. Vehicle yields to a pedestrian", yielded_for is not None,
          f"{yielded_for[0]} yielding (reason PVM) at {yielded_for[1]} m from the nearest "
          f"pedestrian, now {yielded_for[2]} m/s" if yielded_for else "none seen")

    print("\n--- 12-20: prompt -> scenario -> ambulance -> EVA -> yield -> recovery ---")
    prompt = ("Create heavy traffic around Keskustori, add pedestrians, then dispatch "
              "an ambulance and make nearby vehicles yield.")
    # Driven through the real control: type into the textarea, click the
    # button, and assert on the exact response the page itself received
    # and on what it rendered from it. The request is made once, by the UI.
    _focus(page, view["center"][0], view["center"][1], 1600 / view["width_m"])
    page.fill("#ctrl-prompt", prompt)
    with page.expect_response(
            lambda r: "/api/scenario/prompt" in r.url and r.request.method == "POST",
            timeout=60000) as http_info:
        page.click("#btn-run-prompt")
    http = http_info.value
    resp = http.json()
    try:
        page.wait_for_selector("#prompt-result .pr-ok", timeout=10000)
        ui_lines = page.eval_on_selector_all(
            "#prompt-result .pr-ok", "els => els.map(e => e.textContent.trim())")
    except Exception:
        ui_lines = []
    check("12. Prompt works (typed and submitted in the UI)",
          http.status == 200 and resp.get("status") == "ok" and bool(ui_lines),
          f"HTTP {http.status}; panel rendered {len(ui_lines)} action line(s): "
          f"{ui_lines[:1]}")
    interp = resp.get("interpretation") or {}
    sc = interp.get("scenario") or {}
    check("13. Structured ScenarioRequest created",
          isinstance(sc, dict) and bool(sc.get("scenario_type"))
          and interp.get("source") in ("ai", "fallback"),
          f"source={interp.get('source')} provider={interp.get('provider')} -> "
          f"{json.dumps(sc)[:160]}")
    result = resp.get("result") or {}
    check("14. Scenario executes",
          result.get("status") == "ok" and bool(result.get("actions")),
          "; ".join(result.get("actions") or [])[:180])
    ev = (result.get("emergency") or {})
    live_ev = next((v for v in api("/api/state")["vehicles"]
                    if v["uid"] == ev.get("vehicle_id")), None)
    check("15. Ambulance appears",
          bool(ev.get("vehicle_id")) and live_ev is not None
          and live_ev.get("is_emergency"),
          f"{ev.get('label')} = {ev.get('vehicle_id')} on {ev.get('lane_id')}; in /api/state: "
          + (f"type={live_ev['type']} at ({live_ev['x']:.0f}, {live_ev['z']:.0f}) "
             f"{live_ev['speed_mps']} m/s" if live_ev else "NOT PRESENT"))

    eva_event, yields, recovery = None, [], []
    ev_id = ev.get("vehicle_id")
    eva_shot = False
    for _ in range(55):
        evs = api("/api/v2x/events?limit=30")["events"]
        for e in evs:
            if e["type"] == "EVA" and e["trigger_id"] == ev_id:
                eva_event = e
        st = api("/api/state")
        mm = api("/api/metrics")
        recovery.append((round(mm["simulation_time"], 1),
                         mm["vehicles"]["average_speed_mps"],
                         sum(1 for v in st["vehicles"] if v.get("yield_reason") == "EVA")))
        amb = next((v for v in st["vehicles"] if v["uid"] == ev_id), None)
        y = [v for v in st["vehicles"] if v.get("yield_reason") == "EVA"]
        if amb and y:
            yields = [(v["uid"], v["speed_mps"],
                       round(math.hypot(v["x"] - amb["x"], v["z"] - amb["z"]), 1))
                      for v in y]
            if not eva_shot and len(y) >= 2:
                _focus(page, amb["x"], amb["z"], 6.0)
                time.sleep(1.2)
                page.screenshot(path=str(SHOTS / "C_emergency_yielding.png"))
                page.screenshot(path=str(SHOTS / "E_prompt_scenario_running.png"))
                eva_shot = True
        time.sleep(0.8)

    check("16. EVA is broadcast", eva_event is not None,
          f"{eva_event['id']} from {eva_event['trigger_label']}, peak "
          f"{eva_event['receivers']} in range" if eva_event else "no EVA event recorded")
    # Vehicles only: the ledger also lists the signal controller's
    # pre-emption as a responder ("signal:<intersection>"), which is real
    # but is not a vehicle yielding.
    vehicle_responders = [r for r in (eva_event or {}).get("responders", [])
                          if not str(r["id"]).startswith("signal:")]
    check("17. Nearby vehicles yield",
          sum(1 for r in vehicle_responders
              if r["speed_after_mps"] < r["speed_before_mps"]) >= 2,
          "; ".join(f"{r['id']} {r['speed_before_mps']}->{r['speed_after_mps']} m/s"
                    for r in vehicle_responders[:4]))

    panel = page.evaluate("""() => {
        const host = document.getElementById('v2x-events');
        if (!host) return null;
        return [...host.querySelectorAll('.v2x-event')].slice(0, 4).map(el => ({
            type: el.querySelector('.v2x-type')?.textContent?.trim(),
            sender: el.querySelector('.v2x-sender-id')?.textContent?.trim(),
            sub: el.querySelector('.v2x-sub')?.textContent?.replace(/\\s+/g, ' ').trim(),
            responders: [...el.querySelectorAll('.v2x-resp')].map(r =>
                r.textContent.replace(/\\s+/g, ' ').trim()),
        }));
    }""")
    page.screenshot(path=str(SHOTS / "D_v2x_event_panel.png"))
    # The check is the whole causal chain, not merely "the panel is not
    # empty": a named SENDER, at least one RECEIVER row, and a real
    # before -> after speed pair inside that row. A responders-only test
    # kept passing after the sender line was renamed and silently stopped
    # being read -- which is exactly the failure this check exists to catch,
    # so each part is now named individually.
    complete = [p for p in (panel or [])
                if p.get("sender") and p.get("responders")
                and any(("m/s" in r and "\u2192" in r) for r in p["responders"])]
    check("18. V2X panel shows sender / receiver / action",
          bool(complete),
          (f"{len(complete)}/{len(panel or [])} cards carry sender + receiver + "
           f"before/after speed: " + json.dumps(complete[:2]))
          if panel else "panel not found")

    # Follow THIS ambulance's own mission to its end rather than judging
    # whatever /api/emergency says at a fixed moment: bounded by the
    # scenario's own requested duration in simulation seconds.
    mission_limit_s = float(sc.get("duration") or 120) + 30.0
    t_mission0 = api("/api/metrics")["simulation_time"]
    mission = None
    while True:
        em = api("/api/emergency")
        mine = [m for m in em.get("history", []) if m["vehicle_id"] == ev_id]
        still = [m for m in em.get("active", []) if m["vehicle_id"] == ev_id]
        mm = api("/api/metrics")
        st = api("/api/state")
        recovery.append((round(mm["simulation_time"], 1),
                         mm["vehicles"]["average_speed_mps"],
                         sum(1 for v in st["vehicles"] if v.get("yield_reason") == "EVA")))
        if mine and not still:
            mission = mine[-1]
            break
        if mm["simulation_time"] - t_mission0 > mission_limit_s:
            break
        time.sleep(1.0)
    # A few more samples after the mission ends, to see traffic settle.
    for _ in range(6):
        time.sleep(1.0)
        mm = api("/api/metrics")
        st = api("/api/state")
        recovery.append((round(mm["simulation_time"], 1),
                         mm["vehicles"]["average_speed_mps"],
                         sum(1 for v in st["vehicles"] if v.get("yield_reason") == "EVA")))
    # ARRIVAL, not merely "the mission ended".
    #
    # This check used to accept `cleared_time is not None`, which a mission
    # that ran to the EMERGENCY_MAX_MISSION_S ceiling without ever reaching
    # its target also satisfies -- the engine set state 'CLEARED' either way.
    # That is how limitation 8 of the 2026-09-26 pass came to be: run 1 PASSED
    # this check on a run where the ambulance never arrived, so the
    # non-arrival was recorded as an unexplained oddity rather than as a
    # failure. The engine now reports `outcome` ('arrived' / 'timeout' /
    # 'lost') and `arrived`, and this asks for the success case by name.
    check("19. Ambulance reaches its target and the mission completes",
          mission is not None
          and mission.get("outcome") == "arrived"
          and mission.get("arrived_time") is not None
          and mission.get("cleared_time") is not None,
          f"{mission['label']} {mission['state']}/{mission.get('outcome')}: "
          f"dispatched t={mission['dispatched_time']} s, "
          f"arrived t={mission['arrived_time']} s, cleared t={mission['cleared_time']} s, "
          f"closest {mission.get('closest_distance_m')} m, "
          f"longest stretch with no route progress "
          f"{mission.get('max_no_progress_s')} s, "
          f"watchdog trips {mission.get('watchdog_trips')}, "
          f"pre-empted {mission['preempted_intersections']}" if mission
          else f"mission for {ev_id} not complete after {mission_limit_s:.0f} sim-s")

    tail = recovery[-6:]
    peak_yield = max((r[2] for r in recovery), default=0)
    check("20. Traffic recovers",
          peak_yield >= 2 and mission is not None and tail[-1][2] == 0
          and tail[-1][1] > 0.5 * max(r[1] for r in recovery),
          f"peak {peak_yield} vehicles yielding to EVA -> {tail[-1][2]} after the mission; "
          f"network speed {recovery[0][1]} at dispatch -> {tail[-1][1]} m/s after")

    print("\n--- 21-22: safety and console ---")
    final = api("/api/metrics")
    s = final["safety"]
    check("21. No collisions",
          s["vehicle_vehicle_collisions"] == 0 and s["vehicle_pedestrian_collisions"] == 0,
          f"vehicle/vehicle={s['vehicle_vehicle_collisions']} "
          f"vehicle/pedestrian={s['vehicle_pedestrian_collisions']} "
          f"near_misses={s['near_misses']} min_sep={s['min_separation_m']} m")
    check("22. No JS errors", not console_errors,
          "; ".join(console_errors[:3]) if console_errors else "0 console errors")

    page.screenshot(path=str(SHOTS / "F_final_state.png"))
    browser.close()

n_pass = sum(1 for r in results if r["pass"])
print(f"\n{'='*64}\nBROWSER ACCEPTANCE: {n_pass}/{len(results)} checks passed")
for r in results:
    if not r["pass"]:
        print(f"  FAILED: {r['check']} — {r['detail']}")
Path("artifacts/browser_acceptance.json").write_text(json.dumps(
    {"results": results, "console_errors": console_errors,
     "tick_rate_hz": final.get("tick_rate_hz"), "safety": final["safety"]}, indent=2))
print("written: artifacts/browser_acceptance.json")
sys.exit(0 if n_pass == len(results) else 1)
