#!/usr/bin/env python
"""
Browser acceptance for the 2026-10-16 driving-realism pass, in a real
Chromium against the live server.

    python tools/browser_corridor.py [base_url] [shot_dir]

Scenes are loaded with POST /api/demo/corridor (src/experiments/corridor.py):

  S1 moving      ambulance behind moving traffic -> vehicles visibly move aside
  S2 queue       ambulance behind a red-light queue -> corridor + preemption
  S3 turn_left   indicator before the junction, slow-down, smooth curve, cancel
  S4 turn_right  the same for a right turn
  S5 (in S1/S2)  the lane-clearing manoeuvre: indicator, smooth lateral path,
                 safe gap, cancellation

Every check is decided from what the CLIENT receives (/api/state) and what
the page DRAWS: the renderer's own interpolated display pose per animation
frame (heading continuity as the viewer sees it), and pixel tests on
screenshots cropped around the subject vehicle for the amber indicator lamps
and the blue beacon. A scene is not "passed" because it was loaded.
"""
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
SHOTS = Path(sys.argv[2] if len(sys.argv) > 2 else "artifacts/realism_2026_10_16/browser")
SHOTS.mkdir(parents=True, exist_ok=True)
results = []
evidence = {}


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def api(path, body=None):
    req = urllib.request.Request(BASE + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def vehicles():
    return {v["uid"]: v for v in api("/api/state").get("vehicles", []) if v.get("type") != "pedestrian"}


def focus(page, x, z, scale=11.0):
    page.evaluate("""([x, z, s]) => {
        const r = window.mapRenderer;
        r.projector.animateTo(x, z, s, 60);
        r.layerManager && r.layerManager.markDirty();
    }""", [x, z, scale])
    page.wait_for_timeout(160)


def screen_of(page, x, z):
    return page.evaluate("""([x, z]) => {
        const c = document.getElementById('map-canvas').getBoundingClientRect();
        const p = window.mapRenderer.projector.project(x, z);
        return [c.left + p.cx, c.top + p.cy, window.mapRenderer.projector.scale];
    }""", [x, z])


def shot(page, name, x, z, half=110, scale=None):
    cur = page.evaluate("() => window.mapRenderer.projector.scale")
    focus(page, x, z, scale or cur)
    sx, sy, _s = screen_of(page, x, z)
    path = SHOTS / f"{name}.png"
    page.screenshot(path=str(path), clip={"x": max(0, sx - half), "y": max(0, sy - half),
                                          "width": 2 * half, "height": 2 * half})
    full = SHOTS / f"{name}_full.png"
    page.screenshot(path=str(full))
    return path


def colour_pixels(path, kind, centre=None, radius=None):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    n = 0
    for y in range(h):
        for x in range(w):
            if centre is not None and (x - centre[0]) ** 2 + (y - centre[1]) ** 2 > radius ** 2:
                continue
            r, g, b = im.getpixel((x, y))
            if kind == "amber" and r > 215 and 120 <= g <= 205 and b < 95:
                n += 1
            elif kind == "blue" and b > 200 and r < 120 and g < 190:
                n += 1
    return n


def lamp_pixels(page, name, v, half=90):
    """Amber pixels within ~1 vehicle of v, in a crop around it at 14 px/m."""
    x, z = v["pos"]
    path = shot(page, name, x, z, half=half, scale=14.0)
    return colour_pixels(path, "amber", centre=(half, half), radius=half * 0.6), path


def start_recording(page, uids):
    """Record, inside the page, (a) every vehicle update the client receives
    for `uids` (window.updateVehicles is wrapped: this is the data the map is
    drawn from) and (b) the renderer's interpolated display pose of the first
    uid on every animation frame (what the viewer actually sees)."""
    page.evaluate("""(uids) => {
        window.__srec = []; window.__rec = [];
        const want = new Set(uids);
        if (!window.__origUpdate) window.__origUpdate = window.updateVehicles;
        window.updateVehicles = (vs) => {
            const t = performance.now();
            for (const v of (vs || [])) {
                if (want.has(String(v.uid))) window.__srec.push([t, String(v.uid), v.pos[0], v.pos[1],
                    v.rotation, v.speed_mps, v.indicator || null, v.turn || null,
                    v.lateral_offset || 0, (v.maneuver || {}).kind || null, v.lane_id,
                    v.emergency_state || null]);
            }
            return window.__origUpdate(vs);
        };
        // Sampled INSIDE the renderer's own per-frame interpolation, so each
        // sample is one frame the viewer actually saw (a separate rAF loop is
        // not synchronised with the renderer and double-counts steps).
        const layer = window.mapRenderer.layerManager.getLayer('VehicleOverlayRenderer');
        if (!layer.__origInterp) layer.__origInterp = layer._interpolate.bind(layer);
        window.__recOn = true;
        layer._interpolate = (ts) => {
            layer.__origInterp(ts);
            const d = layer._display.get(uids[0]);
            if (window.__recOn && d) window.__rec.push([performance.now(), d.x, d.z, d.rot]);
        };
    }""", uids)


def stop_recording(page):
    return page.evaluate("""() => { window.__recOn = false;
        if (window.__origUpdate) window.updateVehicles = window.__origUpdate;
        return [window.__rec, window.__srec]; }""")


def frame_heading_stats(rec):
    """Max drawn yaw rate (deg/s), max drawn speed (m/s) and frame count."""
    rates, speeds = [], []
    for a, b in zip(rec, rec[1:]):
        dt = max(1e-3, (b[0] - a[0]) / 1000.0)
        d = abs((math.degrees(b[3] - a[3]) + 180) % 360 - 180)
        rates.append(d / dt)
        speeds.append(math.hypot(b[1] - a[1], b[2] - a[2]) / dt)
    return (max(rates) if rates else None, max(speeds) if speeds else None, len(rec))


def sim_tick():
    return api("/api/state").get("tick", 0)


def run_turn(page, scene, want):
    subj = api("/api/demo/corridor", {"scene": scene})["subjects"]
    uid = subj["vehicle"]
    page.wait_for_timeout(300)
    ix = [200.0, 200.0]
    start_recording(page, [uid])
    t_end = sim_tick() + 22 * 60
    shots, amber = {}, 0
    p = None
    while sim_tick() < t_end:
        v = vehicles().get(uid)
        if v is None:
            break
        if v.get("indicator") == want and not v.get("turn") and "before" not in shots:
            for k in range(3):
                n, p = lamp_pixels(page, f"{scene}_1_indicator_before_{k}", vehicles()[uid])
                amber = max(amber, n)
                if n:
                    shots["before"] = str(p)
                page.wait_for_timeout(230)
            shots.setdefault("before", str(p))
        if v.get("turn") and "mid" not in shots:
            shots["mid"] = str(shot(page, f"{scene}_2_mid_turn", v["pos"][0], v["pos"][1], 110))
        if not v.get("turn") and "mid" in shots and "after" not in shots:
            shots["after"] = str(shot(page, f"{scene}_3_after_turn", v["pos"][0], v["pos"][1], 110))
        page.wait_for_timeout(120)
    rec, srec = stop_recording(page)
    max_rate, max_drawn_speed, nframes = frame_heading_stats(rec)
    # client-received samples: [t, uid, x, z, rot, speed, ind, turn, lat, man, lane, es]
    arc = [r for r in srec if r[7]]
    before = [r for r in srec if not r[7] and (not arc or r[0] < arc[0][0])]
    after = [r for r in srec if arc and r[0] > arc[-1][0]]
    ind_on = next((r for r in before if r[6] == want), None)
    ind_dist = round(math.dist([ind_on[2], ind_on[3]], ix), 1) if ind_on else None
    approach_max = max((r[5] for r in before), default=0.0)
    arc_max = max((r[5] for r in arc), default=None)
    arc_min = min((r[5] for r in arc), default=None)
    exit0 = after[0][5] if after else None
    exit3 = next((r[5] for r in after if r[0] - after[0][0] >= 3000), None)
    arc_dur = (arc[-1][0] - arc[0][0]) / 1000.0 if len(arc) > 1 else None
    tag = "S3" if want == "LEFT" else "S4"
    check(f"{tag}a {want}: indicator on before the junction", ind_dist is not None and ind_dist >= 20.0,
          f"switched on {ind_dist} m from the junction centre")
    check(f"{tag}b {want}: indicator lamps visibly drawn (amber pixels)", amber >= 4,
          f"{amber} amber px near the car")
    check(f"{tag}c {want}: slows for the corner", arc_max is not None and arc_max <= 0.75 * approach_max,
          f"approach max {approach_max:.2f} m/s, on the arc {arc_min}-{arc_max} m/s")
    check(f"{tag}d {want}: drawn heading turns continuously", max_rate is not None and max_rate < 150.0
          and max_drawn_speed < 2.0 * max(approach_max, 1.0) and nframes > 60,
          f"max {max_rate:.1f} deg/s, max drawn speed {max_drawn_speed:.1f} m/s over {nframes} frames; "
          f"arc received for {arc_dur} s")
    check(f"{tag}e {want}: indicator during the turn, cancelled after",
          bool(arc) and all(r[6] == want for r in arc) and bool(after) and after[0][6] is None,
          f"during={sorted({str(r[6]) for r in arc})} after={after[0][6] if after else '?'}")
    check(f"{tag}f {want}: accelerates out of the turn", exit0 is not None and exit3 is not None
          and exit3 >= exit0 + 1.5, f"{exit0} -> {exit3} m/s (3 s later)")
    evidence[scene] = {"shots": shots, "frames": nframes, "max_drawn_yaw_rate_deg_s": max_rate,
                       "max_drawn_speed_mps": max_drawn_speed, "indicator_on_m_from_junction": ind_dist,
                       "approach_max_mps": approach_max, "arc_min_mps": arc_min, "arc_max_mps": arc_max,
                       "arc_duration_s_wall": arc_dur, "exit_mps": exit0, "exit_3s_mps": exit3,
                       "amber_px": amber, "received_samples": len(srec)}


def run_emergency(page, scene):
    subj = api("/api/demo/corridor", {"scene": scene})["subjects"]
    amb_id = subj["emergency"]
    ids = subj["vehicles"]
    page.wait_for_timeout(300)
    tag = "S2" if scene == "queue" else "S1"
    start_recording(page, ([ids[-1]] if scene == "queue" else [ids[0]]) + ids + [amb_id])
    t0 = sim_tick()
    passed_tick = None
    shots, amber, blue = {}, 0, 0
    pass_gap = None
    p = None
    while sim_tick() - t0 < 90 * 60:
        vs = vehicles()
        amb = vs.get(amb_id)
        if amb and amb["lane_id"] != subj["lane_id"] and passed_tick is None:
            passed_tick = sim_tick()
        signalling = [vs[i] for i in ids if i in vs and vs[i].get("indicator") == "RIGHT"
                      and (vs[i].get("maneuver") or {}).get("kind") == "pull_aside"]
        if "indicators" not in shots and len(signalling) >= 2:
            for k in range(3):
                cur = vehicles().get(signalling[0]["uid"])
                if cur is None:
                    break
                n, p = lamp_pixels(page, f"{tag}_{scene}_1_indicators_{k}", cur)
                amber = max(amber, n)
                page.wait_for_timeout(230)
            shots["indicators"] = str(p)
        aside = [vs[i] for i in ids if i in vs and (vs[i].get("lateral_offset") or 0) >= 0.4]
        if "corridor" not in shots and len(aside) >= 3 and amb and (amb.get("lateral_offset") or 0) < -1.5:
            near = min(aside, key=lambda v: abs(v["pos"][0] - amb["pos"][0]))
            cx = (amb["pos"][0] + near["pos"][0]) / 2
            p = shot(page, f"{tag}_{scene}_2_corridor", cx, amb["pos"][1], 230, scale=7.0)
            shots["corridor"] = str(p)
            for k in range(3):   # the beacon alternates: catch a lit half
                pb = shot(page, f"{tag}_{scene}_2b_beacon_{k}", amb["pos"][0], amb["pos"][1], 60, scale=12.0)
                blue = max(blue, colour_pixels(pb, "blue"))
                page.wait_for_timeout(120)
        if amb and "passing" not in shots:
            for v in aside:
                if abs(v["pos"][0] - amb["pos"][0]) < 4.0:
                    shots["passing"] = str(shot(page, f"{tag}_{scene}_3_passing", amb["pos"][0],
                                                amb["pos"][1], 130, scale=12.0))
                    pass_gap = round(abs(v["pos"][1] - amb["pos"][1]) - 1.1 - 0.95, 2)
                    break
        if scene == "queue" and amb and "junction" not in shots and math.dist(amb["pos"], [200, 200]) < 35:
            shots["junction"] = str(shot(page, f"{tag}_{scene}_4_preempted_junction", 200, 200, 200, scale=7.0))
        if passed_tick and sim_tick() - passed_tick > 8 * 60 and "recovery" not in shots and ids[0] in vs:
            v0 = vs[ids[0]]
            shots["recovery"] = str(shot(page, f"{tag}_{scene}_5_recovery", v0["pos"][0], v0["pos"][1],
                                         200, scale=8.0))
        if passed_tick and sim_tick() - passed_tick > 45 * 60:
            break
        page.wait_for_timeout(150)
    rec, srec = stop_recording(page)
    max_rate, max_drawn_speed, nframes = frame_heading_stats(rec)
    by = {}
    for r in srec:
        by.setdefault(r[1], []).append(r)
    aside_max = {i: max((r[8] for r in by.get(i, [])), default=0.0) for i in ids}
    cleared = sorted(i for i, a in aside_max.items() if a >= 0.4)
    signalled_before_move = 0
    for i in ids:
        rows = by.get(i, [])
        first_move = next((k for k, r in enumerate(rows) if r[8] > 0.01), None)
        if first_move is None:
            continue
        on = next((k for k, r in enumerate(rows) if r[6] == "RIGHT" and r[9] == "pull_aside"), None)
        if on is not None and on < first_move and (rows[first_move][0] - rows[on][0]) >= 500:
            signalled_before_move += 1
    returned = [i for i in cleared if by.get(i) and abs(by[i][-1][8]) < 0.02]
    left_return = [i for i in ids if any(r[9] == "return" and r[6] == "LEFT" for r in by.get(i, []))]
    amb_rows = by.get(amb_id, [])
    amb_lat_min = min((r[8] for r in amb_rows), default=0.0)
    stop, longest = 0.0, 0.0
    for a_, b_ in zip(amb_rows, amb_rows[1:]):
        if b_[5] < 0.5:
            stop += (b_[0] - a_[0]) / 1000.0
            longest = max(longest, stop)
        else:
            stop = 0.0
    check(f"{tag}a {scene}: vehicles signal RIGHT before moving aside (>= 0.5 s lead)",
          signalled_before_move >= 3, f"{signalled_before_move} vehicles")
    check(f"{tag}b {scene}: indicator lamps drawn (amber pixels)", amber >= 4, f"{amber} amber px")
    check(f"{tag}c {scene}: vehicles visibly move aside (>= 0.4 m)", len(cleared) >= 4,
          f"{len(cleared)}: " + ", ".join(f"{k}={aside_max[k]:.2f}" for k in cleared))
    check(f"{tag}d {scene}: ambulance moves into the corridor", amb_lat_min <= -1.5,
          f"min lateral offset {amb_lat_min:.2f} m")
    check(f"{tag}e {scene}: ambulance gets through", passed_tick is not None,
          f"left its lane {round((passed_tick - t0) / 60, 1) if passed_tick else None} sim-s after load; "
          f"longest client-observed stop {longest:.1f} s (wall)")
    check(f"{tag}f {scene}: blue beacon visible on the ambulance", blue >= 3, f"{blue} blue px")
    check(f"S5{'a' if scene == 'moving' else 'b'} {scene}: lateral manoeuvre drawn continuously",
          max_rate is not None and max_rate < 150.0 and nframes > 60,
          f"max {max_rate:.1f} deg/s, max drawn speed {max_drawn_speed:.1f} m/s, {nframes} frames")
    check(f"S5{'c' if scene == 'moving' else 'd'} {scene}: vehicles return to the lane, signalling LEFT",
          len(returned) >= 3 and len(left_return) >= 3,
          f"{len(returned)}/{len(cleared)} back on the centreline, {len(left_return)} signalled LEFT")
    check(f"S5{'e' if scene == 'moving' else 'f'} {scene}: safe lateral gap while passing",
          pass_gap is not None and pass_gap >= 0.5, f"{pass_gap} m body-to-body (from poses)")
    evidence[scene] = {"shots": shots, "aside_max_m": aside_max, "cleared": cleared, "returned": returned,
                       "signalled_before_move": signalled_before_move, "ambulance_min_lateral_m": amb_lat_min,
                       "ambulance_longest_stop_s_wall": longest, "pass_gap_m": pass_gap, "blue_px": blue,
                       "amber_px": amber, "frames": nframes, "max_drawn_yaw_rate_deg_s": max_rate,
                       "max_drawn_speed_mps": max_drawn_speed, "received_samples": len(srec)}


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(BASE, wait_until="load")
    page.wait_for_timeout(3000)
    for scene, want in (("turn_left", "LEFT"), ("turn_right", "RIGHT")):
        print(f"-- {scene}", flush=True)
        run_turn(page, scene, want)
    for scene in ("moving", "queue"):
        print(f"-- {scene}", flush=True)
        run_emergency(page, scene)
    # AI panel terminology (no model is configured on this server: KESKUSTORI_DOTENV=off)
    txt = page.evaluate("""() => ['ai-mode-pill','ai-mode-note','ai-rt-controller','ai-provider','ai-llm-status']
        .map(id => [id, (document.getElementById(id)||{}).textContent || null])""")
    panel = dict(txt)
    evidence["ai_panel"] = panel
    check("P1 AI panel names the deterministic real-time controller",
          "DETERMINISTIC" in (panel.get("ai-rt-controller") or ""), panel.get("ai-rt-controller"))
    check("P2 AI panel has an LLM status row", bool(panel.get("ai-llm-status")), panel.get("ai-llm-status"))
    check("P3 no browser console errors", not errors, "; ".join(errors[:3]))
    browser.close()

passed = sum(r["pass"] for r in results)
print(f"\n{passed}/{len(results)} checks passed")
(SHOTS / "browser_corridor_results.json").write_text(
    json.dumps({"results": results, "passed": passed, "total": len(results), "evidence": evidence},
               indent=1, default=str), encoding="utf-8")
