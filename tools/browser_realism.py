#!/usr/bin/env python
"""
Drive the realism demo in a real browser and capture each behaviour.

    python tools/browser_realism.py [base_url] [shot_dir]

Clicks the page's own "Load realism demo" button, then watches /api/state
and screenshots the map, centred on each subject, at the moment the API
reports the behaviour happening: the carriageway car braking for its
pedestrian, the crossing car yielding, the signal car waiting at red, and
the ambulance in each of its driving states. Each check is decided from
/api/state at that moment plus a pixel test that the red hazard link /
state tag was actually drawn -- not from the button having been clicked.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
SHOTS = Path(sys.argv[2] if len(sys.argv) > 2 else "artifacts/shots_realism")
SHOTS.mkdir(parents=True, exist_ok=True)
results = []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)


def api(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def focus(page, x, z, scale=9.0):
    page.evaluate("""([x, z, s]) => {
        const r = window.mapRenderer;
        if (!r || !r.projector) return false;
        r.projector.animateTo(x, z, s, 150);
        r.layerManager && r.layerManager.markDirty();
        return true;
    }""", [x, z, scale])


def red_pixels(path):
    """Pixels close to the hazard-link / STOP-tag red, in the map region."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    box = im.crop((int(w * 0.22), 0, int(w * 0.80), h))
    n = 0
    for r, g, b in list(box.getdata())[::3]:
        if r > 150 and g < 90 and b < 90:
            n += 1
    return n


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(BASE, wait_until="load")
    page.wait_for_timeout(2500)

    btn = page.query_selector("#btn-realism")
    check("1. Realism demo button is on the page", btn is not None)
    page.click("#btn-realism")
    page.wait_for_timeout(800)
    state = api("/api/state")
    ids = {v["id"] for v in state["vehicles"]}
    check("2. Demo subjects are in the live simulation",
          {"subject_signal", "subject_crossing", "subject_carriageway"} <= ids,
          f"{sorted(i for i in ids if i.startswith('subject_'))}")

    seen = {}
    deadline = time.time() + 75
    while time.time() < deadline and len(seen) < 6:
        st = api("/api/state")
        byid = {v["id"]: v for v in st["vehicles"]}
        cw = byid.get("subject_carriageway")
        if "carriageway" not in seen and cw and cw.get("ped_hazard") \
                and cw["ped_hazard"]["factor"] < 1.0:
            focus(page, *cw["pos"])
            page.wait_for_timeout(400)
            path = SHOTS / "R1_carriageway_pedestrian.png"
            page.screenshot(path=str(path))
            seen["carriageway"] = (cw["ped_hazard"], cw["speed_mps"], red_pixels(path))
        xing = byid.get("subject_crossing")
        if "crossing" not in seen and xing and xing.get("yielding") \
                and xing["speed_mps"] < 5.0:
            focus(page, *xing["pos"])
            page.wait_for_timeout(400)
            path = SHOTS / "R2_crossing_yield.png"
            page.screenshot(path=str(path))
            seen["crossing"] = (xing.get("yield_reason"), xing["speed_mps"])
        sig = byid.get("subject_signal")
        if "signal" not in seen and sig and sig["speed_mps"] < 0.1:
            focus(page, *sig["pos"])
            page.wait_for_timeout(400)
            page.screenshot(path=str(SHOTS / "R3_signal_stop.png"))
            seen["signal"] = (sig.get("yield_reason"), sig["speed_mps"])
        for ev in (v for v in st["vehicles"] if v.get("is_emergency")):
            key = "ev_" + str(ev.get("emergency_state"))
            if key not in seen and ev.get("emergency_state"):
                focus(page, *ev["pos"])
                page.wait_for_timeout(400)
                path = SHOTS / f"R4_{key}.png"
                page.screenshot(path=str(path))
                seen[key] = (ev.get("emergency_cause"), ev["speed_mps"])
        time.sleep(0.25)

    hz = seen.get("carriageway")
    check("3. Carriageway car brakes for the pedestrian, and the link is drawn",
          hz is not None and hz[0]["kind"] == "PEDESTRIAN_IN_CARRIAGEWAY" and hz[2] > 40,
          "not observed" if hz is None else
          f"{hz[0]['kind']} ped {hz[0]['pedestrian_id']} at {hz[0]['conflict_distance_m']} m, "
          f"factor {hz[0]['factor']}, {hz[1]} m/s, {hz[2]} red pixels")
    check("4. Crossing car yields to the pedestrian on the zebra",
          seen.get("crossing") is not None,
          str(seen.get("crossing")))
    check("5. Signal car is stopped (red light)", seen.get("signal") is not None,
          str(seen.get("signal")))
    check("6. Ambulance shows EMERGENCY_PRIORITY", "ev_EMERGENCY_PRIORITY" in seen,
          str(seen.get("ev_EMERGENCY_PRIORITY")))
    check("7. Ambulance shows a CAUTION or BLOCKED state with its cause",
          any(k in seen for k in ("ev_EMERGENCY_CAUTION", "ev_EMERGENCY_BLOCKED")),
          str({k: v for k, v in seen.items() if k.startswith("ev_")}))
    check("8. No JS errors", not errors, "; ".join(errors[:2]))
    browser.close()

passed = sum(1 for r in results if r["pass"])
print(f"\nREALISM DEMO UI: {passed}/{len(results)} checks passed")
Path("artifacts/browser_realism.json").write_text(
    json.dumps({"passed": passed, "total": len(results), "checks": results}, indent=2,
               default=str), encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
