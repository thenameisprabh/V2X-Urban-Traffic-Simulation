"""
Browser acceptance for the AI decision layer and simulated-LiDAR panels.

    python tools/browser_ai_panel.py [base_url] [out_dir]

Needs a running server (python server.py). Every check compares what the
page SHOWS with what the server REPORTS, so a panel that invents a state
fails:

  1  page loads; no console errors
  2  AI mode pill == /api/ai/status mode (FALLBACK when no provider)
  3  the fallback note says no AI model is running (when mode is fallback)
  4  sensor rows == /api/perception frames, with points > 0
  5  the four LiDAR map modes toggle and persist
  6  the overlay layer is registered with the renderer
  7  selecting a tracked object shows points -> detection -> track ->
     prediction -> decisions
  8  after an ambulance dispatch, the current-decision chain renders the
     ledger (>= 4 steps), naming the decision's source honestly
  9  /api/state vehicles marked ai_advisory are only those the engine
     reports binding (the map marker's source)
"""

import json
import os
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else "artifacts/ai_pass_2026_09_28/browser"


def api(path, data=None):
    req = urllib.request.Request(BASE + path, method="POST" if data is not None else "GET",
                                 data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main():
    os.makedirs(OUT, exist_ok=True)
    results = []

    def check(n, name, ok, detail=""):
        results.append({"check": n, "name": name, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {n:>2} {name} {detail}")

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(BASE, wait_until="domcontentloaded")
        page.wait_for_selector("#ai-mode-pill", timeout=30000)
        time.sleep(6)
        check(1, "page loads without console errors", not errors, "; ".join(errors[:3]))

        status = api("/api/ai/status")
        pill = page.inner_text("#ai-mode-pill").strip()
        check(2, "mode pill matches /api/ai/status", pill.lower() == status["mode"].lower(),
              f"pill={pill} server={status['mode']}")
        note = page.inner_text("#ai-mode-note")
        check(3, "fallback note is honest",
              status["mode"] != "fallback" or "no AI model" in note, note[:120])

        perception = api("/api/perception")
        rows = page.query_selector_all("#lidar-sensors .research-row")
        pts_ok = all(f["scan"]["points"] > 0 for f in perception["frames"])
        check(4, "sensor rows match /api/perception",
              len(rows) == len(perception["frames"]) and pts_ok and rows,
              f"rows={len(rows)} frames={len(perception['frames'])}")

        modes = []
        for mode in ("DETECTIONS", "POINTS", "OFF", "TRACKS"):
            page.click(f"#lidar-mode-toggle .chip[data-mode={mode}]")
            time.sleep(1.2)
            active = page.get_attribute(f"#lidar-mode-toggle .chip[data-mode={mode}]", "aria-pressed")
            store = page.evaluate("window.aiPerceptionStore.mode")
            modes.append(active == "true" and store == mode)
            if mode == "POINTS":
                page.screenshot(path=os.path.join(OUT, "map_point_cloud.png"))
        page.reload(wait_until="domcontentloaded")
        page.wait_for_selector("#ai-mode-pill", timeout=30000)
        persisted = page.evaluate("window.aiPerceptionStore.mode") == "TRACKS"
        check(5, "LiDAR modes toggle and persist", all(modes) and persisted, str(modes))

        registered = page.evaluate("typeof window.AIPerceptionRenderer === 'function'")
        check(6, "overlay layer registered", registered)

        time.sleep(3)
        btn = page.query_selector("#lidar-objects .ai-object")
        detail_ok, detail_txt = False, "no tracked object listed"
        if btn:
            page.click("#lidar-objects .ai-object >> nth=0")
            page.wait_for_selector("#lidar-object-detail:not([hidden])", timeout=10000)
            time.sleep(0.5)
            steps = page.query_selector_all("#lidar-object-detail .ai-chain-step")
            detail_txt = page.inner_text("#lidar-object-detail")[:200]
            detail_ok = len(steps) == 5 or "No longer tracked" in detail_txt
            page.screenshot(path=os.path.join(OUT, "object_selected.png"))
        check(7, "object chain points -> prediction", detail_ok, detail_txt.replace("\n", " | "))

        api("/api/emergency/dispatch", {"location": "Keskustori"})
        chain_ok, chain_txt = False, ""
        for _ in range(40):
            time.sleep(1.5)
            steps = page.query_selector_all("#ai-current .ai-chain-step")
            chain_txt = page.inner_text("#ai-current")
            if len(steps) >= 4:
                chain_ok = True
                break
        honest = ("fallback rules" in chain_txt) if status["mode"] == "fallback" else True
        check(8, "current decision chain renders the ledger", chain_ok and honest,
              chain_txt.replace("\n", " | ")[:220])
        page.screenshot(path=os.path.join(OUT, "ai_panel.png"), full_page=False)
        panel = page.query_selector("#ai-panels")
        if panel:
            panel.screenshot(path=os.path.join(OUT, "ai_panels_only.png"))

        state = api("/api/state")
        marked = [v for v in state["vehicles"] if v.get("ai_advisory")]
        consistent = all("binding" in v["ai_advisory"] for v in marked)
        check(9, "ai_advisory markers come from the engine", consistent,
              f"{len(marked)} vehicles under an advisory now")
        browser.close()

    with open(os.path.join(OUT, "browser_ai_panel.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    passed = sum(r["pass"] for r in results)
    print(f"{passed}/{len(results)} passed")


if __name__ == "__main__":
    main()
