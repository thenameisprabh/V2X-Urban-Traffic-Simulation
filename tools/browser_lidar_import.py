#!/usr/bin/env python
"""
Drive the LiDAR Environment Import panel in a real browser.

    python tools/browser_lidar_import.py [base_url] [scan.pcd] [shot_dir]

Chooses a file through the panel's own file input, clicks Process, and
reads back what the panel displays -- then clicks Apply and checks the
refusal is shown to the user rather than swallowed. Every assertion is on
what the PAGE says, not on the API response behind it.
"""

import json
import os
import sys
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
SCAN = sys.argv[2] if len(sys.argv) > 2 else "artifacts/sample_scan.pcd"
SHOTS = Path(sys.argv[3] if len(sys.argv) > 3 else "artifacts/shots_final")
SHOTS.mkdir(parents=True, exist_ok=True)

results = []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""),
          flush=True)
    return ok


def text_of(page, selector):
    el = page.query_selector(selector)
    return (el.inner_text() or "").strip() if el else ""


with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1600, "height": 1000})
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(BASE, wait_until="load")
    page.wait_for_timeout(2500)

    check("1. Import panel is present",
          page.query_selector("#ld-process") is not None,
          text_of(page, ".lidar-import-title"))
    check("2. Supported formats are listed to the user",
          ".pcd" in text_of(page, "#ld-status"), text_of(page, "#ld-status")[:110])

    # Usability: what a scan is, where to put it, what happens next, and
    # which map is authoritative -- all read from the page as rendered.
    explain = text_of(page, ".lidar-explain")
    check("2a. The panel explains what a LiDAR scan is and that the result is a candidate",
          "point cloud" in explain.lower() and "candidate" in explain.lower(), explain[:120])
    steps = [li.inner_text().strip() for li in page.query_selector_all("#ld-steps li")]
    check("2b. The workflow Upload -> Process -> Preview -> Validate -> Apply is shown",
          [s_.split()[-1] for s_ in steps] == ["Upload", "Process", "Preview", "Validate", "Apply"],
          " -> ".join(steps))
    drop_text = text_of(page, "#ld-drop")
    check("2c. The file drop area names the formats (from /api/lidar/formats)",
          all(f in drop_text for f in ("PCD", "PLY", "XYZ", "TXT", "PTS", "CSV")), drop_text[:110])
    page.wait_for_timeout(600)
    auth = text_of(page, "#ld-auth-map")
    status_api = json.loads(urllib.request.urlopen(BASE + "/api/lidar/status", timeout=10).read())
    am = status_api.get("authoritative_map") or {}
    check("2d. The authoritative map shown matches /api/lidar/status",
          bool(am.get("city")) and am["city"] in auth and str(am.get("roads")) in auth, auth)
    check("2e. Candidate state starts as Not loaded",
          text_of(page, "#ld-cand-state") == "Not loaded", text_of(page, "#ld-cand-state"))
    safety = text_of(page, ".lidar-safety")
    check("2f. The panel states importing never replaces the running map",
          "never replaces" in safety.lower() and "keskustori.json" in safety, safety[:120])

    # Choose the file through the panel's own input.
    page.set_input_files("#ld-file", os.path.abspath(SCAN))
    page.wait_for_timeout(400)
    check("3. Process button enables once a file is chosen",
          not page.query_selector("#ld-process").is_disabled(),
          text_of(page, "#ld-status")[:90])

    page.click("#ld-process")
    page.wait_for_selector("#ld-import-rows:not([hidden])", timeout=180000)
    page.wait_for_timeout(1500)

    rows = {key: text_of(page, "#ldi-" + key) for key in
            ("file", "points", "ground", "regions", "objects", "network", "candidate")}
    check("4. Point count is shown", rows["points"] not in ("", "—"), rows["points"])
    check("5. Ground points are shown", rows["ground"] not in ("", "—"), rows["ground"])
    check("6. Road network figures are shown",
          rows["network"] not in ("", "—"), "segments/junctions " + rows["network"])
    check("7. Candidate status is shown", rows["candidate"] not in ("", "—"),
          rows["candidate"])
    cand_state = text_of(page, "#ld-cand-state")
    refusal = text_of(page, "#ld-refusal")
    check("7a. Candidate verdict and the reason it cannot drive the simulation are shown",
          cand_state.startswith(("Valid", "Invalid")) and
          (cand_state.startswith("Valid — usable") or len(refusal) > 20),
          f"{cand_state} | {refusal[:120]}")

    preview_visible = page.eval_on_selector(
        "#ld-preview", "el => !el.hidden && el.getBoundingClientRect().width > 0")
    drawn = page.eval_on_selector(
        "#ld-preview",
        "el => {const c=el.getContext('2d');"
        "const d=c.getImageData(0,0,el.width,el.height).data;"
        "let n=0; for(let i=3;i<d.length;i+=4) if(d[i]>0) n++; return n;}")
    check("8. Candidate map is previewed before anything is applied",
          bool(preview_visible) and drawn > 500,
          f"{drawn} non-empty pixels drawn on the preview canvas")
    note = text_of(page, "#ld-preview-note")
    check("9. Preview says plainly it is only a candidate",
          "CANDIDATE" in note.upper() and "unchanged" in note.lower(), note[:130])

    page.query_selector("#ld-preview").scroll_into_view_if_needed()
    page.screenshot(path=str(SHOTS / "I_lidar_import_panel.png"))

    roads_before = json.loads(urllib.request.urlopen(
        BASE + "/api/road-network", timeout=10).read())
    page.on("dialog", lambda d: d.accept())
    page.click("#ld-apply")
    page.wait_for_timeout(4000)
    status = text_of(page, "#ld-status")
    check("10. Apply is refused, with the reason shown to the user",
          "not applied" in status.lower(), status[:150])
    roads_after = json.loads(urllib.request.urlopen(
        BASE + "/api/road-network", timeout=10).read())
    check("11. The running map is unchanged",
          len(roads_before.get("roads", [])) == len(roads_after.get("roads", [])),
          f"{len(roads_after.get('roads', []))} roads before and after")
    # The deliberate refusal returns HTTP 409, and Chromium logs every
    # non-2xx response as a console error. That entry is the refusal
    # working, not a page fault, so it is excluded by its status code --
    # nothing else is.
    faults = [m for m in errors if "409 (Conflict)" not in m]
    check("12. No JS errors (the 409 from the refusal is expected)",
          not faults, "; ".join(faults[:2]) or
          f"{len(errors) - len(faults)} expected 409 log line(s), 0 faults")

    page.screenshot(path=str(SHOTS / "J_lidar_import_applied_refusal.png"))
    browser.close()

passed = sum(1 for r in results if r["pass"])
print(f"\nLIDAR IMPORT UI: {passed}/{len(results)} checks passed")
Path("artifacts/browser_lidar_import.json").write_text(
    json.dumps({"passed": passed, "total": len(results), "checks": results}, indent=2),
    encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
