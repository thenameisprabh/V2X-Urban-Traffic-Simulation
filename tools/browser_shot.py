"""Take a screenshot of the live dashboard and report any JS console errors."""
import sys, time, json
from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
out = sys.argv[2] if len(sys.argv) > 2 else "shot.png"
wait = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0

with sync_playwright() as pw:
    b = pw.chromium.launch()
    page = b.new_page(viewport={"width": 1600, "height": 950})
    errs, logs = [], []
    page.on("console", lambda m: (errs if m.type == "error" else logs).append(m.text))
    page.on("pageerror", lambda e: errs.append(f"PAGEERROR: {e}"))
    # "networkidle" never fires: the dashboard polls /api/state
    # continuously, so the network is never idle by design.
    page.goto(url, wait_until="domcontentloaded")
    time.sleep(wait)
    page.screenshot(path=out)
    print(json.dumps({"errors": errs[:25], "n_errors": len(errs),
                      "n_logs": len(logs), "title": page.title()}, indent=1))
    b.close()
