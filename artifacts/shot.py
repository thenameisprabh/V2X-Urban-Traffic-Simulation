"""Screenshot / drive the running app with Playwright.

Usage:
    python artifacts/shot.py OUT.png [wait_s] [x z scale]
"""
import sys
import json
from playwright.sync_api import sync_playwright

out = sys.argv[1] if len(sys.argv) > 1 else "artifacts/wip/city.png"
wait = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
cam = None
if len(sys.argv) > 5:
    cam = (float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1600, "height": 950}, device_scale_factor=1)
    errs = []
    pg.on("console", lambda m: errs.append(f"{m.type}: {m.text}")
          if m.type in ("error", "warning") else None)
    pg.on("pageerror", lambda e: errs.append(f"pageerror: {e}"))
    pg.goto("http://127.0.0.1:8000/", wait_until="load")
    pg.wait_for_timeout(int(wait * 1000))

    if cam:
        pg.evaluate(
            "([x,z,s]) => { window._simProjector.animateTo(x,z,s,0);"
            " window.mapRenderer.layerManager.markDirty(); }", list(cam))
        pg.wait_for_timeout(1500)

    pg.screenshot(path=out)
    info = pg.evaluate("""() => ({
        scale: window._simProjector ? +window._simProjector.scale.toFixed(3) : null,
        origin: window._simProjector
            ? [+window._simProjector.originX.toFixed(1),
               +window._simProjector.originZ.toFixed(1)] : null,
        layers: window.mapRenderer && window.mapRenderer.layerManager._layers
            ? window.mapRenderer.layerManager._layers.map(l => l.constructor.name) : [],
        crosswalks: window.mapRenderer ? window.mapRenderer.network.crosswalks.length : 0,
    })""")
    print(json.dumps(info))
    if errs:
        print("--- console errors/warnings ---")
        for e in errs[:30]:
            print(e)
    b.close()
print("saved", out)
