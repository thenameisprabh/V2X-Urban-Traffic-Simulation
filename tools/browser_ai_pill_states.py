"""
AI panel honesty across every provider state, without spending model requests.

    python tools/browser_ai_pill_states.py [base_url] [out_json] [old_ai_panel_js]

Takes the live server's real /api/ai/status once, then serves the page with
/api/ai/status intercepted and rewritten to each provider state below, and
reads the pill + note as SHOWN. Rule checked: the pill says LIVE LLM only
when last_decision_source == "llm"; a configured, pending or reachable
provider whose decision is not in force shows FALLBACK. With a third
argument the same states are also rendered with that (older) ai-panel.js,
for a before/after comparison.
"""

import json
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else "artifacts/release_2026_10_06/pill_states.json"
OLD_JS = sys.argv[3] if len(sys.argv) > 3 else None

STATES = {
    "not_configured": dict(mode="fallback", provider_state="not_configured",
                           last_decision_source="fallback"),
    "pending_no_decision": dict(mode="live", provider_state="pending",
                                last_decision_source=None),
    "pending_after_fallback": dict(mode="live", provider_state="pending",
                                   last_decision_source="fallback"),
    "connected_answer_stale": dict(mode="live", provider_state="connected",
                                   last_decision_source="fallback",
                                   rejected_model_decisions=1, stale_model_decisions=1),
    "connected_llm_decided": dict(mode="live", provider_state="connected",
                                  last_decision_source="llm"),
    "failed": dict(mode="fallback", provider_state="failed", provider_error="server_error",
                   last_decision_source="fallback"),
    "budget_exhausted": dict(mode="fallback", provider_state="budget_exhausted",
                             last_decision_source="fallback"),
}


def _serve(body, content_type):
    def handler(route, _request=None):
        route.fulfill(status=200, content_type=content_type, body=body)
    return handler


def render(pw, base_status, js_body=None):
    shown = {}
    browser = pw.chromium.launch()
    for name, over in STATES.items():
        payload = json.dumps({**base_status, **over})
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        page.route("**/api/ai/status", _serve(payload, "application/json"))
        if js_body is not None:
            page.route("**/static/js/ai-panel.js", _serve(js_body, "application/javascript"))
        page.goto(BASE, wait_until="load")
        page.wait_for_function("document.getElementById('ai-provider') && "
                               "document.getElementById('ai-provider').textContent !== '—'",
                               timeout=30000)
        time.sleep(1.2)
        shown[name] = {"pill": page.inner_text("#ai-mode-pill").strip(),
                       "note": page.inner_text("#ai-mode-note").strip(),
                       "connection": page.inner_text("#ai-connection").strip()}
        page.close()
    browser.close()
    return shown


def main():
    with urllib.request.urlopen(BASE + "/api/ai/status", timeout=30) as r:
        base_status = json.loads(r.read())
    with sync_playwright() as pw:
        new = render(pw, base_status)
        old = None
        if OLD_JS:
            with open(OLD_JS, encoding="utf-8") as fh:
                old = render(pw, base_status, fh.read())
    checks = []
    for name, over in STATES.items():
        pill = new[name]["pill"].upper()
        model_decided = over.get("last_decision_source") == "llm"
        ok = ("LIVE LLM" in pill) == model_decided and (
            pill.startswith("FALLBACK") or model_decided)
        checks.append({"state": name, "pass": ok, "pill": new[name]["pill"],
                       "old_pill": old[name]["pill"] if old else None})
    for c in checks:
        print(("PASS " if c["pass"] else "FAIL ") + f"{c['state']:<24} pill={c['pill']!r}"
              + (f"  (before fix: {c['old_pill']!r})" if old else ""))
    print(f"{sum(c['pass'] for c in checks)}/{len(checks)} passed")
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"checks": checks, "shown_new": new, "shown_old": old}, fh,
                  indent=1, ensure_ascii=False)
    return 0 if all(c["pass"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
