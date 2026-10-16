"""
Capture the AI decision-layer panel as SHOWN, next to /api/ai/status as
REPORTED, plus a screenshot of the panel.

    python tools/browser_ai_status_rows.py [base_url] [out_prefix] [wait_s]

Checks that each row is derived from the server's own fields:
  pill        == status.mode, except FALLBACK whenever mode is live/local and
                 the last decision did not come from the model
  provider    == "<provider> / <model>" when a provider is configured
  connection  names provider_error when provider_state == failed
  model calls == provider_calls.requests / successes
  source      == decision_sources
"""

import json
import os
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ai.provider import load_dotenv  # noqa: E402

PROVIDER_NAME = {"openrouter": "OpenRouter", "anthropic": "Anthropic",
                 "openai": "OpenAI-compatible", "mock": "mock (test)"}
SECRET_VARS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
               "ANTHROPIC_AUTH_TOKEN")

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else "artifacts/live_ai_2026_10_01/panel"
WAIT = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0

ROWS = ("ai-mode-pill", "ai-mode-note", "ai-provider", "ai-connection", "ai-calls",
        "ai-latency", "ai-decisions", "ai-source", "ai-validator", "ai-stale",
        "ai-applied")


def main():
    results = []
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 1000})
        page.goto(BASE, wait_until="load")
        time.sleep(WAIT)
        page.wait_for_function("document.getElementById('ai-provider') && "
                               "document.getElementById('ai-provider').textContent !== '—'")
        time.sleep(1.2)                         # one more 1 s poll of the panel
        shown = {r: page.locator(f"#{r}").inner_text() for r in ROWS}
        html = page.content()
        scripts = page.evaluate("""() => Array.from(document.scripts).map(s => s.src)""")
        with urllib.request.urlopen(BASE + "/api/ai/status", timeout=30) as r:
            raw_status = r.read().decode("utf-8")
            st = json.loads(raw_status)
        el = page.locator("#ai-panels")
        el.scroll_into_view_if_needed()
        el.screenshot(path=OUT + ".png")
        b.close()

    def check(name, ok, detail):
        results.append({"check": name, "pass": bool(ok), "detail": detail})

    # the credential VALUES (read here, never printed) must appear nowhere
    # the browser can reach: page DOM, loaded scripts, /api/ai/status
    load_dotenv()
    secrets = [os.environ[k] for k in SECRET_VARS if os.environ.get(k)]
    script_text = ""
    for src in scripts:
        if src.startswith(BASE):
            with urllib.request.urlopen(src, timeout=30) as r:
                script_text += r.read().decode("utf-8", "replace")
    check("no credential value in page, scripts or status",
          not any(s in html or s in script_text or s in raw_status for s in secrets),
          f"{len(secrets)} credential value(s) searched in DOM ({len(html)} chars), "
          f"{len(scripts)} scripts, status ({len(raw_status)} chars)")
    pill = shown["ai-mode-pill"].upper()
    if "LIVE LLM" in pill:
        check("LIVE LLM only when the last decision came from the model",
              st.get("last_decision_source") == "llm",
              f"pill {pill}, last_decision_source {st.get('last_decision_source')}")
    model_decided = st.get("last_decision_source") == "llm"
    if st["mode"] in ("live", "local"):
        want = ("LIVE" if st["mode"] == "live" else "LOCAL") if model_decided else "FALLBACK"
    else:
        want = st["mode"].upper()
    check("pill matches mode", pill.startswith(want),
          f"{pill} vs {st['mode']} (last source {st.get('last_decision_source')}, "
          f"state {st.get('provider_state')})")
    if st.get("provider") and st["provider"] != "none":
        name = PROVIDER_NAME.get(st["provider"], st["provider"])
        check("provider/model row", shown["ai-provider"] == f"{name} / {st['model']}",
              shown["ai-provider"])
    if st.get("provider_state") == "failed":
        check("connection names the error",
              "FAILED" in shown["ai-connection"] and st["provider_error"] in shown["ai-connection"],
              shown["ai-connection"])
        check("note says fallback active", "Fallback rules are active" in shown["ai-mode-note"],
              shown["ai-mode-note"][:160])
    pc = st.get("provider_calls")
    if pc:
        # the panel polls once a second, so allow the counter to have moved
        sent = int(shown["ai-calls"].split(" sent")[0])
        check("model calls row is the provider counter",
              abs(sent - pc["requests"]) <= 6, f"{shown['ai-calls']} vs {pc}")
    src = st.get("decision_sources") or {}
    check("source row lists only reported sources",
          all((("LLM" if k == "llm" else k) in shown["ai-source"]) for k in src)
          and ("LLM" not in shown["ai-source"] or src.get("llm")),
          f"{shown['ai-source']} vs {src}")
    out = {"shown": shown, "status": {k: st.get(k) for k in (
        "mode", "provider", "provider_state", "model", "connected", "fallback_active",
        "provider_error", "unavailable_reason", "provider_calls", "decision_sources",
        "latency_ms", "last_request_at", "last_decision_source", "last_latency_ms",
        "llm_budget", "rejected_model_decisions", "config")}, "checks": results}
    with open(OUT + ".json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    for r in results:
        print(("PASS " if r["pass"] else "FAIL ") + r["check"] + "  " + r["detail"])
    print(json.dumps(shown, indent=1, ensure_ascii=False))
    print(f"{sum(r['pass'] for r in results)}/{len(results)} passed")
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
