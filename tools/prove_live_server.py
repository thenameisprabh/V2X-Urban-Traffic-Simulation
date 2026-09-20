"""
Live-server proofs, read only through the public HTTP API.

    python tools/prove_live_server.py [base_url] [out.json]

1. AI status: /api/ai/status verbatim.
2. Natural language -> ScenarioRequest -> ScenarioManager -> state change,
   for both acceptance prompts: population and emergency state read from
   /api/state and /api/emergency before and after the POST.
3. One V2X message -> receiver -> behaviour, cross-checked at a FROZEN tick:
   the simulation is paused the moment an EVA/PVM event has a responder,
   then /api/state (vehicles + that tick's message list) and
   /api/v2x/events are read at the same tick, and the receiver's live
   speed and yield state are compared with what the ledger reported.
"""
import json
import math
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = sys.argv[2] if len(sys.argv) > 2 else None

PROMPT_EMERGENCY = ("Spawn an ambulance near the central intersection and make "
                    "nearby traffic yield.")
PROMPT_TRAFFIC = "Create heavy traffic around Keskustori with pedestrians."


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def post(path, payload=None):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload or {}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def population():
    st = get("/api/state")
    veh = [v for v in st["vehicles"] if v["type"] != "pedestrian"]
    return {"tick": st["tick"],
            "vehicles": len(veh),
            "pedestrians": sum(1 for v in st["vehicles"] if v["type"] == "pedestrian"),
            "emergency_vehicles": [v["uid"] for v in veh if v.get("is_emergency")]}


report = {}

print("=" * 72)
print("1. AI STATUS  (/api/ai/status)")
print("=" * 72)
ai = get("/api/ai/status")
print(json.dumps(ai, indent=2))
report["ai_status"] = ai

print()
print("=" * 72)
print("2. NATURAL LANGUAGE -> ScenarioRequest -> ScenarioManager -> state")
print("=" * 72)
report["prompts"] = []
# The server boots at heavy density already, so a heavy-traffic prompt
# would show no change. Start from the UI's own "quiet street" example so
# the population change the heavy prompt causes is visible.
PROMPT_BASELINE = "A quiet street with a few cars and people"
for prompt in (PROMPT_BASELINE, PROMPT_TRAFFIC, PROMPT_EMERGENCY):
    before = population()
    em_before = get("/api/emergency")
    status, resp = post("/api/scenario/prompt", {"prompt": prompt})
    time.sleep(3.0)
    after = population()
    em_after = get("/api/emergency")
    interp = resp.get("interpretation", {})
    entry = {
        "prompt": prompt, "http_status": status,
        "source": interp.get("source"), "provider": interp.get("provider"),
        "scenario_request": interp.get("scenario"),
        "actions": (resp.get("result") or {}).get("actions"),
        "emergency": (resp.get("result") or {}).get("emergency"),
        "state_before": before, "state_after": after,
        "active_missions_before": len(em_before.get("active", [])),
        "active_missions_after": len(em_after.get("active", [])),
    }
    report["prompts"].append(entry)
    print(f"\nPROMPT          : {prompt}")
    print(f"HTTP            : {status}")
    print(f"parser/provider : source={entry['source']} provider={entry['provider']}")
    print(f"ScenarioRequest : {json.dumps(entry['scenario_request'])}")
    print(f"ScenarioManager : {entry['actions']}")
    print(f"state before    : {before}")
    print(f"state after     : {after}")
    print(f"missions        : {entry['active_missions_before']} -> "
          f"{entry['active_missions_after']}")

print()
print("=" * 72)
print("3. V2X MESSAGE -> RECEIVER -> BEHAVIOUR  (frozen-tick cross-check)")
print("=" * 72)
captured = None
deadline = time.time() + 120
while time.time() < deadline and captured is None:
    evs = get("/api/v2x/events?limit=30")["events"]
    live = [e for e in evs if e["type"] in ("EVA", "PVM") and not e.get("closed")
            and e.get("responders")]
    if not live:
        time.sleep(0.3)
        continue
    post("/api/simulation/pause")
    try:
        st = get("/api/state")
        evs = get("/api/v2x/events?limit=30")["events"]
        st2 = get("/api/state")
        if st2["tick"] != st["tick"]:
            continue  # not actually frozen; try again
        vehicles = {v["uid"]: v for v in st["vehicles"]}
        for e in evs:
            if e["type"] not in ("EVA", "PVM") or not e.get("responders"):
                continue
            for r in e["responders"]:
                v = vehicles.get(r["id"])
                if v is None or v.get("yield_reason") != e["type"]:
                    continue
                # That same tick's message from this sender reaching this receiver.
                msg = next((m for m in st.get("messages", [])
                            if m.get("type") == e["type"]
                            and m.get("sender_uid") == e["trigger_id"]
                            and r["id"] in (m.get("receiver_uid") or [])), None)
                if msg is None:
                    continue
                spos = msg.get("pos") or [0, 0]
                captured = {
                    "message_id": msg.get("id"),
                    "sender_id": msg.get("sender_uid"),
                    "receiver_id": r["id"],
                    "message_type": msg.get("type"),
                    "timestamp_tick": msg.get("tick"),
                    "state_tick": st["tick"],
                    "distance_m": round(math.hypot(spos[0] - v["x"], spos[1] - v["z"]), 2),
                    "range_m": msg.get("range_m"),
                    "ledger_event_id": e["id"],
                    "ledger_response": r.get("response"),
                    "ledger_speed_before_mps": r["speed_before_mps"],
                    "ledger_speed_after_mps": r["speed_after_mps"],
                    "api_state_speed_mps": v["speed_mps"],
                    "api_state_yielding": v.get("yielding", False),
                    "api_state_yield_reason": v.get("yield_reason"),
                }
                break
            if captured:
                break
    finally:
        post("/api/simulation/resume")

if captured is None:
    print("no active EVA/PVM responder captured within 120 s")
    report["v2x"] = None
    ok_v2x = False
else:
    for k, val in captured.items():
        print(f"  {k:<26}: {val}")
    slowed = captured["api_state_speed_mps"] <= captured["ledger_speed_before_mps"] - 0.5
    reason = captured["api_state_yield_reason"] == captured["message_type"]
    in_range = captured["distance_m"] <= (captured["range_m"] or float("inf"))
    # The ledger keeps the LOWEST after-speed of the episode, so the live
    # speed equals it at the tick of deepest yield and is >= it otherwise.
    consistent = captured["api_state_speed_mps"] >= captured["ledger_speed_after_mps"] - 0.01
    exact = abs(captured["api_state_speed_mps"] - captured["ledger_speed_after_mps"]) <= 0.01
    print(f"\n  receiver's /api/state yield_reason == message type : {reason}")
    print(f"  receiver inside sender's broadcast range           : {in_range}")
    print(f"  /api/state speed below the ledger's speed_before   : {slowed} "
          f"({captured['ledger_speed_before_mps']} -> {captured['api_state_speed_mps']} m/s)")
    print(f"  /api/state speed consistent with ledger after-speed: {consistent} "
          f"(exact match: {exact})")
    ok_v2x = reason and in_range and slowed and consistent
    captured.update(check_reason=reason, check_in_range=in_range,
                    check_slowed=slowed, check_consistent=consistent,
                    check_exact=exact)
    report["v2x"] = captured

report["safety"] = get("/api/metrics")["safety"]
print(f"\nsafety: {json.dumps(report['safety'])}")
if OUT:
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"written: {OUT}")
sys.exit(0 if ok_v2x else 1)
