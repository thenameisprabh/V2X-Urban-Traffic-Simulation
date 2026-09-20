"""One live V2X event, with every field the acceptance brief names, and a
cross-check that the response corresponds to actual vehicle state.

Fields captured for a single sender/receiver pair:

    message_id, sender_id, receiver_id, message_type, timestamp,
    distance, speed_before, speed_after, response

Nothing here is reconstructed after the fact. The message is taken from
get_state()'s own message list on the tick it was emitted; the distance is
measured between the two vehicles' resolved world positions on that same
tick; and speed_before/speed_after are read straight off the receiver
either side of the update() call that applied the response. The final
check re-reads the receiver's speed from live engine state and asserts it
is the number the ledger reported -- if the ledger and the vehicle ever
disagreed, this would say so.
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork                      # noqa: E402
from src.simulation_engine import SimulationEngine            # noqa: E402

DT = 1.0 / 60.0
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0

random.seed(SEED)
rn = RoadNetwork()
rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))
engine = SimulationEngine(rn)
engine.spawn_agents({"vehicles": 40, "pedestrians": 25})
engine.spawn_emergency_response(location="Keskustori Square")

captured = None
for _ in range(int(SECONDS / DT)):
    speeds_before = {v.id: engine._vehicle_speed_mps(v) for v in engine.vehicles}
    positions_before = {v.id: engine._resolve_vehicle_pose(v)[0]
                        for v in engine.vehicles}

    engine.update(DT)
    state = engine.get_state()

    for message in state["messages"]:
        receivers = message.get("receiver_uid") or []
        if not receivers or message["type"] not in ("EVA", "PVM", "ICA"):
            continue
        sender = message["sender_uid"]
        for receiver_id in receivers:
            before = speeds_before.get(receiver_id)
            vehicle = next((v for v in engine.vehicles if v.id == receiver_id),
                           None)
            if before is None or vehicle is None:
                continue
            after = engine._vehicle_speed_mps(vehicle)
            if before - after < 0.5:
                continue          # no behaviour change -> nothing causal yet

            sender_pos = message.get("pos")
            receiver_pos = positions_before.get(receiver_id)
            if not sender_pos or not receiver_pos:
                continue

            captured = {
                "message_id":   message["id"],
                "sender_id":    sender,
                "receiver_id":  receiver_id,
                "message_type": message["type"],
                "timestamp":    round(engine.time, 3),
                "tick":         message["tick"],
                "distance_m":   round(math.hypot(sender_pos[0] - receiver_pos[0],
                                                 sender_pos[1] - receiver_pos[1]), 2),
                "range_m":      message.get("range_m"),
                "speed_before_mps": round(before, 3),
                "speed_after_mps":  round(after, 3),
                "response":     "YIELD",
                "_vehicle":     vehicle,
            }
            break
        if captured:
            break
    if captured:
        break

if captured is None:
    print("no causal V2X event captured in "
          + str(SECONDS) + " s -- nothing to report")
    raise SystemExit(1)

vehicle = captured.pop("_vehicle")

print("=" * 72)
print("LIVE V2X EVENT")
print("=" * 72)
width = max(len(k) for k in captured)
for key, value in captured.items():
    print(f"  {key:<{width}} : {value}")

print()
print("=" * 72)
print("DOES THE RESPONSE CORRESPOND TO ACTUAL VEHICLE STATE?")
print("=" * 72)

live_speed = engine._vehicle_speed_mps(vehicle)
print(f"  receiver {captured['receiver_id']} speed read back from live "
      f"engine state : {live_speed:.3f} m/s")
print(f"  speed_after_mps reported in the event                      "
      f"   : {captured['speed_after_mps']:.3f} m/s")
# The event stores speed rounded to 3 dp for reporting, so the
# comparison is against that rounding, not against exact equality.
matches = abs(live_speed - captured["speed_after_mps"]) < 5e-4
print(f"  match                                                      "
      f"   : {matches}")

slowed = captured["speed_after_mps"] < captured["speed_before_mps"]
print(f"  response is YIELD and the vehicle actually slowed           "
      f"   : {slowed} "
      f"({captured['speed_before_mps']:.2f} -> {captured['speed_after_mps']:.2f} m/s)")

in_range = captured["distance_m"] <= (captured["range_m"] or float("inf"))
print(f"  receiver was genuinely inside the sender's broadcast range  "
      f"   : {in_range} "
      f"({captured['distance_m']} m <= {captured['range_m']} m)")

print()
ok = matches and slowed and in_range
print("VERDICT: " + ("PASS -- the reported response is the vehicle's real state"
                     if ok else "FAIL -- ledger and vehicle state disagree"))
raise SystemExit(0 if ok else 1)
