# Which gate component holds the seed-2024 ambulance at t~162-173?
import contextlib, io, os, random, sys, copy
ROOT = r"C:\Users\asus\Desktop\experimental\keskustori-v2x"
sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.argv = [sys.argv[0]]
import tools.realism_metrics as rm
se, rn = rm.load_engine("current")
eng = rm.make(se, rn)
random.seed(2024)
with contextlib.redirect_stdout(io.StringIO()):
    eng.set_population(vehicles=70, pedestrians=40)
t, ev = 0.0, None
while t < 166.0:
    if ev is None and t >= 120:
        before = {v.id for v in eng.vehicles}
        with contextlib.redirect_stdout(io.StringIO()):
            eng.spawn_emergency_response(None)
        ev = next(v for v in eng.vehicles if v.id not in before)
    with contextlib.redirect_stdout(io.StringIO()):
        eng.update(rm.DT)
    t += rm.DT
L = rm.lane_len(eng, ev.lane_id)
print("t", round(t, 2), ev.id, ev.lane_id, "s", round(ev.position * L, 1), "speed", ev.speed)
e2 = copy.deepcopy(eng)
ev2 = next(v for v in e2.vehicles if v.id == ev.id)
print("intersection_entry", e2._intersection_entry_factor(ev2, 0.0))
e2 = copy.deepcopy(eng); ev2 = next(v for v in e2.vehicles if v.id == ev.id)
print("crossing_entry", e2._crossing_entry_factor(ev2, 0.0), "band", e2._crossing_band_state(ev2))
e2 = copy.deepcopy(eng); ev2 = next(v for v in e2.vehicles if v.id == ev.id)
print("turn_entry_yield", e2._turn_entry_yield_factor(ev2, L, 0.0))
print("crossing hold", eng._crossing_gate_holds.get(ev.id))
b = next(v for v in eng.vehicles if v.id == "vehicle_0016")
print("blocker", b.lane_id, "s", round(b.position * rm.lane_len(eng, b.lane_id), 1), "lat", b.lateral_offset, "speed", b.speed,
      "passable", eng._passable_by_emergency(ev, b))
