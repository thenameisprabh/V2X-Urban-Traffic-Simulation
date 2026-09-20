"""Where does tick time go as a run progresses? Prints a rolling rate."""
import cProfile, pstats, io, random, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine

V = int(sys.argv[1]) if len(sys.argv) > 1 else 50
P = int(sys.argv[2]) if len(sys.argv) > 2 else 25
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1234
SEC = float(sys.argv[4]) if len(sys.argv) > 4 else 200.0
DT = 1/60
random.seed(SEED)
rn = RoadNetwork(); rn.load_from_json(str(ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn); e.spawn_agents({"vehicles": V, "pedestrians": P})

last = time.perf_counter()
for tick in range(int(SEC/DT)):
    e.update(DT)
    if tick and tick % 600 == 0:
        now = time.perf_counter()
        ms = (now - last) / 600 * 1000
        last = now
        uturn = sum(1 for v in e.vehicles if v.awaiting_uturn)
        stopped = sum(1 for v in e.vehicles if e._vehicle_speed_mps(v) < 0.15)
        print(f"t={e.time:6.1f}  {ms:7.2f} ms/tick ({1000/ms:6.1f} Hz)  "
              f"uturn={uturn:2d} stopped={stopped:2d}/{len(e.vehicles)} "
              f"peds={len(e.pedestrians)} dlgroups={len(e._deadlock_groups)}", flush=True)
        if ms > 120:
            print("  >>> profiling 200 ticks at this state <<<", flush=True)
            pr = cProfile.Profile(); pr.enable()
            for _ in range(200): e.update(DT)
            pr.disable()
            s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(12)
            print(s.getvalue(), flush=True)
            break
