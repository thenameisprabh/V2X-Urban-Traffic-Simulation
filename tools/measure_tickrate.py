"""Wall-clock tick rate of the real engine at a given density."""
import random, sys, time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
DT = 1/60
for n in [int(a) for a in (sys.argv[1:] or ['25','40','50'])]:
    random.seed(1234)
    rn = RoadNetwork(); rn.load_from_json(str(PROJECT_ROOT/"data/maps/keskustori.json"))
    e = SimulationEngine(rn); e.spawn_agents({"vehicles": n, "pedestrians": 25})
    for _ in range(600): e.update(DT)          # reach steady state
    t0 = time.perf_counter()
    for _ in range(1800): e.update(DT)         # 30 s of simulated time
    dt = time.perf_counter() - t0
    print(f"vehicles={n:3d} pedestrians=25  ticks=1800  wall={dt:6.2f}s  "
          f"tick_rate={1800/dt:6.1f} Hz  realtime_factor={(1800*DT)/dt:5.2f}x")
