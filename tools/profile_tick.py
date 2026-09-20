import cProfile, pstats, random, sys, io
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
random.seed(1234)
rn = RoadNetwork(); rn.load_from_json(str(PROJECT_ROOT/"data/maps/keskustori.json"))
e = SimulationEngine(rn); e.spawn_agents({"vehicles": n, "pedestrians": 25})
DT = 1/60
for _ in range(600): e.update(DT)   # warm up into steady state
pr = cProfile.Profile(); pr.enable()
for _ in range(1200): e.update(DT)
pr.disable()
st = pstats.Stats(pr); st.sort_stats('tottime')
st.print_stats(18)
