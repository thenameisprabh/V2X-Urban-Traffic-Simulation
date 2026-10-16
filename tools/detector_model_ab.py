#!/usr/bin/env python
"""
Same-process A/B of the DETECTOR's path model, on one engine.

    python tools/detector_model_ab.py [off] SECONDS OUT.json

The engine and the traffic are identical in both runs; the only thing that
differs is whether the independent pedestrian-conflict detector may follow the
turn a vehicle will make at the stop line. "off" disables it, restoring the
pre-2026-09-27 straight-on projection.

This is the measurement behind Priority 1 of the 2026-09-27 pass: the
2026-09-26 rise in `over_yields` was a property of the MEASUREMENT rather than
of the behaviour, and running identical traffic past both models is what shows
it. The full bucket breakdown is printed so nothing is summarised away.

Measured, 70 v / 40 p, seed 1234:
  60 s   over_yields 3 621 (straight) -> 3 122 (route-aware), under_yields 0/0
  300 s  over_yields 16 612 (straight) -> 11 006 (route-aware), under_yields 0/0
"""
import contextlib,io,random,sys,json
sys.path.insert(0,'.')
from src.safety import pedestrian_conflict as pc
if 'off' in sys.argv:
    pc.PedestrianConflictDetector._predicted_turn = staticmethod(lambda e,v: None)
from src.road_network import RoadNetwork
from src.simulation_engine import SimulationEngine
SECS=float(next((a for a in sys.argv[1:] if a.replace('.','').isdigit()), 60))
random.seed(1234)
with contextlib.redirect_stdout(io.StringIO()):
    rn=RoadNetwork(); rn.load_from_json('data/maps/keskustori.json')
    e=SimulationEngine(rn); e.spawn_agents({'vehicles':70,'pedestrians':40})
    for _ in range(int(SECS*60)): e.update(1/60)
s=e.pedestrian_conflict.summary()
keys=['conflicts_detected','under_yields_uncommitted_turn','observation_errors','justified_yields','over_yields','over_yields_hard','over_yields_straight_model','over_yields_hard_straight_model','turn_model_reclassified','early_anticipation','early_anticipation_straight','anticipatory_yields','held_yields','covered_by_other_hold','not_yet_reacting','under_yields','clear_vehicle_ticks']
out={k:s[k] for k in keys}
out['vp_collisions']=e.get_metrics()['safety']['vehicle_pedestrian_collisions']
json.dump(out, open(sys.argv[-1],'w'), indent=1)
print(json.dumps(out))
