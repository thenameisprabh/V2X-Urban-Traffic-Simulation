#!/usr/bin/env python
"""
Census of intersection exit-block holds: is the named blocker actually in
the held vehicle's exit corridor?

    python tools/exit_block_census.py VEH PED SECONDS SEED [--out=file.json]

Read-only. Wraps SimulationEngine._intersection_exit_blocked on the
instance; every tick it returns a blocker for a vehicle, the blocker is
classified with the lateral corridor test:

  in corridor   some part of the blocker's footprint lies within
                (held vehicle half-width + TURN_ARC_SWEEP_CLEARANCE_M) of
                the outgoing lane's centreline at the landing pose, i.e.
                it physically occupies the lane the vehicle would drive
                into;
  beside        the whole footprint is laterally outside that strip --
                e.g. a car queued at the red on the adjacent opposing lane.

Reports vehicle-ticks and hold episodes per class, ordinary vs emergency,
and the longest episode per class.
"""
import collections
import contextlib
import io
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from src.road_network import RoadNetwork                    # noqa: E402
from src import simulation_engine as se                     # noqa: E402

a = [x for x in sys.argv[1:] if not x.startswith("--")]
VEH, PED, SECS, SEED = int(a[0]), int(a[1]), float(a[2]), int(a[3])
OUT = next((x.split("=", 1)[1] for x in sys.argv if x.startswith("--out=")), None)
DT = 1.0 / 60.0


def lateral_intrusion(e, vehicle, landing_pos, landing_heading, other):
    """Smallest lateral distance (m) from the landing centreline to any
    part of `other`'s footprint, in the landing frame (0 if it straddles)."""
    opos, oh = e._resolve_vehicle_pose(other)
    ol, ow = e._vehicle_dimensions(other)
    c, s = math.cos(landing_heading), math.sin(landing_heading)
    oc, os_ = math.cos(oh), math.sin(oh)
    lats = []
    for fx, fy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        x = opos[0] + oc * fx * ol / 2 - os_ * fy * ow / 2
        z = opos[1] + os_ * fx * ol / 2 + oc * fy * ow / 2
        dx, dz = x - landing_pos[0], z - landing_pos[1]
        lats.append(-dx * s + dz * c)
    if min(lats) <= 0.0 <= max(lats):
        return 0.0
    return min(abs(v) for v in lats)


random.seed(SEED)
with contextlib.redirect_stdout(io.StringIO()):
    rn = RoadNetwork()
    rn.load_from_json("data/maps/keskustori.json")
    e = se.SimulationEngine(rn)
    e.spawn_agents({"vehicles": VEH, "pedestrians": PED})

orig = e._intersection_exit_blocked
ticks = collections.Counter()
episodes = {}          # vehicle_id -> [class, start_t, last_tick, blocker]
finished = []


def wrapped(vehicle, intersection):
    r = orig(vehicle, intersection)
    if r is None:
        return r
    blocker = next((v for v in e.vehicles if v.id == r[0]), None)
    out_id = e._select_outgoing_lane(intersection, vehicle.lane_id, vehicle.id)
    lane = rn.get_lane(out_id)
    road = rn.get_road(lane.road_id)
    L = rn.get_road_length(road)
    half_l, half_w = (x / 2.0 for x in e._vehicle_dimensions(vehicle))
    base_t = rn.lane_frame_t(lane, road, intersection.position)
    exit_t = min(0.999, base_t + (se.INTERSECTION_ZONE_RADIUS_M + half_l
                                  + se.INTERSECTION_EXIT_CLEARANCE_M) / L)
    lp, lh = e._landing_pose(vehicle, out_id, exit_t)
    lat = lateral_intrusion(e, vehicle, lp, lh, blocker)
    cls = "in_corridor" if lat <= half_w + se.TURN_ARC_SWEEP_CLEARANCE_M else "beside"
    kind = "emergency" if getattr(vehicle, "type", None) == "emergency" else "ordinary"
    ticks[(kind, cls)] += 1
    ep = episodes.get(vehicle.id)
    if ep and ep[2] >= e.tick - 1 and ep[0] == (kind, cls):
        ep[2] = e.tick
    else:
        if ep:
            finished.append(ep)
        episodes[vehicle.id] = [(kind, cls), e.time, e.tick, r[0],
                                round(lat, 2), blocker.lane_id if blocker else None,
                                vehicle.lane_id, out_id]
    return r


e._intersection_exit_blocked = wrapped
with contextlib.redirect_stdout(io.StringIO()):
    for _ in range(int(SECS / DT)):
        e.update(DT)
finished.extend(episodes.values())

summary = {"config": [VEH, PED, SECS, SEED], "vehicle_ticks": {}, "episodes": {},
           "longest_s": {}, "top_pairs": {}}
by_cls = collections.defaultdict(list)
for ep in finished:
    dur = (ep[2] - round(ep[1] / DT)) * DT
    by_cls[ep[0]].append((round(dur, 2), ep))
for (kind, cls), n in ticks.items():
    key = f"{kind}/{cls}"
    summary["vehicle_ticks"][key] = n
    summary["episodes"][key] = len(by_cls[(kind, cls)])
    summary["longest_s"][key] = max((d for d, _ in by_cls[(kind, cls)]), default=0)
    summary["top_pairs"][key] = collections.Counter(
        f"{ep[6]}->{ep[7]} blocked by car on {ep[5]} (lateral {ep[4]} m)"
        for _, ep in by_cls[(kind, cls)]).most_common(5)
print(json.dumps(summary, indent=1))
if OUT:
    with open(OUT, "w") as fh:
        json.dump(summary, fh, indent=1)
