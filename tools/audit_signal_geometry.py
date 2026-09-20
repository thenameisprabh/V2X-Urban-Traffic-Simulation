"""Blocker 2 audit: what traffic movements does each signalised node
ACTUALLY have, and does its phase plan serve them?

Approach axis is measured from the bearing of each incoming lane AT the
intersection -- the direction a vehicle on it is travelling as it arrives
-- reduced mod 180 deg, because an approach and the one directly opposite
it share a movement axis. Axes within AXIS_MERGE_DEG are one movement.
That is the distinction the coarse abs(dx) >= abs(dz) NS/EW split cannot
make: it asks only which of two world axes a road leans towards, so two
streets 24 deg apart and two streets 89 deg apart can land in the same
bucket.

Crosswalks are taken from road_network.crosswalk_geometry -- the crossings
pedestrians actually resolve and wait on -- not from the raw map list.
"""
import math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.road_network import RoadNetwork

AXIS_MERGE_DEG = 35.0

rn = RoadNetwork(); rn.load_from_json(str(ROOT / "data/maps/keskustori.json"))

cw_by_int = {}
for cw_id, geom in rn.crosswalk_geometry.items():
    iid = geom.get('intersection_id')
    if iid:
        cw_by_int.setdefault(iid, []).append(
            (cw_id, (geom.get('direction') or 'NS').upper()))


def travel_bearing(lane):
    """Direction of travel (deg) along this lane, in its own direction."""
    cl = lane.centerline
    if not cl or len(cl) < 2:
        road = rn.get_road(lane.road_id)
        cl = [road.start, road.end]
    return math.degrees(math.atan2(cl[-1][1] - cl[0][1],
                                   cl[-1][0] - cl[0][0])) % 360.0


def axis_delta(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def cluster_axes(axes):
    """Greedy single-link clustering of axes (mod 180) at AXIS_MERGE_DEG."""
    clusters = []
    for ax in axes:
        for c in clusters:
            if any(axis_delta(ax, m) <= AXIS_MERGE_DEG for m in c):
                c.append(ax)
                break
        else:
            clusters.append([ax])
    return clusters


print(f"{'intersection':<26} {'arms':>4} {'axes':>4}  detail")
print("=" * 104)
summary = []
for i in rn.intersections:
    approaches = []
    for lane_id in i.incoming_lanes:
        lane = rn.get_lane(lane_id)
        if lane is None:
            continue
        approaches.append((lane_id, lane.road_id, travel_bearing(lane)))

    clusters = cluster_axes([b % 180.0 for _l, _r, b in approaches])
    roads = sorted({r for _l, r, _b in approaches})
    phases = [((p.direction or '').upper(), (p.state or '').upper(), p.duration)
              for p in i.phases]
    green_dirs = {d for d, s, _ in phases if s == 'GREEN'}
    non_green_dirs = {d for d, s, _ in phases if s != 'GREEN'}
    cws = cw_by_int.get(i.id, [])
    cw_groups = sorted({g for _c, g in cws})

    # A crosswalk group is starved when its vehicle group is green in every
    # phase of the cycle -- nothing ever displaces it, so it never reads RED
    # and the crossing never gets a protected interval.
    starved = [g for g in cw_groups
               if green_dirs == {g} and not (non_green_dirs - {g})]

    kind = ('SINGLE MOVEMENT' if len(clusters) == 1 else
            f'{len(clusters)} MOVEMENTS')
    summary.append((i.id, len(roads), len(clusters), starved, cw_groups))

    print(f"{i.id:<26} {len(roads):>4} {len(clusters):>4}  {kind}"
          f"   phases={[(d, s, round(dur)) for d, s, dur in phases]}")
    print(f"{'':<36} roads={roads}")
    for lid, _rid, brg in approaches:
        print(f"{'':<36} {lid:<20} travel={brg:6.1f} deg   axis={brg % 180.0:5.1f}")
    print(f"{'':<36} axis clusters={[[round(a,1) for a in c] for c in clusters]}")
    print(f"{'':<36} crosswalks={[c for c, _g in cws]} groups={cw_groups}")
    if starved:
        print(f"{'':<36} ** STARVED: group {starved} never goes RED **")
    print()

print("=" * 104)
bad = [s for s in summary if s[3]]
print(f"nodes with a STARVED crosswalk group: {len(bad)} / {len(summary)}")
for iid, arms, naxes, starved, groups in bad:
    print(f"   {iid:<26} arms={arms} movement-axes={naxes} "
          f"starved={starved} crosswalk-groups={groups}")
single = [s for s in summary if s[2] == 1]
print(f"\nnodes with exactly ONE genuine movement axis: {len(single)}")
for iid, arms, naxes, _s, groups in single:
    print(f"   {iid:<26} arms={arms} crosswalk-groups={groups}")
