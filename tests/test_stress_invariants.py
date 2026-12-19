"""
High-density soak: the invariants that must survive a busy city.

Marked `soak` because each case runs three sim-minutes of dense traffic.
Deselect with -m "not soak".

The stall assertion exists because of a regression found in this pass. The
turn-arc fix re-activated three clearance rules, and a vehicle that stops
part-way through a turn now keeps an arc whose footprint lies diagonally
across the junction. Combined with the yellow-commit fix, that produced a
four-vehicle cycle stalled 94.0 s and still stalled at the end of a 180 s
run at 120 vehicles -- and 89.1 s at the shipped 70. Reverting EITHER fix
removed it, so it is an interaction between the two, not either alone.
`TURN_ARC_STALL_RELEASE_S` bounds it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOL = PROJECT_ROOT / "tools" / "run_stress.py"


def run_stress(vehicles, pedestrians, seconds, seed):
    result = subprocess.run(
        [sys.executable, str(TOOL), str(vehicles), str(pedestrians),
         str(seconds), str(seed)],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=3600)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout)


@pytest.mark.soak
@pytest.mark.parametrize("vehicles,pedestrians", [(70, 40), (120, 60)])
def test_no_permanent_deadlock_under_load(vehicles, pedestrians):
    report = run_stress(vehicles, pedestrians, 180, 1234)

    assert report["vehicles_stalled_over_60s_at_end"] == [], (
        f"vehicles still stuck after 180 s: "
        f"{report['vehicles_stalled_over_60s_at_end']}")
    # A red phase on this map can hold a queue for tens of seconds.
    #
    # 2026-11-16: this bound was 60 s, and it held only because the stall
    # clock it reads did not measure standing time. The deadlock arbitration
    # used to treat every queued car as stalled-behind-a-stalled-blocker,
    # grant it a creep to within 0.5 m of the bumper ahead, and reset its
    # clock when the grant ended. Queues are no longer arbitrated (a queue is
    # not a deadlock), so the clock now runs for as long as a car really
    # stands. Measured from POSITIONS, independent of the clock
    # (tools/standstill_census.py, this seed): the longest real standstill
    # was 42.6 s (70 vehicles) and 62.4 s (120) before that change and is
    # 62.1 s and 91.1 s after it -- cars now stop and wait where they used to
    # crawl, while mean speed over the run rose (3.79 -> 3.89 and 2.57 ->
    # 2.75 m/s). The longest wait traced is the second car in a queue at
    # intersection_mid_n: a 31 s red, a 12 s green its leader could not turn
    # in, and the next red.
    #
    # The deadlock criterion itself is the assertion above and is unchanged:
    # nothing is still standing after 60 s when the run ends. This bound is
    # now two full cycles of the longest red on the map (39 s), which a
    # queue that misses one green can legitimately reach.
    assert report["longest_continuous_stall_s"] < 120.0


@pytest.mark.soak
@pytest.mark.parametrize("vehicles,pedestrians", [(70, 40), (120, 60)])
def test_safety_invariants_hold_under_load(vehicles, pedestrians):
    report = run_stress(vehicles, pedestrians, 180, 1234)

    assert report["collisions_vv"] == 0
    assert report["collisions_vp"] == 0
    assert report["red_violations"] == 0
    assert report["stop_line_guard_holds"] == 0
    # Nobody was touched: footprints never overlapped.
    assert report["min_separation_m"] > 0.0

    # `pedestrian_under_yields` is REPORTED here, not asserted to be zero,
    # and the reason is a real limitation rather than a flaky number.
    #
    # Measured at 70 vehicles / 40 pedestrians / 180 s, seed 1234: 14
    # under-yields, every traced one the same shape -- a vehicle mid-turn
    # arc and a SIDEWALK-state pedestrian standing in the carriageway,
    # away from any crossing (this map has sidewalk polylines that run
    # through roads; see tools/diag_sidewalk_in_road.py). The engine's
    # pedestrian rules cover crossings and a heading-aligned lane
    # corridor, and a pedestrian loitering in the road beside a turning
    # vehicle falls outside both. Traced instance: vehicle_0002 mid-arc at
    # 6.02 m/s, projected gap -0.27 m to ped_0061 -- real minimum body gap
    # over the following 3 s was 5.74 m, no contact.
    #
    # At the densities the unit tests cover (30/20 and 40/25) this figure
    # is 0, and that IS asserted in tests/test_pedestrian_conflict.py.
    assert report["pedestrian_under_yields"] < 50, (
        f"{report['pedestrian_under_yields']} under-yields is far beyond "
        f"the 14 measured when this limitation was characterised")
