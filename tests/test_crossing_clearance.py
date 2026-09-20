"""
A vehicle must never come to rest ON a pedestrian crossing.

The defect these tests were written against, reproduced at 50 vehicles /
25 pedestrians / seed 1234 and traced to exact geometry:

    crosswalk_midblock_07 spans (400, 473.5)-(400, 486.5) across
    Aleksanterinkatu. A westbound vehicle stopped at x = 402.46 -- front
    bumper at x = 400.21, standing on the painted band. A pedestrian
    stepped onto the crossing, reached z = 475.57 and found a 0.21 m gap
    to that vehicle's body. It stalled, retreated to the kerb, waited,
    re-entered, stalled again -- for the rest of the run. The vehicle could
    not move either: both pedestrian-yield factors held it at 0.0, and the
    stall-recovery creep is (correctly) withheld while a CROSSING pedestrian
    is close. Measured: 254 s of unbroken vehicle stall and 296 s of
    unbroken pedestrian stall inside a 300 s run.

Neither side could release the other, so the fix is on both sides:
_crossing_entry_factor keeps a vehicle off the band when it cannot clear
it, and _crossing_escape_factor rolls one that is standing on it off,
once its own swept path is verified free of pedestrians.
"""

import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork
from src.simulation_engine import (
    CROSSING_BAND_HALF_DEPTH_M,
    SimulationEngine,
)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def _engine(seed, vehicles, pedestrians):
    random.seed(seed)
    rn = RoadNetwork()
    rn.load_from_json(str(MAP_PATH))
    engine = SimulationEngine(rn)
    engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
    return engine


def test_crossing_band_state_measures_from_the_vehicle_body():
    """
    The band test must be about the vehicle's FOOTPRINT, not its centre
    point -- that distinction is the whole fix, since a 12 m bus whose
    centre is 5 m clear of a crossing is still standing on it.
    """
    engine = _engine(1, 4, 0)
    bus = next((v for v in engine.vehicles), None)
    assert bus is not None
    bus.type = "bus"

    # Put it exactly on a crossing that its own lane owns.
    lane_crossings = engine.road_network.lane_crosswalks.get(bus.lane_id)
    if not lane_crossings:
        pytest.skip("this vehicle's lane carries no crossing")
    _cw_id, cw_t = lane_crossings[0]
    bus.position = cw_t

    state = engine._crossing_band_state(bus)
    assert state is not None
    _id, _t, d_center, half_len, _road_len = state
    assert half_len == pytest.approx(6.0)          # 12 m bus
    assert abs(d_center) < CROSSING_BAND_HALF_DEPTH_M + half_len, (
        "a vehicle sitting on the crossing centreline must register as on the band")

    # Move it a full body-length plus the band clear, and it must not.
    road = engine.road_network.get_road(
        engine.road_network.get_lane(bus.lane_id).road_id)
    road_len = engine.road_network.get_road_length(road)
    bus.position = cw_t + (CROSSING_BAND_HALF_DEPTH_M + half_len + 1.0) / road_len
    state = engine._crossing_band_state(bus)
    if state is not None:
        _id, _t, d_center, half_len, _road_len = state
        assert abs(d_center) >= CROSSING_BAND_HALF_DEPTH_M + half_len


@pytest.mark.parametrize("seed", [1234, 2])
def test_no_vehicle_rests_on_a_crossing_indefinitely(seed):
    """
    No vehicle may sit with its footprint on a crossing band for longer than
    a normal stop. Standing there is what makes the crossing impassable and
    is the precondition for the trapped-pedestrian deadlock.

    The bound is generous (12 s): a vehicle braking across the band on its
    way to a stop line, or easing off it at a creep, is legitimate. What is
    not legitimate is parking there.
    """
    engine = _engine(seed, 50, 25)
    dwell_since = {}
    worst = (0.0, None)

    for _ in range(int(120 / DT)):
        engine.update(DT)
        live = set()
        for v in engine.vehicles:
            live.add(v.id)
            state = engine._crossing_band_state(v)
            on_band = False
            if state is not None:
                _cw, _t, d_center, half_len, _rl = state
                on_band = abs(d_center) < CROSSING_BAND_HALF_DEPTH_M + half_len
            if on_band and engine._vehicle_speed_mps(v) < 0.15:
                dwell_since.setdefault(v.id, engine.time)
                held = engine.time - dwell_since[v.id]
                if held > worst[0]:
                    worst = (held, v.id)
            else:
                dwell_since.pop(v.id, None)
        for gone in [k for k in dwell_since if k not in live]:
            dwell_since.pop(gone, None)

    assert worst[0] < 12.0, (
        f"{worst[1]} stood still on a pedestrian crossing for {worst[0]:.1f}s")


@pytest.mark.parametrize("seed", [1, 2, 3, 1234])
def test_no_permanent_pedestrian_stall_at_rush_hour_density(seed):
    """
    The reported failure: a pedestrian stuck in the enter/stall/retreat/retry
    cycle for the whole run. A pedestrian may legitimately wait a long time
    for a gap or a phase (PEDESTRIAN_MAX_WAIT_S is 60 s), but it must not
    remain unable to complete a crossing indefinitely.
    """
    engine = _engine(seed, 50, 25)
    busy_since = {}
    worst = (0.0, None)

    for _ in range(int(150 / DT)):
        engine.update(DT)
        live = set()
        for p in engine.pedestrians:
            live.add(p.id)
            if p.state in ("WAITING", "CROSSING"):
                busy_since.setdefault(p.id, engine.time)
                held = engine.time - busy_since[p.id]
                if held > worst[0]:
                    worst = (held, p.id)
            else:
                busy_since.pop(p.id, None)
        for gone in [k for k in busy_since if k not in live]:
            busy_since.pop(gone, None)

    # PEDESTRIAN_MAX_WAIT_S (60 s) plus a full crossing plus slack. The
    # pre-fix measurement on seed 1234 was 296 s -- the whole run.
    assert worst[0] < 110.0, (
        f"{worst[1]} was stuck waiting/crossing for {worst[0]:.1f}s")


def test_crossing_escape_never_creeps_toward_a_pedestrian_in_its_path():
    """
    The escape creep is only ever granted when the vehicle's own SWEPT
    footprint is clear. A pedestrian standing directly in front of a vehicle
    on the band must keep it at a hard stop.
    """
    engine = _engine(5, 3, 0)
    vehicle = engine.vehicles[0]
    lane_crossings = engine.road_network.lane_crosswalks.get(vehicle.lane_id)
    if not lane_crossings:
        pytest.skip("this vehicle's lane carries no crossing")
    vehicle.position = lane_crossings[0][1]
    pos, heading = engine._resolve_vehicle_pose(vehicle)
    vehicle.crossing_dwell_time = 99.0        # well past the dwell gate

    class _Ped:
        state = "CROSSING"

    ped = _Ped()
    # Directly ahead, inside the swept rectangle.
    ahead = [pos[0] + math.cos(heading) * 3.0, pos[1] + math.sin(heading) * 3.0]
    engine.pedestrians = [ped]
    engine._pedestrian_world_pos = lambda p: (ahead, 0.0)

    factor = engine._crossing_escape_factor(
        vehicle, pos, heading, base_factor=0.0, signal_factor=1.0, dt=DT)
    assert factor == 0.0, "creep must be withheld while a pedestrian is in the swept path"

    # Well off to the side, outside the swept rectangle -> released.
    beside = [pos[0] - math.sin(heading) * 12.0, pos[1] + math.cos(heading) * 12.0]
    engine._pedestrian_world_pos = lambda p: (beside, 0.0)
    factor = engine._crossing_escape_factor(
        vehicle, pos, heading, base_factor=0.0, signal_factor=1.0, dt=DT)
    assert factor > 0.0, "a vehicle standing on the band with a clear path must clear it"


def test_crossing_escape_is_inert_against_a_red_signal():
    """
    Clearing the band must never walk a vehicle into a junction it has a red
    for. There the correct behaviour is to stay put.
    """
    engine = _engine(5, 3, 0)
    vehicle = engine.vehicles[0]
    lane_crossings = engine.road_network.lane_crosswalks.get(vehicle.lane_id)
    if not lane_crossings:
        pytest.skip("this vehicle's lane carries no crossing")
    vehicle.position = lane_crossings[0][1]
    vehicle.crossing_dwell_time = 99.0
    pos, heading = engine._resolve_vehicle_pose(vehicle)
    engine.pedestrians = []

    held = engine._crossing_escape_factor(
        vehicle, pos, heading, base_factor=0.0, signal_factor=0.0, dt=DT)
    assert held == 0.0
