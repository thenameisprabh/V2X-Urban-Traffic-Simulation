"""
The emergency observer can tell a necessary stop from an unnecessary one.

An observer that labels every stop "necessary" would agree with any claim
about emergency priority, so both labels are driven here: a stop forced for
no reason at all (the vehicle's own commanded speed set to zero on an empty
road) must come out UNNECESSARY, and a stop for a pedestrian standing on the
path must come out NECESSARY -- with the engine's own cause recorded beside
it but not used.
"""

import contextlib
import io
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from test_pedestrian_hazard import Scene   # noqa: E402


def stops(scene):
    s = scene.engine.emergency_observer.summary(scene.engine)
    return next(v for v in s["vehicles"] if v["vehicle_id"] == scene.vehicle.id)


def test_a_stop_with_nothing_in_the_way_is_unnecessary():
    scene = Scene(vehicle_type="emergency", speed_mps=12.0)
    scene.run(2.0)
    # Stop it for no reason: commanded speed zero, empty road.
    scene.vehicle.base_speed = 0.0
    scene.run(2.0)
    v = stops(scene)
    assert v["stops_total"] == 1
    assert v["stops_unnecessary"] == 1
    assert v["stops"][0]["constraints"] == []


def test_a_stop_for_a_pedestrian_on_the_path_is_necessary():
    scene = Scene(vehicle_type="emergency", speed_mps=12.0)
    point, heading = scene.ahead(45.0)
    scene.pedestrian_at(point, heading=heading + math.pi / 2)
    scene.run(10.0)
    v = stops(scene)
    assert v["stops_total"] == 1
    assert v["stops_necessary"] == 1
    assert v["stops"][0]["constraints"] == ["pedestrian"]
    assert v["stops"][0]["engine_cause"] == "pedestrian"


def test_the_observer_never_writes_to_the_engine():
    scene = Scene(vehicle_type="emergency", speed_mps=12.0)
    scene.run(1.0)
    e = scene.engine
    before = (scene.vehicle.position, scene.vehicle.speed, e.tick,
              dict(e._last_pedestrian_factors))
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(5):
            e.emergency_observer.observe(e)
    after = (scene.vehicle.position, scene.vehicle.speed, e.tick,
             dict(e._last_pedestrian_factors))
    assert before == after
