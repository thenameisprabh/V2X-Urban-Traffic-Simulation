"""
Weather as a causal effect on traffic, not a background colour.

The load-bearing test here is `test_clear_weather_is_bit_identical`: the
whole reason weather could be added to a frozen safety model without
re-litigating any invariant is that CLEAR is the identity. If that ever
stops being true, every baseline number in this project is invalidated,
and this test is what would catch it.

The second group checks the effects are real and in the right direction,
and the third checks the invariants still hold in the worst condition the
model has.
"""

import contextlib
import io
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork                          # noqa: E402
from src.simulation_engine import (FOLLOWING_HARD_STOP_GAP_M,     # noqa: E402
                                   FOLLOWING_SLOWDOWN_ZONE_M,
                                   PEDESTRIAN_CROSS_SPEED_MPS,
                                   PEDESTRIAN_WALK_SPEED_MPS,
                                   SIGNAL_APPROACH_DISTANCE_M,
                                   SimulationEngine)
from src.conditions import (WEATHER_PROFILES, WeatherCondition,   # noqa: E402
                            WeatherModel, describe_conditions)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


def run(engine, seconds, vehicles=25, pedestrians=15, seed=2024):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        for _ in range(int(seconds / DT)):
            engine.update(DT)
    return engine


def trace(engine):
    """A fingerprint of the whole simulation state, for exact comparison."""
    return {
        "tick": engine.tick,
        "vehicles": [(v.id, v.lane_id, round(v.position, 12),
                      round(v.speed, 12)) for v in engine.vehicles],
        "pedestrians": [(p.id, p.state, p.sidewalk_id, round(p.position, 12),
                         round(p.cross_progress, 12))
                        for p in engine.pedestrians],
        "collisions": (engine.collision_count_vehicle_vehicle,
                       engine.collision_count_vehicle_pedestrian),
        "near_misses": engine.near_miss_count,
    }


# ── the identity property ───────────────────────────────────────────────

def test_clear_weather_is_the_identity_on_every_factor():
    model = WeatherModel()
    effects = model.to_dict()["effects"]
    assert model.is_clear
    for name, value in effects.items():
        assert value == 1.0, f"{name} = {value}, must be exactly 1.0 when clear"


def test_zero_intensity_is_the_identity_whatever_the_condition():
    for condition in WeatherCondition:
        model = WeatherModel(condition, intensity=0.0)
        assert model.is_clear, condition
        for name, value in model.to_dict()["effects"].items():
            assert value == 1.0, f"{condition.value}/{name} = {value}"


def test_weather_accessors_return_the_bare_constants_when_clear():
    engine = make_engine()
    assert engine.weather.is_clear
    assert engine._wx_following_hard_stop_gap_m() == FOLLOWING_HARD_STOP_GAP_M
    assert engine._wx_following_slowdown_zone_m() == FOLLOWING_SLOWDOWN_ZONE_M
    assert engine._wx_signal_approach_distance_m() == SIGNAL_APPROACH_DISTANCE_M
    assert engine._wx_pedestrian_walk_speed_mps() == PEDESTRIAN_WALK_SPEED_MPS
    assert engine._wx_pedestrian_cross_speed_mps() == PEDESTRIAN_CROSS_SPEED_MPS


def test_clear_weather_run_is_bit_identical_to_an_explicitly_cleared_one():
    """Two runs from the same seed, one with weather never touched and one
    explicitly set to clear, must produce the same state to the last
    decimal. This is what makes every pre-weather baseline still valid."""
    a = run(make_engine(), 30.0, seed=7)
    b = make_engine()
    b.set_weather("clear")
    b = run(b, 30.0, seed=7)
    assert trace(a) == trace(b)


def test_unknown_weather_name_falls_back_to_clear_not_to_a_crash():
    model = WeatherModel()
    model.set("hurricane_of_frogs")
    assert model.condition == WeatherCondition.CLEAR
    assert model.is_clear


# ── the effects are real, and in the right direction ────────────────────

@pytest.mark.parametrize("condition", [c for c in WeatherCondition
                                       if c != WeatherCondition.CLEAR])
def test_every_adverse_condition_slows_traffic_and_widens_gaps(condition):
    model = WeatherModel(condition)
    assert model.desired_speed_factor < 1.0, condition
    assert model.braking_distance_factor > 1.0, condition
    # Margins may only grow. This is the property that lets weather be
    # switched on without re-checking any safety invariant.
    assert model.following_gap_factor > 1.0, condition
    assert model.signal_approach_factor > 1.0, condition


def test_following_gap_uses_the_square_root_of_braking_distance():
    """Applying the full braking-distance factor on top of an already
    reduced speed would double-count and empty the road."""
    model = WeatherModel(WeatherCondition.SNOW)
    assert model.following_gap_factor == pytest.approx(
        model.braking_distance_factor ** 0.5)
    assert model.following_gap_factor < model.braking_distance_factor


def test_intensity_interpolates_between_clear_and_the_full_profile():
    full = WeatherModel(WeatherCondition.RAIN, 1.0)
    half = WeatherModel(WeatherCondition.RAIN, 0.5)
    assert 1.0 > half.desired_speed_factor > full.desired_speed_factor
    assert half.desired_speed_factor == pytest.approx(
        1.0 + (full.desired_speed_factor - 1.0) * 0.5)


def test_fog_degrades_perception_far_more_than_braking():
    """The case V2X exists to help with: you cannot see, but you can still
    stop. If this inverts, the fog scenario stops testing what it claims."""
    fog = WeatherModel(WeatherCondition.FOG)
    snow = WeatherModel(WeatherCondition.SNOW)
    assert fog.perception_range_factor < snow.perception_range_factor
    assert fog.braking_distance_factor < snow.braking_distance_factor


def test_engine_distances_scale_with_weather():
    engine = make_engine()
    engine.set_weather(WeatherCondition.SNOW)
    assert engine._wx_following_slowdown_zone_m() > FOLLOWING_SLOWDOWN_ZONE_M
    assert engine._wx_following_hard_stop_gap_m() > FOLLOWING_HARD_STOP_GAP_M
    assert engine._wx_signal_approach_distance_m() > SIGNAL_APPROACH_DISTANCE_M
    assert engine._wx_pedestrian_cross_speed_mps() < PEDESTRIAN_CROSS_SPEED_MPS


def test_rain_makes_pedestrians_faster_and_snow_slower():
    engine = make_engine()
    engine.set_weather(WeatherCondition.RAIN)
    assert engine._wx_pedestrian_walk_speed_mps() > PEDESTRIAN_WALK_SPEED_MPS
    engine.set_weather(WeatherCondition.SNOW)
    assert engine._wx_pedestrian_walk_speed_mps() < PEDESTRIAN_WALK_SPEED_MPS


def test_snow_measurably_reduces_average_speed_in_a_real_run():
    """Not a factor check -- an actual measured difference in the traffic
    the engine produces."""
    clear = run(make_engine(), 45.0, seed=31)
    snowy = make_engine()
    snowy.set_weather(WeatherCondition.SNOW)
    snowy = run(snowy, 45.0, seed=31)

    clear_speed = clear.get_metrics()["vehicles"]["average_speed_mps"]
    snow_speed = snowy.get_metrics()["vehicles"]["average_speed_mps"]
    assert snow_speed < clear_speed, (clear_speed, snow_speed)


# ── invariants still hold in the worst condition ────────────────────────

@pytest.mark.parametrize("condition", [WeatherCondition.SNOW,
                                       WeatherCondition.ICE,
                                       WeatherCondition.FOG])
def test_no_collisions_under_adverse_weather(condition):
    """Weather may only widen margins, so the collision invariants must
    hold exactly as they do in the dry."""
    engine = make_engine()
    engine.set_weather(condition)
    engine = run(engine, 60.0, vehicles=30, pedestrians=20, seed=55)

    safety = engine.get_metrics()["safety"]
    assert safety["vehicle_vehicle_collisions"] == 0, condition
    assert safety["vehicle_pedestrian_collisions"] == 0, condition
    assert safety["signal_violations"] == 0, (
        condition, safety["signal_compliance"]["recent_violations"])


def test_weather_does_not_change_signal_timings():
    """Wet roads do not retime a junction. An adaptive controller that
    responded to weather would be a separate, deliberate feature."""
    dry = make_engine()
    wet = make_engine()
    wet.set_weather(WeatherCondition.ICE)

    for _ in range(int(120 / DT)):
        dry.intersection_manager.clear_traffic_state()
        dry.intersection_manager.update(DT)
        wet.intersection_manager.clear_traffic_state()
        wet.intersection_manager.update(DT)
        assert (dry.intersection_manager.current_phases
                == wet.intersection_manager.current_phases)


# ── reporting ───────────────────────────────────────────────────────────

def test_weather_is_reported_in_metrics_and_state():
    engine = make_engine()
    engine.set_weather(WeatherCondition.HEAVY_RAIN, 0.8)

    weather = engine.get_metrics()["weather"]
    assert weather["condition"] == "heavy_rain"
    assert weather["intensity"] == 0.8
    assert weather["is_clear"] is False
    assert weather["effects"]["desired_speed_factor"] < 1.0

    with contextlib.redirect_stdout(io.StringIO()):
        state = engine.get_state()
    assert state["weather"]["condition"] == "heavy_rain"


def test_weather_report_states_what_it_does_not_model():
    """The honesty requirement. A weather feature that quietly implied it
    modelled grip would be worse than the warning it replaced."""
    weather = WeatherModel(WeatherCondition.SNOW).to_dict()
    assert weather["not_modelled"]
    text = " ".join(weather["not_modelled"]).lower()
    assert "yellow commit" in text
    assert "signal phase timings" in text
    assert weather["calibration"]
    assert any("not measured from this simulation" in line.lower()
               for line in weather["calibration"])


def test_describe_conditions_lists_every_condition():
    described = describe_conditions()
    names = {entry["condition"] for entry in described["conditions"]}
    assert names == {c.value for c in WeatherCondition}
    assert len(described["conditions"]) == len(WEATHER_PROFILES)


def test_clear_is_reset_by_engine_clear():
    engine = make_engine()
    engine.set_weather(WeatherCondition.FOG)
    with contextlib.redirect_stdout(io.StringIO()):
        engine.clear()
    assert engine.weather.is_clear
