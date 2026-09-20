"""
The configurable V2X channel: range, loss, latency, ageing, and the
awareness model that makes a "no V2X" condition mean something.

The load-bearing property, as with weather, is that the DEFAULT is the
identity: an engine with a default channel behaves exactly as it did when
the channel was hard-coded and ideal. Everything else in this file is
about the channel actually doing what it claims.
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

from src.conditions import WeatherCondition, WeatherModel          # noqa: E402
from src.road_network import RoadNetwork                           # noqa: E402
from src.simulation_engine import (EVA_YIELD_RANGE_M,              # noqa: E402
                                   SimulationEngine)
from src.v2x_channel import (DEFAULT_PERCEPTION_RANGE_M,           # noqa: E402
                             ChannelConfig, V2XChannel)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0


def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        return SimulationEngine(network)


def run(engine, seconds, vehicles=25, pedestrians=15, seed=606):
    random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": vehicles, "pedestrians": pedestrians})
        for _ in range(int(seconds / DT)):
            engine.update(DT)
    return engine


def trace(engine):
    return [(v.id, v.lane_id, round(v.position, 12), round(v.speed, 12))
            for v in engine.vehicles]


# ── the identity property ───────────────────────────────────────────────

def test_default_channel_is_ideal():
    config = ChannelConfig()
    assert config.is_ideal
    assert config.enabled
    assert config.packet_loss == 0.0
    assert config.latency_ms == 0.0
    assert config.max_message_age_s is None


def test_engine_starts_with_an_ideal_channel():
    engine = make_engine()
    assert engine.v2x_channel.config.is_ideal


def test_ideal_channel_delivers_everything_in_range():
    channel = V2XChannel(ChannelConfig())
    for distance in (0.0, 50.0, 199.9):
        delivered, reason = channel.deliver("EVA", distance, 200.0)
        assert delivered, (distance, reason)
    assert channel.statistics()["pdr"] == 1.0


def test_ideal_channel_awareness_equals_the_nominal_range():
    channel = V2XChannel(ChannelConfig())
    assert channel.awareness_range_m("EVA", EVA_YIELD_RANGE_M) == EVA_YIELD_RANGE_M
    assert channel.awareness_range_m("ICA", 200.0) == 200.0


def test_default_channel_run_is_bit_identical_to_an_explicitly_ideal_one():
    """Every pre-channel baseline must remain valid."""
    a = run(make_engine(), 30.0, seed=12)
    b = make_engine()
    b.configure_v2x(ChannelConfig())
    b = run(b, 30.0, seed=12)
    assert trace(a) == trace(b)


# ── delivery ────────────────────────────────────────────────────────────

def test_out_of_range_is_not_delivered_and_is_counted():
    channel = V2XChannel(ChannelConfig())
    delivered, reason = channel.deliver("EVA", 250.0, 200.0)
    assert not delivered and reason == "out_of_range"
    assert channel.statistics()["dropped_range"] == 1


def test_packet_loss_drops_a_measurable_fraction():
    channel = V2XChannel(ChannelConfig(packet_loss=0.3, seed=1))
    for _ in range(2000):
        channel.deliver("EVA", 10.0, 200.0)
    pdr = channel.statistics()["pdr"]
    assert 0.65 < pdr < 0.75, pdr


def test_distance_dependent_loss_hurts_the_far_receiver_more():
    near = V2XChannel(ChannelConfig(distance_loss_exponent=2.0, seed=2))
    far = V2XChannel(ChannelConfig(distance_loss_exponent=2.0, seed=2))
    for _ in range(2000):
        near.deliver("EVA", 20.0, 200.0)
        far.deliver("EVA", 180.0, 200.0)
    assert near.statistics()["pdr"] > far.statistics()["pdr"]


def test_stale_messages_are_refused():
    channel = V2XChannel(ChannelConfig(max_message_age_s=0.5))
    fresh, _ = channel.deliver("EVA", 10.0, 200.0, message_age_s=0.2)
    stale, reason = channel.deliver("EVA", 10.0, 200.0, message_age_s=1.5)
    assert fresh
    assert not stale and reason == "stale"
    assert channel.statistics()["dropped_stale"] == 1


def test_latency_is_reported_with_jitter():
    channel = V2XChannel(ChannelConfig(latency_ms=50.0, latency_jitter_ms=5.0,
                                       seed=3))
    samples = [channel.latency_s() for _ in range(200)]
    assert all(s >= 0 for s in samples)
    mean = sum(samples) / len(samples)
    assert 0.040 < mean < 0.060, mean
    assert len(set(samples)) > 1, "jitter produced no variation"


def test_disabled_message_type_is_not_delivered():
    channel = V2XChannel(ChannelConfig(eva_enabled=False))
    delivered, reason = channel.deliver("EVA", 10.0, 200.0)
    assert not delivered and reason == "disabled"
    # ...but other types still are.
    assert channel.deliver("ICA", 10.0, 200.0)[0]


def test_channel_counters_are_a_measurement_not_a_restatement():
    channel = V2XChannel(ChannelConfig(packet_loss=0.5, seed=4))
    for _ in range(100):
        channel.deliver("EVA", 10.0, 200.0)
        channel.deliver("EVA", 500.0, 200.0)       # out of range
    stats = channel.statistics()
    assert stats["offered"] == 200
    assert stats["dropped_range"] == 100
    assert stats["delivered"] + stats["dropped_range"] + stats["dropped_loss"] \
        == stats["offered"]


# ── the awareness model ─────────────────────────────────────────────────

def test_disabling_v2x_falls_back_to_perception_range_not_to_nothing():
    """The point of the awareness model: a driver without V2X still sees
    the ambulance in front of them. Turning V2X off must shorten awareness,
    not delete the behaviour."""
    channel = V2XChannel(ChannelConfig.disabled())
    reach = channel.awareness_range_m("EVA", EVA_YIELD_RANGE_M)
    assert reach == DEFAULT_PERCEPTION_RANGE_M
    assert 0 < reach < EVA_YIELD_RANGE_M


def test_weather_shortens_perception_far_more_than_radio():
    fog = WeatherModel(WeatherCondition.FOG)
    with_v2x = V2XChannel(ChannelConfig(), weather=fog)
    without = V2XChannel(ChannelConfig.disabled(), weather=fog)

    radio_loss = 1.0 - with_v2x.radio_range_m(200.0) / 200.0
    perception_loss = 1.0 - (without.perception_range_m()
                             / DEFAULT_PERCEPTION_RANGE_M)
    assert perception_loss > radio_loss
    assert radio_loss < 0.05, "radio should barely notice fog"


def test_engine_awareness_range_follows_the_channel_and_the_weather():
    engine = make_engine()
    assert engine.v2x_channel.awareness_range_m("EVA", EVA_YIELD_RANGE_M) \
        == EVA_YIELD_RANGE_M

    engine.configure_v2x(ChannelConfig.disabled())
    clear_reach = engine.v2x_channel.awareness_range_m("EVA", EVA_YIELD_RANGE_M)
    engine.set_weather(WeatherCondition.FOG)
    foggy_reach = engine.v2x_channel.awareness_range_m("EVA", EVA_YIELD_RANGE_M)
    assert foggy_reach < clear_reach


def test_setting_weather_keeps_the_channel_pointing_at_the_same_model():
    """A stale weather reference would silently make the channel report
    clear-weather ranges in fog."""
    engine = make_engine()
    engine.set_weather(WeatherCondition.SNOW)
    assert engine.v2x_channel.weather is engine.weather
    assert engine.v2x_channel.weather.condition == WeatherCondition.SNOW


# ── effect on the running simulation ────────────────────────────────────

def _eva_yielding(config, seconds=45.0, seed=4242):
    """
    Run an emergency response and measure how much EVA yielding happened.

    Read from `engine._yield_reasons`, which is the engine's own per-tick
    record of which message type is holding each vehicle back — the same
    bookkeeping the causal V2X ledger is built from. Returns
    (distinct vehicles that yielded, total vehicle-ticks of yielding);
    the second is the sensitive measure, because a vehicle that yields
    briefly and one that yields for the whole approach both count once in
    the first.
    """
    random.seed(seed)
    engine = make_engine()
    engine.configure_v2x(config)
    vehicles, ticks = set(), 0
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 40, "pedestrians": 20})
        for _ in range(int(20 / DT)):
            engine.update(DT)
        engine.spawn_emergency_response(location="Keskustori Square")
        for _ in range(int(seconds / DT)):
            engine.update(DT)
            for vehicle_id, reason in engine._yield_reasons.items():
                if reason == "EVA":
                    vehicles.add(vehicle_id)
                    ticks += 1
    return len(vehicles), ticks


def test_disabling_v2x_measurably_reduces_emergency_yielding():
    """The measurable claim behind RQ2: with V2X, more vehicles respond to
    an approaching emergency vehicle, because awareness reaches 200 m
    instead of 70 m of line of sight.

    Measured at seed 4242, 40 vehicles: 10 vehicles / 8308 vehicle-ticks
    with V2X against 4 vehicles / 1895 without. The assertions below are
    loose enough to survive engine changes and strict enough that an
    accidental no-op would fail them."""
    with_vehicles, with_ticks = _eva_yielding(ChannelConfig())
    without_vehicles, without_ticks = _eva_yielding(ChannelConfig.disabled())

    assert with_vehicles > without_vehicles, (with_vehicles, without_vehicles)
    assert with_ticks > without_ticks * 1.5, (with_ticks, without_ticks)


def test_packet_loss_is_causal_not_merely_counted():
    """A configured loss rate must change BEHAVIOUR, not just the PDR
    figure. Measured at seed 4242: 8308 vehicle-ticks of yielding on an
    ideal channel, 4905 at 70 % loss."""
    _v, ideal_ticks = _eva_yielding(ChannelConfig())
    _v, lossy_ticks = _eva_yielding(ChannelConfig(packet_loss=0.7, seed=1))
    assert lossy_ticks < ideal_ticks * 0.85, (ideal_ticks, lossy_ticks)


def test_measured_pdr_matches_the_configured_loss_rate():
    """The reported PDR must be a measurement of what the channel did, not
    a restatement of its setting from a different code path."""
    engine = make_engine()
    engine.configure_v2x(ChannelConfig(packet_loss=0.3, seed=1))
    random.seed(4242)
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 40, "pedestrians": 20})
        for _ in range(int(20 / DT)):
            engine.update(DT)
        engine.spawn_emergency_response(location="Keskustori Square")
        for _ in range(int(30 / DT)):
            engine.update(DT)
    stats = engine.v2x_channel.statistics()
    assert stats["offered"] > 100, "not enough transmissions to measure"
    assert 0.62 < stats["pdr"] < 0.78, stats


def test_message_hold_stops_loss_being_re_rolled_every_tick():
    """The engine ticks at 60 Hz and messages go out at 10 Hz. Rolling loss
    per tick would apply the rate six times per message and make a receiver
    flicker; a transmission must be attempted once per message interval."""
    channel = V2XChannel(ChannelConfig(packet_loss=0.0, message_rate_hz=10.0))
    now = 0.0
    for _ in range(60):                       # one second of 60 Hz ticks
        channel.has_current_message("EVA", "ev", "car", 10.0, 200.0, now)
        now += 1.0 / 60.0
    # ~10 transmissions in one second, not 60.
    assert 8 <= channel.statistics()["offered"] <= 12, channel.statistics()


def test_channel_is_reported_in_metrics():
    engine = make_engine()
    engine.configure_v2x(ChannelConfig.lossy(packet_loss=0.2, latency_ms=40.0))
    channel = engine.get_metrics()["v2x"]["channel"]
    assert channel["config"]["packet_loss"] == 0.2
    assert channel["config"]["is_ideal"] is False
    assert channel["modelling_notes"], "the channel must state its assumptions"
    assert any("not a scheduling delay" in note
               for note in channel["modelling_notes"])


def test_clear_resets_the_channel_to_ideal():
    engine = make_engine()
    engine.configure_v2x(ChannelConfig.disabled())
    with contextlib.redirect_stdout(io.StringIO()):
        engine.clear()
    assert engine.v2x_channel.config.is_ideal


def test_configure_v2x_accepts_a_plain_dict():
    engine = make_engine()
    applied = engine.configure_v2x({"enabled": False, "packet_loss": 0.15})
    assert applied.enabled is False
    assert engine.v2x_channel.config.packet_loss == 0.15


# ── invariants under a degraded channel ─────────────────────────────────

@pytest.mark.parametrize("config_name,config_factory", [
    ("disabled", ChannelConfig.disabled),
    ("lossy", lambda: ChannelConfig.lossy(packet_loss=0.25, latency_ms=80.0)),
])
def test_no_vehicle_pedestrian_collisions_under_a_degraded_channel(
        config_name, config_factory):
    """Pedestrian safety must NOT depend on the radio. PVM yielding is the
    mechanism that keeps VP collisions at zero, and a vehicle that cannot
    receive a message can still see a pedestrian in front of it."""
    engine = make_engine()
    engine.configure_v2x(config_factory())
    engine = run(engine, 60.0, vehicles=30, pedestrians=20, seed=99)
    safety = engine.get_metrics()["safety"]
    assert safety["vehicle_pedestrian_collisions"] == 0, config_name
    assert safety["signal_violations"] == 0, config_name
