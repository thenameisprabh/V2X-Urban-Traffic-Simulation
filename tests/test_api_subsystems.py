"""
HTTP surface for the weather, V2X channel, sensor and experiment
subsystems.

The recurring check across all of them: an endpoint must report what is
actually configured and running, never what was asked for. A weather POST
with an unknown condition, a channel POST with a bad field, an AI
experiment with no provider — each must come back saying what really
happened.
"""

import asyncio
import contextlib
import io
import json
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server                                                      # noqa: E402
from src.road_network import RoadNetwork                            # noqa: E402
from src.simulation_engine import SimulationEngine                  # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"


class FakeRequest:
    def __init__(self, payload):
        self._payload = payload

    async def json(self):
        if self._payload is None:
            raise ValueError("no body")
        return self._payload


def body_of(response):
    return json.loads(bytes(response.body).decode("utf-8"))


@pytest.fixture
def live_engine(monkeypatch):
    random.seed(321)
    with contextlib.redirect_stdout(io.StringIO()):
        network = RoadNetwork()
        network.load_from_json(str(MAP_PATH))
        engine = SimulationEngine(network)
        engine.spawn_agents({"vehicles": 10, "pedestrians": 6})
        for _ in range(180):
            engine.update(1.0 / 60.0)
    monkeypatch.setattr(server, "simulation_engine", engine)
    monkeypatch.setattr(server, "road_network", network)
    return engine


# ── weather ─────────────────────────────────────────────────────────────

def test_weather_status_reports_current_and_available(live_engine):
    payload = body_of(asyncio.run(server.weather_status()))
    assert payload["status"] == "ok"
    assert payload["current"]["condition"] == "clear"
    assert payload["current"]["is_clear"] is True
    names = {entry["condition"] for entry in payload["available"]["conditions"]}
    assert {"clear", "rain", "fog", "snow"} <= names


def test_setting_weather_applies_it_and_reports_the_effects(live_engine):
    response = asyncio.run(server.set_weather(
        FakeRequest({"condition": "snow", "intensity": 0.75})))
    payload = body_of(response)
    assert payload["status"] == "ok"
    assert payload["applied"]["condition"] == "snow"
    assert payload["applied"]["intensity"] == 0.75
    assert payload["changed"] is True
    assert payload["applied"]["effects"]["desired_speed_factor"] < 1.0
    # ...and the engine really holds it.
    assert live_engine.weather.condition.value == "snow"


def test_unknown_weather_reports_what_was_actually_applied(live_engine):
    """The endpoint must not let a caller believe a condition is running
    when it is not."""
    payload = body_of(asyncio.run(server.set_weather(
        FakeRequest({"condition": "volcanic_ash"}))))
    assert payload["applied"]["condition"] == "clear"
    assert payload["changed"] is False
    assert payload["requested"]["condition"] == "volcanic_ash"


def test_weather_is_reported_in_state_and_metrics(live_engine):
    asyncio.run(server.set_weather(FakeRequest({"condition": "fog"})))
    metrics = body_of(asyncio.run(server.get_metrics()))
    assert metrics["status"] == "ok"
    with contextlib.redirect_stdout(io.StringIO()):
        state = body_of(asyncio.run(server.get_state()))
    assert state["weather"]["condition"] == "fog"


# ── V2X channel ─────────────────────────────────────────────────────────

def test_channel_status_reports_the_ideal_default(live_engine):
    payload = body_of(asyncio.run(server.v2x_channel_status()))
    assert payload["status"] == "ok"
    assert payload["config"]["is_ideal"] is True
    assert payload["modelling_notes"]


def test_configuring_the_channel_applies_and_reports_it(live_engine):
    payload = body_of(asyncio.run(server.configure_v2x_channel(
        FakeRequest({"packet_loss": 0.25, "latency_ms": 40.0}))))
    assert payload["status"] == "ok"
    assert payload["applied"]["packet_loss"] == 0.25
    assert payload["applied"]["is_ideal"] is False
    assert live_engine.v2x_channel.config.packet_loss == 0.25


def test_disabling_v2x_reports_the_perception_fallback(live_engine):
    """Turning V2X off must be reported as a change of awareness range,
    not as safety being switched off."""
    payload = body_of(asyncio.run(server.configure_v2x_channel(
        FakeRequest({"enabled": False}))))
    assert payload["awareness"]["v2x_enabled"] is False
    assert payload["awareness"]["perception_range_m"] > 0


def test_unknown_channel_setting_is_rejected(live_engine):
    response = asyncio.run(server.configure_v2x_channel(
        FakeRequest({"quantum_entanglement": True})))
    assert response.status_code == 400
    assert body_of(response)["status"] == "error"


# ── sensors ─────────────────────────────────────────────────────────────

def test_sensors_status_lists_types_and_states_the_fidelity(live_engine):
    payload = body_of(asyncio.run(server.sensors_status()))
    assert payload["status"] == "ok"
    assert {"lidar", "camera", "radar", "gps", "imu", "ultrasonic"} \
        <= set(payload["types"])
    for spec in payload["specs"]:
        assert "not a physical sensor simulation" in spec["fidelity"]
        assert spec["notes"]


def test_sensing_returns_fused_detections(live_engine):
    with contextlib.redirect_stdout(io.StringIO()):
        response = asyncio.run(server.sensors_sense(
            FakeRequest({"count": 2, "types": ["lidar", "radar"]})))
    payload = body_of(response)
    assert payload["status"] == "ok"
    assert len(payload["observers"]) == 2
    for observer_id in payload["observers"]:
        fused = payload["fused"][observer_id]
        assert "ground-truth association" in fused["association"]


def test_sensing_does_not_disturb_the_live_simulation(live_engine):
    before = [(v.id, v.lane_id, v.position) for v in live_engine.vehicles]
    tick_before = live_engine.tick
    with contextlib.redirect_stdout(io.StringIO()):
        asyncio.run(server.sensors_sense(FakeRequest({"count": 3})))
    assert live_engine.tick == tick_before
    assert [(v.id, v.lane_id, v.position)
            for v in live_engine.vehicles] == before


def test_unknown_sensor_type_is_rejected(live_engine):
    response = asyncio.run(server.sensors_sense(
        FakeRequest({"count": 1, "types": ["tricorder"]})))
    assert response.status_code == 400


# ── experiments ─────────────────────────────────────────────────────────

def test_conditions_endpoint_separates_traffic_distinct_conditions():
    payload = body_of(asyncio.run(server.experiment_conditions()))
    assert payload["status"] == "ok"
    names = {entry["name"] for entry in payload["conditions"]}
    assert {"baseline", "v2x", "v2x_lossy"} <= names
    assert set(payload["traffic_distinct"]) == {"baseline", "v2x", "v2x_lossy"}
    # The instrumentation-only conditions carry their caveat.
    for entry in payload["conditions"]:
        if entry["name"] in ("v2x_ai", "lidar_v2x", "lidar_ai_v2x"):
            assert entry["caveat"], entry["name"]


def test_running_an_experiment_returns_measured_metrics():
    response = asyncio.run(server.experiments_run(FakeRequest({
        "condition": "v2x", "seed": 7, "vehicles": 12, "pedestrians": 8,
        "duration_s": 12.0, "warmup_s": 3.0})))
    payload = body_of(response)
    assert payload["status"] == "ok"
    metrics = payload["result"]["metrics"]
    assert metrics["safety"]["vehicle_vehicle_collisions"] == 0
    assert metrics["traffic"]["vehicle_ticks"] > 0
    assert payload["row"]["condition"] == "v2x"


def test_running_an_experiment_does_not_touch_the_live_simulation(live_engine):
    """An experiment runs headlessly in its own engine."""
    before = [(v.id, v.lane_id, v.position) for v in live_engine.vehicles]
    asyncio.run(server.experiments_run(FakeRequest({
        "condition": "baseline", "seed": 3, "vehicles": 10,
        "pedestrians": 5, "duration_s": 10.0, "warmup_s": 2.0})))
    assert [(v.id, v.lane_id, v.position)
            for v in live_engine.vehicles] == before


def test_an_overlong_experiment_is_refused_rather_than_blocking():
    response = asyncio.run(server.experiments_run(
        FakeRequest({"condition": "v2x", "duration_s": 3600})))
    assert response.status_code == 400
    assert "run_experiments.py" in body_of(response)["message"]


def test_experiment_response_carries_the_condition_caveat():
    response = asyncio.run(server.experiments_run(FakeRequest({
        "condition": "v2x_ai", "seed": 5, "vehicles": 8, "pedestrians": 5,
        "duration_s": 8.0, "warmup_s": 2.0,
        "ai_prompt": "Create light traffic"})))
    payload = body_of(response)
    assert payload["status"] == "ok"
    assert payload["caveat"], "an AI condition must carry its caveat"
    assert "does not drive vehicles" in payload["caveat"]
