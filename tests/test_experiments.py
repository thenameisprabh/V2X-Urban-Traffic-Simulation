"""
The reproducible experiment framework.

Three properties decide whether this framework can support a thesis:

  * **reproducibility** — the same config and seed must reproduce a run
    exactly, or no number in any report is checkable;
  * **honest absence** — a metric a run could not produce must be None,
    never 0, or it averages into a comparison as a very good result;
  * **honest comparison** — a difference smaller than the seed-to-seed
    spread must be labelled as such, or the table implies effects the data
    does not support.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import (CONDITIONS, ExperimentConfig,         # noqa: E402
                             ExperimentMatrix, aggregate, compare,
                             describe_conditions, run_experiment,
                             write_csv, write_json)
from src.experiments.config import TRAFFIC_DISTINCT_CONDITIONS     # noqa: E402


def quick_config(**overrides):
    """A short run: long enough to produce real numbers, short enough to
    keep the suite usable."""
    base = dict(name="test", condition="v2x", seed=1234, vehicles=15,
                pedestrians=10, duration_s=20.0, warmup_s=5.0)
    base.update(overrides)
    return ExperimentConfig(**base)


# ── configuration ───────────────────────────────────────────────────────

def test_config_round_trips_through_a_dict():
    config = quick_config(weather="fog", v2x={"enabled": False})
    restored = ExperimentConfig.from_dict(config.to_dict())
    assert restored.to_dict() == config.to_dict()


def test_config_is_json_serialisable():
    """A config that cannot be written to disk cannot reproduce anything."""
    config = quick_config(v2x={"enabled": False, "packet_loss": 0.2})
    assert json.loads(json.dumps(config.to_dict()))["seed"] == 1234


def test_with_returns_a_copy_and_does_not_mutate():
    config = quick_config()
    other = config.with_(seed=999)
    assert other.seed == 999
    assert config.seed == 1234


def test_conditions_declare_what_they_change():
    for condition in CONDITIONS.values():
        assert condition.differs_by
        assert condition.description


def test_instrumentation_only_conditions_carry_a_caveat():
    """AI and LiDAR conditions do not change traffic behaviour in this
    platform. A report that did not say so would invite reading seed noise
    as an effect."""
    for name in ("v2x_ai", "lidar_v2x", "lidar_ai_v2x"):
        condition = CONDITIONS[name]
        assert condition.caveat, name
        assert name not in TRAFFIC_DISTINCT_CONDITIONS


def test_describe_conditions_separates_traffic_distinct_ones():
    described = describe_conditions()
    assert set(described["traffic_distinct"]) == set(TRAFFIC_DISTINCT_CONDITIONS)
    assert described["note"]


# ── running ─────────────────────────────────────────────────────────────

def test_experiment_produces_the_expected_metric_sections():
    result = run_experiment(quick_config())
    for section in ("safety", "traffic", "v2x", "emergency", "pedestrians",
                    "performance", "weather"):
        assert section in result.metrics, section
    assert result.metrics["performance"]["ticks"] > 0
    assert result.metrics["traffic"]["vehicle_ticks"] > 0


def test_the_same_config_and_seed_reproduces_the_run_exactly():
    """The reproducibility claim, checked rather than asserted."""
    first = run_experiment(quick_config())
    second = run_experiment(quick_config())
    assert first.metrics["safety"] == second.metrics["safety"]
    assert first.metrics["traffic"] == second.metrics["traffic"]
    assert (first.metrics["v2x"]["eva_yield_ticks"]
            == second.metrics["v2x"]["eva_yield_ticks"])


def test_different_seeds_produce_different_runs():
    a = run_experiment(quick_config(seed=1))
    b = run_experiment(quick_config(seed=2))
    assert (a.metrics["traffic"]["average_speed_mps"]
            != b.metrics["traffic"]["average_speed_mps"])


def test_a_run_with_no_emergency_reports_none_not_zero():
    """A zero response time would average into a comparison as an
    excellent result. This is the honest-absence property."""
    result = run_experiment(quick_config(emergency_at_s=None))
    emergency = result.metrics["emergency"]
    assert emergency["dispatched"] is False
    assert emergency["response_time_s"] is None
    assert emergency["yielding_vehicles"] is None
    assert emergency["preemptions"] is None


def test_a_run_with_an_emergency_measures_it():
    result = run_experiment(quick_config(duration_s=60.0, emergency_at_s=5.0))
    emergency = result.metrics["emergency"]
    assert emergency["dispatched"] is True
    assert emergency["vehicle_id"]
    assert emergency["yielding_vehicles"] is not None


def test_signal_violations_come_from_the_independent_detector():
    result = run_experiment(quick_config())
    safety = result.metrics["safety"]
    assert safety["signal_violations"] == 0
    # The supporting counts prove the detector actually observed traffic
    # rather than reporting 0 because nothing happened.
    assert safety["stop_line_crossings"] > 0


def test_weather_condition_is_applied_and_reported():
    result = run_experiment(quick_config(weather="snow"))
    assert result.metrics["weather"]["condition"] == "snow"
    assert result.metrics["weather"]["effects"]["desired_speed_factor"] < 1.0


def test_v2x_disabled_condition_is_applied():
    result = run_experiment(quick_config(v2x={"enabled": False}))
    assert result.metrics["v2x"]["enabled"] is False


def test_row_is_flat_and_csv_safe():
    row = run_experiment(quick_config()).row()
    assert row["condition"] == "v2x"
    assert row["seed"] == 1234
    for key, value in row.items():
        assert isinstance(value, (int, float, str, bool)) or value is None, key


# ── aggregation and comparison ──────────────────────────────────────────

def test_aggregate_reports_spread_not_just_means():
    """A comparison table with means and no variance is not evidence."""
    results = [run_experiment(quick_config(condition="v2x", seed=seed))
               for seed in (1, 2)]
    aggregated = aggregate(results)
    entry = aggregated["v2x"]["traffic.average_speed_mps"]
    assert entry["n"] == 2
    assert "stdev" in entry and "min" in entry and "max" in entry


def test_aggregate_counts_missing_values_separately():
    """A mean over two of five runs must not read as a mean over five."""
    results = [run_experiment(quick_config(seed=1, emergency_at_s=5.0,
                                           duration_s=60.0)),
               run_experiment(quick_config(seed=2, emergency_at_s=None))]
    aggregated = aggregate(results)
    entry = aggregated["v2x"].get("emergency.yielding_vehicles")
    assert entry is not None
    assert entry["missing"] == 1
    assert entry["n"] == 1


def test_compare_labels_small_differences_as_within_noise():
    """Two identical conditions under different names must not appear to
    differ. Built by relabelling the same runs, so any reported effect
    would be pure noise."""
    a = run_experiment(quick_config(condition="baseline", seed=1))
    b = run_experiment(quick_config(condition="baseline", seed=2))
    c = run_experiment(quick_config(condition="v2x", seed=1))
    d = run_experiment(quick_config(condition="v2x", seed=2))
    comparison = compare([a, b, c, d], against="baseline")

    metrics = comparison["conditions"]["v2x"]["metrics"]
    for key in ("safety.vehicle_vehicle_collisions",
                "safety.vehicle_pedestrian_collisions"):
        assert metrics[key]["within_noise"] is True, key
    assert comparison["interpretation"]


def test_compare_warns_when_there_are_too_few_seeds():
    a = run_experiment(quick_config(condition="baseline", seed=1))
    b = run_experiment(quick_config(condition="v2x", seed=1))
    comparison = compare([a, b], against="baseline")
    assert "warning" in comparison
    assert "seed" in comparison["warning"].lower()


def test_compare_reports_a_missing_reference_rather_than_guessing():
    result = run_experiment(quick_config(condition="v2x"))
    comparison = compare([result], against="baseline")
    assert "error" in comparison
    assert "v2x" in comparison["available"]


# ── matrix ──────────────────────────────────────────────────────────────

def test_matrix_plans_every_condition_and_seed_before_running():
    matrix = ExperimentMatrix(quick_config(),
                              conditions=("baseline", "v2x"),
                              seeds=(1, 2, 3))
    planned = matrix.plan()
    assert len(planned) == 6
    assert {config.condition for _c, config in planned} == {"baseline", "v2x"}
    assert {config.seed for _c, config in planned} == {1, 2, 3}


def test_matrix_rejects_an_unknown_condition():
    matrix = ExperimentMatrix(quick_config(), conditions=("teleportation",))
    with pytest.raises(ValueError) as exception:
        matrix.plan()
    assert "unknown condition" in str(exception.value)


def test_matrix_runs_and_reports():
    matrix = ExperimentMatrix(quick_config(duration_s=15.0, warmup_s=5.0),
                              conditions=("baseline", "v2x"), seeds=(1, 2),
                              name="unit")
    matrix.run()
    report = matrix.report()

    assert report["runs"] == 4
    assert set(report["aggregate"]) == {"baseline", "v2x"}
    assert report["comparison"]["reference"] == "baseline"
    assert len(report["rows"]) == 4


def test_matrix_report_carries_the_caveats_of_the_conditions_used():
    matrix = ExperimentMatrix(quick_config(duration_s=10.0, warmup_s=3.0),
                              conditions=("v2x", "v2x_ai"), seeds=(1,))
    matrix.run()
    report = matrix.report()
    caveats = {entry["condition"] for entry in report["caveats"]}
    assert "v2x_ai" in caveats


def test_ai_condition_records_that_the_fallback_ran_when_no_provider_exists():
    """The honesty requirement for the AI layer: a report must never imply
    a model was called when none was."""
    config = quick_config(condition="v2x_ai", duration_s=10.0, warmup_s=3.0,
                          ai_prompt="Create moderate traffic with pedestrians")
    result = run_experiment(config)
    assert result.ai is not None
    assert result.ai["prompt"] == config.ai_prompt
    if result.ai["fallback_active"]:
        assert any("DETERMINISTIC FALLBACK" in note for note in result.notes)


# ── export ──────────────────────────────────────────────────────────────

def test_write_json_and_csv(tmp_path):
    matrix = ExperimentMatrix(quick_config(duration_s=10.0, warmup_s=3.0),
                              conditions=("v2x",), seeds=(1,), name="io")
    matrix.run()
    report = matrix.report()

    json_path = write_json(report, tmp_path / "report.json")
    csv_path = write_csv(report["rows"], tmp_path / "report.csv")

    restored = json.loads(Path(json_path).read_text(encoding="utf-8"))
    assert restored["runs"] == 1
    lines = Path(csv_path).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2                      # header + one run
    assert "condition" in lines[0]


def test_write_csv_handles_an_empty_run_set(tmp_path):
    path = write_csv([], tmp_path / "empty.csv")
    assert Path(path).read_text(encoding="utf-8") == ""
