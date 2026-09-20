"""
Condition x seed sweeps, aggregation and export.

A single run of a stochastic simulation is an anecdote. The matrix runs
every condition over the same set of seeds so a difference between
conditions can be separated from the difference between seeds, and reports
the spread alongside the mean — a comparison table with means and no
variance is not evidence.
"""

import csv
import json
import math
import statistics

from .config import CONDITIONS, TRAFFIC_DISTINCT_CONDITIONS, ExperimentConfig
from .runner import run_experiment


class ExperimentMatrix:
    """
    A set of (condition, seed) runs sharing one base configuration.

    Every run differs from every other only in its condition and its seed,
    which is what makes the comparison a comparison.
    """

    def __init__(self, base_config, conditions=None, seeds=(1234,),
                 name="matrix"):
        if isinstance(base_config, dict):
            base_config = ExperimentConfig.from_dict(base_config)
        self.base_config = base_config
        self.condition_names = list(conditions or TRAFFIC_DISTINCT_CONDITIONS)
        self.seeds = list(seeds)
        self.name = name
        self.results = []

    def plan(self):
        """Every run this matrix will perform, before running any of it."""
        planned = []
        for condition_name in self.condition_names:
            condition = CONDITIONS.get(condition_name)
            if condition is None:
                raise ValueError(
                    f"unknown condition {condition_name!r}; known: "
                    f"{', '.join(sorted(CONDITIONS))}")
            for seed in self.seeds:
                config = condition.apply(self.base_config).with_(
                    seed=seed,
                    name=f"{self.name}:{condition_name}:{seed}")
                planned.append((condition, config))
        return planned

    def run(self, progress=None):
        """Run every planned experiment. Returns the list of results."""
        planned = self.plan()
        self.results = []
        for index, (_condition, config) in enumerate(planned):
            if progress is not None:
                progress(index, len(planned), config)
            self.results.append(run_experiment(config))
        return self.results

    # ── reporting ───────────────────────────────────────────────────────

    def rows(self):
        return [result.row() for result in self.results]

    def aggregate(self):
        return aggregate(self.results)

    def compare(self, against="baseline"):
        return compare(self.results, against=against)

    def report(self):
        """Everything a reader needs: the plan, the caveats, the numbers."""
        used = [CONDITIONS[name].to_dict() for name in self.condition_names
                if name in CONDITIONS]
        return {
            "name":        self.name,
            "base_config": self.base_config.to_dict(),
            "seeds":       self.seeds,
            "conditions":  used,
            "caveats":     [
                {"condition": condition["name"], "caveat": condition["caveat"]}
                for condition in used if condition.get("caveat")],
            "runs":        len(self.results),
            "aggregate":   self.aggregate(),
            "comparison":  self.compare(),
            "rows":        self.rows(),
            "notes": sorted({note for result in self.results
                             for note in result.notes}),
        }


# ── aggregation ─────────────────────────────────────────────────────────

# Metrics where a difference is meaningful, and which direction is better.
# "lower" / "higher" / None (report only, no direction implied).
METRIC_DIRECTION = {
    "safety.vehicle_vehicle_collisions":   "lower",
    "safety.vehicle_pedestrian_collisions": "lower",
    "safety.near_misses":                  "lower",
    "safety.signal_violations":            "lower",
    "safety.deadlocks_resolved":           "lower",
    "safety.min_separation_m":             "higher",
    "traffic.average_speed_mps":           None,
    "traffic.stopped_fraction":            "lower",
    "emergency.response_time_s":           "lower",
    "emergency.yielding_vehicles":         "higher",
    "v2x.eva_yield_ticks":                 None,
    "v2x.channel_pdr":                     "higher",
}


def aggregate(results):
    """
    Mean, standard deviation, min and max per condition per metric.

    Only numeric fields are aggregated, and a field that is None in any run
    is reported with the count of runs that produced it — so a mean over
    two of five seeds can never be mistaken for a mean over five.
    """
    by_condition = {}
    for result in results:
        by_condition.setdefault(result.config.condition, []).append(result)

    aggregated = {}
    for condition_name, condition_results in by_condition.items():
        rows = [result.row() for result in condition_results]
        keys = sorted({key for row in rows for key in row})
        summary = {"runs": len(rows), "seeds": [r.config.seed
                                                for r in condition_results]}
        for key in keys:
            values = [row.get(key) for row in rows]
            numeric = [v for v in values
                       if isinstance(v, (int, float)) and not isinstance(v, bool)
                       and v is not None and math.isfinite(v)]
            if not numeric:
                continue
            summary[key] = {
                "mean":  round(statistics.fmean(numeric), 4),
                "stdev": (round(statistics.stdev(numeric), 4)
                          if len(numeric) > 1 else 0.0),
                "min":   round(min(numeric), 4),
                "max":   round(max(numeric), 4),
                "n":     len(numeric),
                "missing": len(values) - len(numeric),
            }
        aggregated[condition_name] = summary
    return aggregated


def compare(results, against="baseline"):
    """
    Each condition against a reference condition, metric by metric.

    Reports the absolute and relative difference of the means, the pooled
    spread, and — crucially — whether the difference exceeds the spread.
    A difference smaller than the seed-to-seed variation is labelled
    `within_noise`, so a table cannot imply an effect the data does not
    support.
    """
    aggregated = aggregate(results)
    reference = aggregated.get(against)
    if reference is None:
        return {"error": f"no runs for reference condition {against!r}",
                "available": sorted(aggregated)}

    comparison = {"reference": against, "conditions": {}}
    for condition_name, summary in aggregated.items():
        if condition_name == against:
            continue
        deltas = {}
        for metric, direction in METRIC_DIRECTION.items():
            base = reference.get(metric)
            other = summary.get(metric)
            if not isinstance(base, dict) or not isinstance(other, dict):
                continue
            difference = other["mean"] - base["mean"]
            spread = max(base["stdev"], other["stdev"])
            relative = (difference / base["mean"]
                        if base["mean"] not in (0, 0.0) else None)
            entry = {
                "reference_mean": base["mean"],
                "condition_mean": other["mean"],
                "difference":     round(difference, 4),
                "relative":       (round(relative, 4)
                                   if relative is not None else None),
                "pooled_spread":  round(spread, 4),
                "within_noise":   abs(difference) <= spread,
                "direction":      direction,
            }
            if direction is not None and not entry["within_noise"]:
                entry["better"] = (difference < 0 if direction == "lower"
                                   else difference > 0)
            deltas[metric] = entry
        comparison["conditions"][condition_name] = {
            "caveat": (CONDITIONS[condition_name].caveat
                       if condition_name in CONDITIONS else None),
            "metrics": deltas,
        }
    seed_counts = {name: summary.get("runs", 0)
                   for name, summary in aggregated.items()}
    fewest = min(seed_counts.values()) if seed_counts else 0
    if fewest < 3:
        comparison["warning"] = (
            f"Only {fewest} seed(s) per condition. A standard deviation over "
            f"fewer than three runs is a weak estimate of seed variation, so "
            f" is unreliable in both directions here. Use at "
            f"least 5 seeds for any figure that goes in a report.")
    comparison["seeds_per_condition"] = seed_counts
    comparison["interpretation"] = (
        "`within_noise` is true when the difference between condition means "
        "is no larger than the larger of the two standard deviations across "
        "seeds. Treat those rows as showing no measured effect, whatever "
        "the sign of the difference.")
    return comparison


# ── export ──────────────────────────────────────────────────────────────

def write_json(report, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return path


def write_csv(rows, path):
    """One row per run, every metric a column. Empty for an empty run set."""
    rows = list(rows)
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return path
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path
