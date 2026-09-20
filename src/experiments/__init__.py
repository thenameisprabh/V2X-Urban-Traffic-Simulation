"""
Reproducible experiments.

An experiment here is a seeded, fully-specified run of the simulation whose
configuration and results are both serialisable. Two rules make the results
usable in a thesis:

1. **Everything that can change the outcome is in the config.** Seed,
   population, weather, V2X channel, duration, scenario, emergency
   dispatch. Nothing is read from global state. Re-running a saved config
   reproduces the run exactly, and `test_experiments.py` asserts that.

2. **Nothing is computed that was not measured.** Every metric comes from
   the engine's own state or from an independent detector
   (`src/safety/`). Where a figure cannot be measured in a given run — no
   emergency was dispatched, so there is no response time — it is `None`,
   never zero.

Modules:
    config  — ExperimentConfig and the named conditions
    runner  — running one experiment, and the metrics collected
    matrix  — condition x seed sweeps, aggregation and CSV/JSON export
"""

from .config import (CONDITIONS, Condition, ExperimentConfig,      # noqa: F401
                     describe_conditions)
from .runner import ExperimentResult, run_experiment               # noqa: F401
from .matrix import (ExperimentMatrix, aggregate, compare,         # noqa: F401
                     write_csv, write_json)

__all__ = [
    "Condition", "CONDITIONS", "ExperimentConfig", "describe_conditions",
    "ExperimentResult", "run_experiment",
    "ExperimentMatrix", "aggregate", "compare", "write_csv", "write_json",
]
