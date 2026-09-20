"""
KESKUSTORI V2X - Simulation Engine Package
"""

import sys as _sys

# Windows consoles default stdout/stderr to cp1252, which can't encode the
# emoji this package's modules print (road_network.py, simulation_engine.py,
# etc.) and crashes any direct script/REPL use before it gets anywhere near
# server.py's own startup-time fix for the same issue.
for _stream in (_sys.stdout, _sys.stderr):
    _reconfigure = getattr(_stream, "reconfigure", None)
    if _reconfigure is not None:
        _reconfigure(encoding="utf-8", errors="replace")

__version__ = "1.0"
__author__ = "Traffic Simulation Team"

from .intersection_manager import IntersectionManager
from .road_network import RoadNetwork, Road, Lane, Intersection, SpawnPoint, SignalPhase
from .simulation_engine import SimulationEngine, Vehicle
from .prompt_parser import PromptParser
from .scenario_manager import ScenarioManager
from .metrics import MetricsAggregator

__all__ = [
    'IntersectionManager',
    'RoadNetwork',
    'Road',
    'Lane',
    'Intersection',
    'SpawnPoint',
    'SignalPhase',
    'SimulationEngine',
    'Vehicle',
    'PromptParser',
    'ScenarioManager',
    'MetricsAggregator'
]
