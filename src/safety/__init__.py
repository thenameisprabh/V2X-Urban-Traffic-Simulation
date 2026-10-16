"""
Independent safety detectors.

Everything in this package measures the simulation's *outcome* — where
agents actually ended up — rather than reading back a flag written by the
control logic that produced that outcome. That separation is the point: a
compliance number produced by the same code that enforces compliance proves
nothing.

Modules:
    signal_compliance — red-light violations, valid stops, green releases,
        yellow decisions and emergency exceptions, detected by watching
        vehicles cross stop lines.
    pedestrian_conflict — predicted vehicle/pedestrian conflicts, and
        whether the vehicle that should have yielded did. Separates a
        justified yield from an unnecessary one, which a collision count
        alone cannot do.
    emergency_observer — emergency-vehicle stops, each classified as
        necessary or unnecessary from geometry and signal state alone,
        plus max stall, mission timings and vehicles yielded.
"""

from .signal_compliance import (SignalComplianceDetector,      # noqa: F401
                                SignalViolation)
from .pedestrian_conflict import (PedestrianConflict,          # noqa: F401
                                  PedestrianConflictDetector,
                                  CONFLICT_MARGIN_M,
                                  PREDICTION_HORIZON_S)
from .emergency_observer import EmergencyObserver               # noqa: F401

__all__ = ["SignalComplianceDetector", "SignalViolation",
           "PedestrianConflictDetector", "PedestrianConflict",
           "CONFLICT_MARGIN_M", "PREDICTION_HORIZON_S", "EmergencyObserver"]
