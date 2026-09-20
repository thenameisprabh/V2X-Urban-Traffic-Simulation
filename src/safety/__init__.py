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
"""

from .signal_compliance import (SignalComplianceDetector,      # noqa: F401
                                SignalViolation)

__all__ = ["SignalComplianceDetector", "SignalViolation"]
