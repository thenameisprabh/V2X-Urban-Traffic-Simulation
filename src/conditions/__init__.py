"""
Environmental conditions: weather, visibility and what they do to traffic.

Kept out of the simulation engine because the engine is a monolith already,
and because the one property that makes this feature safe to add needs to
be provable in isolation:

    **CLEAR weather is the identity.** Every multiplier is exactly 1.0 and
    every derived distance is unchanged, so a simulation with weather
    present but clear behaves bit-for-bit as it did before this package
    existed.

See `weather.py` for what each condition actually changes, and — more
importantly — for what it deliberately does not.
"""

from .weather import (WEATHER_PROFILES, WeatherCondition,        # noqa: F401
                      WeatherModel, describe_conditions)

__all__ = ["WeatherCondition", "WeatherModel", "WEATHER_PROFILES",
           "describe_conditions"]
