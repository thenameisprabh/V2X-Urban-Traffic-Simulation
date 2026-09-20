"""
Weather and visibility, as things that change traffic rather than things
that change the background colour.

Before this module, `weather` was parsed from a prompt, stored on the
scenario, and reported with an explicit warning that it was *recorded but
not simulated* (src/scenario_manager.py). That was honest, and it is what
this module replaces.

What weather actually does here
-------------------------------
Every effect below is a multiplier applied at a named call site, and every
one is either speed-reducing or margin-increasing:

  desired_speed_factor      lower target speeds in rain/snow/fog
  braking_distance_factor   longer stopping distance on a wet or icy road,
                            expressed as a LARGER following gap and an
                            EARLIER start to signal braking — which is what
                            a longer stopping distance means for a driver
  following_gap_factor      derived from braking_distance_factor
  signal_approach_factor    derived from braking_distance_factor
  pedestrian_speed_factor   people hurry in rain and pick their way in snow
  pedestrian_patience_factor  willingness to wait rather than cross
  perception_range_factor   what a camera/LiDAR can see (rain and fog
                            attenuate a LiDAR return; this is real, not
                            decorative)
  v2x_range_factor          radio range under precipitation

Why every effect increases margins
----------------------------------
This engine's vehicles decelerate within one tick (see
`_accel_limited_speed`: increases are rate-limited, decreases are not).
That is physically implausible but safety-conservative, and several
invariants — 0 vehicle/pedestrian collisions above all — currently rest on
it. Modelling "longer braking distance" as *weaker braking* would attack
exactly that guarantee and would produce collisions in the rain.

So longer braking distance is modelled the way a driver experiences it:
**more space**. Gaps grow, braking starts earlier, speeds drop. Those
changes can only widen safety margins, which is why weather can be turned
on without re-litigating any invariant. When bounded deceleration is
implemented (see docs/ARCHITECTURE_AUDIT.md §2), `braking_distance_factor`
is the number that feeds it, and it is already here.

What weather deliberately does NOT change
-----------------------------------------
  * the yellow commit distance. In reality a longer stopping distance
    widens the dilemma zone and sends more drivers *through* a yellow.
    Modelling that would put more vehicles into the junction on a yellow
    and lean on the all-red clearance to catch them. The all-red is frozen
    at 2.5 s and is a safety interval, not a budget to spend, so the
    commit window is left alone and the trade is recorded here.
  * signal phase timings. Wet roads do not retime a junction, and an
    adaptive controller that responded to rain would be a separate,
    deliberate feature.
  * collision thresholds, the 13 m stop-line setback, the all-red, or any
    other invariant.

Calibration
-----------
The numbers in WEATHER_PROFILES are engineering estimates in the range
transport literature reports for wet/snow/fog operation (10-30 % speed
reduction, 1.3-2.5x stopping distance, visibility-limited perception).
They are stated as estimates in `PROFILE_SOURCES` and are NOT presented as
measurements from this simulation. A thesis using them should cite the
source it prefers and adjust the profile; that is a one-line change here,
which is why they are in a table rather than scattered through the engine.
"""

from enum import Enum


class WeatherCondition(str, Enum):
    """The conditions this model knows. Matches src/ai/schemas.py Weather."""

    CLEAR = "clear"
    RAIN = "rain"
    HEAVY_RAIN = "heavy_rain"
    FOG = "fog"
    SNOW = "snow"
    ICE = "ice"


PROFILE_SOURCES = (
    "Speed reductions and stopping-distance multipliers are engineering "
    "estimates in the range commonly reported for adverse-weather road "
    "operation. They are NOT measured from this simulation and are not "
    "calibrated against a specific field study.",
    "Perception range factors reflect that rain and fog attenuate LiDAR "
    "returns and shorten camera range; the magnitudes are illustrative.",
    "V2X range factors are small because sub-6 GHz vehicular radio is far "
    "less affected by precipitation than optical sensing.",
)


class WeatherProfile:
    """One condition's effects. All fields are multipliers; 1.0 = no change."""

    __slots__ = ("condition", "label", "visibility_m",
                 "desired_speed_factor", "braking_distance_factor",
                 "pedestrian_speed_factor", "pedestrian_patience_factor",
                 "perception_range_factor", "perception_confidence",
                 "v2x_range_factor", "description")

    def __init__(self, condition, label, visibility_m,
                 desired_speed_factor, braking_distance_factor,
                 pedestrian_speed_factor, pedestrian_patience_factor,
                 perception_range_factor, perception_confidence,
                 v2x_range_factor, description):
        self.condition = condition
        self.label = label
        self.visibility_m = visibility_m
        self.desired_speed_factor = desired_speed_factor
        self.braking_distance_factor = braking_distance_factor
        self.pedestrian_speed_factor = pedestrian_speed_factor
        self.pedestrian_patience_factor = pedestrian_patience_factor
        self.perception_range_factor = perception_range_factor
        self.perception_confidence = perception_confidence
        self.v2x_range_factor = v2x_range_factor
        self.description = description

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__
                if name != "condition"} | {"condition": self.condition.value}


WEATHER_PROFILES = {
    WeatherCondition.CLEAR: WeatherProfile(
        WeatherCondition.CLEAR, "Clear", visibility_m=10000.0,
        desired_speed_factor=1.0, braking_distance_factor=1.0,
        pedestrian_speed_factor=1.0, pedestrian_patience_factor=1.0,
        perception_range_factor=1.0, perception_confidence=1.0,
        v2x_range_factor=1.0,
        description="Dry road, full visibility. The identity condition: "
                    "nothing is scaled."),
    WeatherCondition.RAIN: WeatherProfile(
        WeatherCondition.RAIN, "Rain", visibility_m=2000.0,
        desired_speed_factor=0.90, braking_distance_factor=1.35,
        pedestrian_speed_factor=1.15,      # people hurry in the rain
        pedestrian_patience_factor=0.85,   # ...and wait less willingly
        perception_range_factor=0.85, perception_confidence=0.90,
        v2x_range_factor=0.97,
        description="Wet carriageway. Lower speeds, longer gaps, brisker "
                    "pedestrians."),
    WeatherCondition.HEAVY_RAIN: WeatherProfile(
        WeatherCondition.HEAVY_RAIN, "Heavy rain", visibility_m=400.0,
        desired_speed_factor=0.78, braking_distance_factor=1.70,
        pedestrian_speed_factor=1.25, pedestrian_patience_factor=0.70,
        perception_range_factor=0.60, perception_confidence=0.70,
        v2x_range_factor=0.92,
        description="Standing water and spray. Markedly reduced speed and "
                    "sensing range."),
    WeatherCondition.FOG: WeatherProfile(
        WeatherCondition.FOG, "Fog", visibility_m=80.0,
        desired_speed_factor=0.70, braking_distance_factor=1.25,
        pedestrian_speed_factor=0.95, pedestrian_patience_factor=1.20,
        perception_range_factor=0.35, perception_confidence=0.55,
        v2x_range_factor=0.99,
        description="Grip is normal; seeing is not. The one condition where "
                    "perception degrades far more than braking, which is "
                    "exactly the case V2X is supposed to help with."),
    WeatherCondition.SNOW: WeatherProfile(
        WeatherCondition.SNOW, "Snow", visibility_m=300.0,
        desired_speed_factor=0.65, braking_distance_factor=2.10,
        pedestrian_speed_factor=0.85,      # picking their way
        pedestrian_patience_factor=1.10,
        perception_range_factor=0.55, perception_confidence=0.60,
        v2x_range_factor=0.95,
        description="Snow-covered carriageway. Large speed reduction and "
                    "much longer stopping distance."),
    WeatherCondition.ICE: WeatherProfile(
        WeatherCondition.ICE, "Ice", visibility_m=1500.0,
        desired_speed_factor=0.55, braking_distance_factor=2.60,
        pedestrian_speed_factor=0.75, pedestrian_patience_factor=1.25,
        perception_range_factor=0.90, perception_confidence=0.85,
        v2x_range_factor=0.99,
        description="Black ice. Visibility is fine, which is what makes it "
                    "dangerous: the stopping distance is more than doubled "
                    "with no visual cue."),
}


class WeatherModel:
    """
    The live weather state, and the factors the simulation reads from it.

    Constructed CLEAR by default, which is the identity: every factor is
    exactly 1.0, so an engine carrying a WeatherModel behaves identically
    to one that never had weather.

    `intensity` (0..1) scales a condition's effects between clear and its
    full profile, so "light rain" and "torrential rain" are the same
    profile at different strengths rather than two hand-tuned tables.
    """

    __slots__ = ("condition", "intensity", "_profile")

    def __init__(self, condition=WeatherCondition.CLEAR, intensity=1.0):
        self.set(condition, intensity)

    # ── state ───────────────────────────────────────────────────────────

    def set(self, condition, intensity=1.0):
        """Change the condition. Unknown names fall back to CLEAR."""
        if isinstance(condition, str):
            try:
                condition = WeatherCondition(condition.lower())
            except ValueError:
                condition = WeatherCondition.CLEAR
        self.condition = condition
        self.intensity = max(0.0, min(1.0, float(intensity)))
        self._profile = WEATHER_PROFILES[condition]
        return self

    @property
    def profile(self):
        return self._profile

    @property
    def is_clear(self):
        """True when this model changes nothing at all."""
        return (self.condition == WeatherCondition.CLEAR
                or self.intensity <= 0.0)

    def _blend(self, value):
        """Interpolate between 1.0 (clear) and the profile's value."""
        if self.is_clear:
            return 1.0
        return 1.0 + (value - 1.0) * self.intensity

    # ── factors the simulation reads ────────────────────────────────────

    @property
    def desired_speed_factor(self):
        """Multiplier on every vehicle's target speed."""
        return self._blend(self._profile.desired_speed_factor)

    @property
    def braking_distance_factor(self):
        """
        How much further it takes to stop. Consumed as a gap multiplier,
        never as weaker braking — see this module's docstring.
        """
        return self._blend(self._profile.braking_distance_factor)

    @property
    def following_gap_factor(self):
        """
        Multiplier on car-following gaps.

        The square root of the braking-distance factor, not the factor
        itself: stopping distance grows with the square of speed, so a
        vehicle already travelling `desired_speed_factor` slower needs
        proportionally less extra room than the raw factor implies.
        Applying the full factor on top of the speed reduction would
        double-count and empty the road.
        """
        return self.braking_distance_factor ** 0.5

    @property
    def signal_approach_factor(self):
        """
        Multiplier on how far ahead of a stop line a vehicle starts
        braking. Same square-root reasoning as following_gap_factor.
        """
        return self.braking_distance_factor ** 0.5

    @property
    def pedestrian_speed_factor(self):
        return self._blend(self._profile.pedestrian_speed_factor)

    @property
    def pedestrian_patience_factor(self):
        return self._blend(self._profile.pedestrian_patience_factor)

    @property
    def perception_range_factor(self):
        """What an optical sensor can still see, as a fraction of nominal."""
        return self._blend(self._profile.perception_range_factor)

    @property
    def perception_confidence(self):
        """
        Confidence a perception stack should attach to its detections.
        Reported to the sensor layer and the UI; it is a stated modelling
        assumption, not a measurement of this simulation's detector.
        """
        return self._blend(self._profile.perception_confidence)

    @property
    def v2x_range_factor(self):
        return self._blend(self._profile.v2x_range_factor)

    @property
    def visibility_m(self):
        """Meteorological visibility. Not blended: it is a stated distance."""
        if self.is_clear:
            return WEATHER_PROFILES[WeatherCondition.CLEAR].visibility_m
        clear = WEATHER_PROFILES[WeatherCondition.CLEAR].visibility_m
        return clear + (self._profile.visibility_m - clear) * self.intensity

    # ── reporting ───────────────────────────────────────────────────────

    def to_dict(self):
        return {
            "condition":   self.condition.value,
            "label":       self._profile.label,
            "intensity":   round(self.intensity, 3),
            "is_clear":    self.is_clear,
            "description": self._profile.description,
            "visibility_m": round(self.visibility_m, 1),
            "effects": {
                "desired_speed_factor":     round(self.desired_speed_factor, 4),
                "braking_distance_factor":  round(self.braking_distance_factor, 4),
                "following_gap_factor":     round(self.following_gap_factor, 4),
                "signal_approach_factor":   round(self.signal_approach_factor, 4),
                "pedestrian_speed_factor":  round(self.pedestrian_speed_factor, 4),
                "pedestrian_patience_factor": round(
                    self.pedestrian_patience_factor, 4),
                "perception_range_factor":  round(self.perception_range_factor, 4),
                "perception_confidence":    round(self.perception_confidence, 4),
                "v2x_range_factor":         round(self.v2x_range_factor, 4),
            },
            "not_modelled": [
                "yellow commit distance (would widen the dilemma zone and "
                "spend the frozen 2.5 s all-red clearance)",
                "signal phase timings",
                "reduced braking authority (this engine decelerates within "
                "one tick; longer stopping distance is modelled as larger "
                "gaps, see src/conditions/weather.py)",
            ],
            "calibration": list(PROFILE_SOURCES),
        }

    def __repr__(self):
        return (f"WeatherModel({self.condition.value}, "
                f"intensity={self.intensity:.2f})")


def describe_conditions():
    """Every condition and what it does, for the API and the UI."""
    return {
        "conditions": [profile.to_dict()
                       for profile in WEATHER_PROFILES.values()],
        "calibration": list(PROFILE_SOURCES),
    }
