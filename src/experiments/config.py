"""
Experiment configuration and the named conditions a matrix sweeps over.

A `Condition` is a named bundle of settings that answers one research
question by being compared against another condition. The set below is the
comparison the brief asks for — BASELINE vs V2X vs V2X+AI vs LiDAR+V2X vs
LiDAR+AI+V2X — with one honesty caveat attached to each, because two of
those labels do not mean what they look like in this platform:

  * **AI**: the AI layer interprets natural-language scenario prompts into
    a validated `ScenarioRequest`. It does not drive vehicles and it never
    touches safety-critical state (see src/ai/ and the brief's Phase 10).
    So an "AI" condition differs from its non-AI twin only in HOW the
    scenario was specified, not in how the traffic behaves. Running both
    with the same resulting population measures nothing about traffic, and
    `Condition.ai_note` says so on every row of every report.

  * **LiDAR**: the LiDAR pipeline reconstructs an environment from a point
    cloud. It does not feed the running traffic model — the simulation map
    stays authoritative by design (src/lidar/map_builder.py). A "LiDAR"
    condition therefore measures the reconstruction, and its traffic
    numbers are identical to its non-LiDAR twin by construction.

Stating that plainly is the point. A matrix that showed "V2X+AI" beating
"V2X" on collision count would be reporting noise, and this file is where
a reader finds out why before they read the table.

What DOES differ measurably between conditions: the V2X channel (enabled,
disabled, lossy), the weather, the population and the seed.
"""

import sys
from pathlib import Path


def _reject_unknown(kwargs, allowed, what):
    """
    Raise on a setting this config does not have.

    Silently ignoring an unknown key is the worst option available: a
    caller that writes `packet_los=0.3` gets a config that looks accepted,
    a response that says "ok", and a run with no packet loss in it. The
    whole point of these config objects is that a reported setting is the
    setting that ran.
    """
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise TypeError(
            f"unknown {what} setting(s): {', '.join(unknown)}. "
            f"Known settings: {', '.join(sorted(allowed))}")


class ExperimentConfig:
    """
    Everything needed to reproduce one run.

    Attributes:
        name: free-text label for this run.
        condition: the Condition name this run belongs to.
        seed: RNG seed. Same seed + same config => same run.
        vehicles / pedestrians: target population.
        duration_s: simulated seconds.
        dt: fixed timestep. 1/60 matches the server's loop.
        weather / weather_intensity: conditions to apply.
        v2x: a dict of ChannelConfig fields, or None for the ideal channel.
        emergency_at_s: dispatch an emergency response at this sim time,
            or None for no emergency.
        emergency_location: where to dispatch it.
        lidar_scan: run the LiDAR pipeline against a synthetic scan of the
            final traffic state, and report its accuracy.
        ai_prompt: a natural-language prompt to interpret and apply
            instead of the explicit population. Uses the AI provider when
            one is configured and the deterministic fallback otherwise;
            the result records which.
        warmup_s: simulated seconds to run before metrics start
            accumulating, so a run measures steady-state traffic rather
            than the spawn transient.
    """

    __slots__ = ("name", "condition", "seed", "vehicles", "pedestrians",
                 "duration_s", "dt", "weather", "weather_intensity", "v2x",
                 "emergency_at_s", "emergency_location", "lidar_scan",
                 "ai_prompt", "warmup_s", "map_path", "notes")

    def __init__(self, **kwargs):
        _reject_unknown(kwargs, self.__slots__, "experiment")
        self.name = kwargs.get("name", "experiment")
        self.condition = kwargs.get("condition", "custom")
        self.seed = int(kwargs.get("seed", 1234))
        self.vehicles = int(kwargs.get("vehicles", 40))
        self.pedestrians = int(kwargs.get("pedestrians", 25))
        self.duration_s = float(kwargs.get("duration_s", 120.0))
        self.dt = float(kwargs.get("dt", 1.0 / 60.0))
        self.weather = kwargs.get("weather", "clear")
        self.weather_intensity = float(kwargs.get("weather_intensity", 1.0))
        self.v2x = kwargs.get("v2x")
        self.emergency_at_s = kwargs.get("emergency_at_s")
        self.emergency_location = kwargs.get("emergency_location",
                                             "Keskustori Square")
        self.lidar_scan = bool(kwargs.get("lidar_scan", False))
        self.ai_prompt = kwargs.get("ai_prompt")
        self.warmup_s = float(kwargs.get("warmup_s", 15.0))
        self.map_path = kwargs.get("map_path")
        self.notes = list(kwargs.get("notes", []))

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__}

    @classmethod
    def from_dict(cls, data):
        return cls(**(data or {}))

    def with_(self, **overrides):
        """A copy with some fields changed. Used to build a matrix."""
        return ExperimentConfig(**{**self.to_dict(), **overrides})

    def __repr__(self):
        return (f"ExperimentConfig({self.name!r}, condition={self.condition!r}, "
                f"seed={self.seed}, {self.vehicles}v/{self.pedestrians}p, "
                f"{self.duration_s:.0f}s, weather={self.weather})")


class Condition:
    """One named experimental condition, with its honesty caveat."""

    __slots__ = ("name", "label", "v2x", "lidar_scan", "use_ai", "weather",
                 "description", "differs_by", "caveat")

    def __init__(self, name, label, description, differs_by, v2x=None,
                 lidar_scan=False, use_ai=False, weather=None, caveat=None):
        self.name = name
        self.label = label
        self.description = description
        # What actually changes versus BASELINE, in plain words.
        self.differs_by = differs_by
        self.v2x = v2x
        self.lidar_scan = lidar_scan
        self.use_ai = use_ai
        self.weather = weather
        self.caveat = caveat

    def apply(self, config):
        """Return a copy of `config` configured for this condition."""
        overrides = {"condition": self.name}
        if self.v2x is not None:
            overrides["v2x"] = dict(self.v2x)
        if self.weather is not None:
            overrides["weather"] = self.weather
        overrides["lidar_scan"] = self.lidar_scan
        return config.with_(**overrides)

    def to_dict(self):
        return {
            "name":        self.name,
            "label":       self.label,
            "description": self.description,
            "differs_by":  self.differs_by,
            "v2x":         self.v2x,
            "lidar_scan":  self.lidar_scan,
            "use_ai":      self.use_ai,
            "weather":     self.weather,
            "caveat":      self.caveat,
        }


AI_CAVEAT = (
    "The AI layer interprets scenario PROMPTS; it does not drive vehicles "
    "and never modifies safety-critical state. With the same resulting "
    "population, this condition's traffic behaviour is identical to its "
    "non-AI twin. Any difference in the traffic columns below is seed "
    "noise, not an effect of AI.")

LIDAR_CAVEAT = (
    "The LiDAR pipeline reconstructs an environment from a point cloud and "
    "produces a CANDIDATE map; it never feeds the running traffic model, "
    "which keeps data/maps/keskustori.json authoritative. This condition's "
    "traffic columns are identical to its non-LiDAR twin by construction; "
    "what it adds is the reconstruction accuracy columns.")


CONDITIONS = {
    "baseline": Condition(
        name="baseline", label="Baseline (no V2X)",
        description="Vehicles act only on what they can see. Awareness is "
                    "limited to the perception range, weather-degraded.",
        differs_by="—",
        v2x={"enabled": False}),
    "v2x": Condition(
        name="v2x", label="V2X",
        description="Full V2X: EVA, ICA, PVM, SPAT, MAP, BSM over an ideal "
                    "channel. Awareness reaches radio range.",
        differs_by="V2X awareness (200 m EVA radio range vs 70 m line of "
                   "sight), ICA cooperative yielding",
        v2x={"enabled": True}),
    "v2x_lossy": Condition(
        name="v2x_lossy", label="V2X (lossy channel)",
        description="V2X over a channel with packet loss, latency and "
                    "distance-dependent degradation.",
        differs_by="as V2X, but 20 % packet loss, 50 ms latency and "
                   "distance-dependent loss",
        v2x={"enabled": True, "packet_loss": 0.20, "latency_ms": 50.0,
             "distance_loss_exponent": 2.0, "max_message_age_s": 1.0}),
    "v2x_ai": Condition(
        name="v2x_ai", label="V2X + AI",
        description="V2X, with the scenario specified in natural language "
                    "and interpreted by the AI layer (or its deterministic "
                    "fallback).",
        differs_by="how the scenario was SPECIFIED; traffic behaviour is "
                   "the same as V2X",
        v2x={"enabled": True}, use_ai=True, caveat=AI_CAVEAT),
    "lidar_v2x": Condition(
        name="lidar_v2x", label="LiDAR + V2X",
        description="V2X traffic, plus a LiDAR reconstruction of the final "
                    "state scored against ground truth.",
        differs_by="adds LiDAR reconstruction measurement; traffic "
                   "behaviour is the same as V2X",
        v2x={"enabled": True}, lidar_scan=True, caveat=LIDAR_CAVEAT),
    "lidar_ai_v2x": Condition(
        name="lidar_ai_v2x", label="LiDAR + AI + V2X",
        description="All three subsystems active.",
        differs_by="adds LiDAR reconstruction and AI scenario "
                   "interpretation; traffic behaviour is the same as V2X",
        v2x={"enabled": True}, lidar_scan=True, use_ai=True,
        caveat=AI_CAVEAT + " " + LIDAR_CAVEAT),
}


# Conditions whose TRAFFIC behaviour genuinely differs. A comparison table
# should separate these from the ones that differ only in instrumentation.
TRAFFIC_DISTINCT_CONDITIONS = ("baseline", "v2x", "v2x_lossy")


def describe_conditions():
    """Every condition, for the API, the UI and the report header."""
    return {
        "conditions": [condition.to_dict() for condition in CONDITIONS.values()],
        "traffic_distinct": list(TRAFFIC_DISTINCT_CONDITIONS),
        "note": (
            "Only the conditions listed in `traffic_distinct` change how "
            "traffic behaves. The others change how a scenario is specified "
            "or add a measurement, and their traffic columns are expected "
            "to match their twin."),
    }


def project_root():
    return Path(__file__).resolve().parents[2]


def ensure_on_path():
    root = str(project_root())
    if root not in sys.path:
        sys.path.insert(0, root)
