"""
The V2X communication channel: range, latency, packet loss and message age.

Before this module, V2X in this project was an ideal channel. That was
reported honestly — `get_metrics()` documented that PDR measured
"range-based reachability under an ideal, lossless channel" and latency was
a named constant `ASSUMED_LATENCY_MS` rather than a measurement. This
module makes the channel configurable so the assumption becomes a *setting*
that an experiment can vary, which is what Phase 7 asks for.

Two things it controls
----------------------
1. **Delivery.** Whether a message that was generated actually reaches a
   given receiver: range, distance-dependent loss, and a configurable
   baseline loss rate.
2. **Awareness.** Whether the *behaviour* a message would cause happens at
   all. This is the switch that makes a "no V2X" experimental condition
   mean something (see `ChannelConfig.eva_enabled` / `ica_enabled` and
   `V2XChannel.awareness_range_m`).

The awareness question, and why it is modelled this way
-------------------------------------------------------
Turning V2X "off" cannot simply delete every yield, because a driver
without V2X still *sees* the ambulance in front of them. What V2X actually
buys is range and timeliness: awareness of something beyond line of sight,
or beyond what a sensor can resolve in fog.

So `awareness_range_m` is:

    V2X on   ->  the radio range (EVA_RANGE_M etc.), weather-scaled a
                 little, because radio barely cares about rain
    V2X off  ->  a *perception* range, weather-scaled a lot, because that
                 is what an unaided driver or an onboard sensor has

That makes "with V2X" versus "without V2X" a comparison of awareness
distance under the same conditions, which is a real and measurable claim,
instead of a comparison between a simulation that yields and one that
does not.

Defaults are ideal
------------------
`ChannelConfig()` is the ideal channel: full range, no loss, no latency,
V2X enabled. An engine carrying a default channel behaves exactly as it
did before this module existed, and `test_v2x_channel.py` asserts that.
"""

import math
import random


# Perception range (m) a vehicle has WITHOUT V2X, in clear conditions.
# Sized as an unobstructed urban line of sight: roughly what a driver
# resolves an approaching emergency vehicle at on a straight street, and
# the same order as this project's forward camera model
# (src/sensors/models.py). It is an assumption, stated here rather than
# buried, and it is the single number that decides how much V2X appears to
# be worth in any experiment that varies it.
DEFAULT_PERCEPTION_RANGE_M = 70.0

# How strongly the no-V2X perception range is degraded by weather, versus
# the radio's. 1.0 = takes the full weather penalty.
PERCEPTION_WEATHER_SENSITIVITY = 0.90
RADIO_WEATHER_SENSITIVITY = 1.00      # applied to v2x_range_factor, itself small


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


class ChannelConfig:
    """
    Every configurable property of the channel, in one serialisable object.

    The default is the ideal channel, which is also the pre-existing
    behaviour:

        enabled=True, packet_loss=0.0, latency_ms=0.0,
        range_scale=1.0, max_message_age_s=None
    """

    __slots__ = ("enabled", "eva_enabled", "ica_enabled", "pvm_enabled",
                 "spat_enabled", "packet_loss", "range_scale",
                 "distance_loss_exponent", "latency_ms", "latency_jitter_ms",
                 "max_message_age_s", "perception_range_m", "seed",
                 "message_rate_hz", "message_hold_s")

    def __init__(self, **kwargs):
        _reject_unknown(kwargs, self.__slots__, "V2X channel")
        # Master switch. False disables every V2X-mediated behaviour and
        # falls back to perception range.
        self.enabled = kwargs.get("enabled", True)
        # Per-message-type switches, for isolating one mechanism's effect.
        self.eva_enabled = kwargs.get("eva_enabled", True)
        self.ica_enabled = kwargs.get("ica_enabled", True)
        self.pvm_enabled = kwargs.get("pvm_enabled", True)
        self.spat_enabled = kwargs.get("spat_enabled", True)
        # Baseline probability a message is lost regardless of distance.
        self.packet_loss = kwargs.get("packet_loss", 0.0)
        # Multiplier on every nominal range.
        self.range_scale = kwargs.get("range_scale", 1.0)
        # Additional loss growing with (distance / range) ** exponent.
        # 0.0 disables distance-dependent loss entirely (the ideal default).
        self.distance_loss_exponent = kwargs.get("distance_loss_exponent", 0.0)
        # One-way latency. Reported and used for message ageing; this is a
        # synchronous single-process engine, so it is not a delivery delay
        # in the scheduling sense, and that is stated in `describe()`.
        self.latency_ms = kwargs.get("latency_ms", 0.0)
        self.latency_jitter_ms = kwargs.get("latency_jitter_ms", 0.0)
        # Messages older than this are stale and must not be acted on.
        self.max_message_age_s = kwargs.get("max_message_age_s")
        # Awareness range when V2X is off (see module docstring).
        self.perception_range_m = kwargs.get("perception_range_m",
                                             DEFAULT_PERCEPTION_RANGE_M)
        # How often a sender broadcasts. The engine ticks at 60 Hz; a
        # transmission is attempted at most this often, so a stated packet
        # loss rate means what it says instead of being applied six times
        # per message. 10 Hz is the usual BSM/EVA broadcast rate.
        self.message_rate_hz = kwargs.get("message_rate_hz", 10.0)
        # How long a successfully received message keeps the receiver
        # aware. Three message intervals at the default rate: one or two
        # dropped transmissions do not blind a receiver, several in a row
        # do.
        self.message_hold_s = kwargs.get("message_hold_s", 0.3)
        self.seed = kwargs.get("seed", 0)

    @property
    def is_ideal(self):
        """True when this channel changes nothing versus the old behaviour."""
        return (self.enabled and self.eva_enabled and self.ica_enabled
                and self.pvm_enabled and self.spat_enabled
                and self.packet_loss == 0.0 and self.range_scale == 1.0
                and self.distance_loss_exponent == 0.0
                and self.latency_ms == 0.0 and self.latency_jitter_ms == 0.0
                and self.max_message_age_s is None)

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__} | {
            "is_ideal": self.is_ideal}

    @classmethod
    def from_dict(cls, data):
        return cls(**(data or {}))

    @classmethod
    def ideal(cls):
        return cls()

    @classmethod
    def disabled(cls, perception_range_m=DEFAULT_PERCEPTION_RANGE_M):
        """No V2X at all: behaviour falls back to perception range."""
        return cls(enabled=False, perception_range_m=perception_range_m)

    @classmethod
    def lossy(cls, packet_loss=0.1, latency_ms=50.0,
              distance_loss_exponent=2.0, seed=0):
        """A realistic-ish degraded channel, for sensitivity studies."""
        return cls(packet_loss=packet_loss, latency_ms=latency_ms,
                   distance_loss_exponent=distance_loss_exponent,
                   max_message_age_s=1.0, seed=seed)


class V2XChannel:
    """
    The live channel. Decides what is delivered and how far awareness
    reaches, and counts what it did so the effect is measurable.
    """

    # Delivery-state table bounds. Entries are keyed by
    # (message type, sender, receiver); vehicle ids are monotonic, so a
    # long run accumulates entries for agents that have left. Neither
    # figure affects behaviour -- anything older than the stale window is
    # already past message_hold_s and would be treated as "no current
    # message" whether it is in the table or not.
    MAX_DELIVERY_STATE = 20000
    STALE_DELIVERY_STATE_S = 10.0

    def __init__(self, config=None, weather=None):
        self.config = config or ChannelConfig()
        self.weather = weather
        self._rng = random.Random(self.config.seed)
        # (message_type, sender, receiver) -> {last_attempt, last_delivery}.
        # What makes packet loss persist between ticks instead of being
        # re-rolled sixty times a second; see has_current_message.
        self._delivery_state: dict[tuple[str, str, str], dict[str, float | None]] = {}
        self.reset_counters()

    def reset_counters(self):
        self.offered = 0        # delivery opportunities considered
        self.delivered = 0
        self.dropped_range = 0
        self.dropped_loss = 0
        self.dropped_stale = 0
        self.dropped_disabled = 0

    # ── configuration ───────────────────────────────────────────────────

    def configure(self, config):
        self.config = config or ChannelConfig()
        self._rng = random.Random(self.config.seed)
        self._delivery_state = {}
        return self.config

    @property
    def enabled(self):
        return self.config.enabled

    def message_enabled(self, message_type):
        """Whether this message type's behaviour is active at all."""
        if not self.config.enabled:
            return False
        return {
            "EVA":  self.config.eva_enabled,
            "ICA":  self.config.ica_enabled,
            "PVM":  self.config.pvm_enabled,
            "SPAT": self.config.spat_enabled,
        }.get(message_type, True)

    # ── ranges ──────────────────────────────────────────────────────────

    def radio_range_m(self, nominal_range_m):
        """Effective radio range: nominal, scaled, lightly weather-affected."""
        reach = nominal_range_m * self.config.range_scale
        if self.weather is not None and not self.weather.is_clear:
            reach *= self.weather.v2x_range_factor
        return reach

    def perception_range_m(self):
        """Awareness range with no V2X: line of sight, weather-limited."""
        reach = self.config.perception_range_m
        if self.weather is not None and not self.weather.is_clear:
            penalty = 1.0 - self.weather.perception_range_factor
            reach *= (1.0 - penalty * PERCEPTION_WEATHER_SENSITIVITY)
        return max(0.0, reach)

    def awareness_range_m(self, message_type, nominal_range_m):
        """
        How far this mechanism's behaviour reaches under this channel.

        With V2X: the radio range. Without: the perception range. This one
        function is what makes a "no V2X" condition a comparison of
        awareness distance rather than a simulation with the safety
        switched off.
        """
        if self.message_enabled(message_type):
            return self.radio_range_m(nominal_range_m)
        return self.perception_range_m()

    # ── delivery ────────────────────────────────────────────────────────

    def deliver(self, message_type, distance_m, nominal_range_m,
                message_age_s=0.0):
        """
        Would this message reach a receiver `distance_m` away?

        Returns (delivered: bool, reason: str). Every outcome is counted,
        so the channel's own statistics are a measurement of what it did
        rather than a restatement of its settings.
        """
        self.offered += 1
        if not self.message_enabled(message_type):
            self.dropped_disabled += 1
            return False, "disabled"

        reach = self.radio_range_m(nominal_range_m)
        if distance_m > reach:
            self.dropped_range += 1
            return False, "out_of_range"

        max_age = self.config.max_message_age_s
        if max_age is not None and message_age_s > max_age:
            self.dropped_stale += 1
            return False, "stale"

        loss = self.config.packet_loss
        exponent = self.config.distance_loss_exponent
        if exponent > 0 and reach > 0:
            loss += (1.0 - loss) * (distance_m / reach) ** exponent
        if loss > 0 and self._rng.random() < loss:
            self.dropped_loss += 1
            return False, "packet_loss"

        self.delivered += 1
        return True, "delivered"

    def has_current_message(self, message_type, sender_id, receiver_id,
                            distance_m, nominal_range_m, now):
        """
        Does `receiver_id` currently hold a usable message from
        `sender_id`? This is the call that makes packet loss *causal*
        rather than merely counted.

        Why it is not "roll the dice every tick": the engine ticks at 60 Hz
        while V2X messages are broadcast at roughly 10 Hz. Rolling loss per
        tick would apply the loss rate six times per message and make a
        vehicle flicker in and out of yielding, which is neither what a
        30 % PDR means nor what a receiver experiences. Instead a
        transmission is attempted at most once per message interval, and a
        successful one keeps the receiver aware for `message_hold_s` —
        so 30 % loss means roughly 30 % of transmissions missed, and
        awareness lapses only when several are missed in a row.

        With V2X disabled this is pure line of sight: no transmissions, no
        loss, just "is it close enough to see".
        """
        if not self.message_enabled(message_type):
            return distance_m <= self.perception_range_m()

        key = (message_type, sender_id, receiver_id)
        state = self._delivery_state.get(key)
        interval = 1.0 / self.config.message_rate_hz
        last_attempt = state["last_attempt"] if state else None

        if last_attempt is None or (now - last_attempt) >= interval:
            age = 0.0 if last_attempt is None else (now - last_attempt)
            delivered, _reason = self.deliver(message_type, distance_m,
                                              nominal_range_m,
                                              message_age_s=age)
            state = {
                "last_attempt": now,
                "last_delivery": (now if delivered
                                  else (state or {}).get("last_delivery")),
            }
            self._delivery_state[key] = state

        # Bound the table. Keys are (type, sender, receiver) and vehicle
        # ids are monotonic, so a long soak with repeated emergency
        # missions accumulates entries for vehicles that left the
        # simulation long ago. Pruning on a size trigger keeps the common
        # path free of a per-call time check.
        if len(self._delivery_state) > self.MAX_DELIVERY_STATE:
            self.forget(before_time=now - self.STALE_DELIVERY_STATE_S)

        if state is None:
            return False
        last_delivery = state.get("last_delivery")
        if last_delivery is None:
            return False
        return (now - last_delivery) <= self.config.message_hold_s

    def forget(self, before_time=None):
        """
        Drop delivery state. Called when the simulation is cleared, and
        usable to bound memory on a long run.
        """
        if before_time is None:
            self._delivery_state.clear()
            return
        self._delivery_state = {
            key: state for key, state in self._delivery_state.items()
            if state.get("last_attempt", 0.0) >= before_time}

    def latency_s(self):
        """One-way latency for this transmission, including jitter."""
        latency = self.config.latency_ms
        if self.config.latency_jitter_ms:
            latency += self._rng.gauss(0.0, self.config.latency_jitter_ms)
        return max(0.0, latency) / 1000.0

    # ── reporting ───────────────────────────────────────────────────────

    def statistics(self):
        pdr = (self.delivered / self.offered) if self.offered else None
        return {
            "offered":          self.offered,
            "delivered":        self.delivered,
            "pdr":              round(pdr, 4) if pdr is not None else None,
            "dropped_range":    self.dropped_range,
            "dropped_loss":     self.dropped_loss,
            "dropped_stale":    self.dropped_stale,
            "dropped_disabled": self.dropped_disabled,
        }

    def describe(self):
        return {
            "config":     self.config.to_dict(),
            "statistics": self.statistics(),
            "awareness": {
                "v2x_enabled":        self.config.enabled,
                "perception_range_m": round(self.perception_range_m(), 2),
            },
            "modelling_notes": [
                "This is a single-process synchronous engine. `latency_ms` "
                "is used for message ageing and is reported; it is not a "
                "scheduling delay, because there is no message queue to "
                "delay against.",
                "Packet loss is independent per delivery opportunity. Real "
                "loss is bursty and correlated between nearby receivers.",
                "With V2X disabled, behaviour falls back to a perception "
                f"range of {DEFAULT_PERCEPTION_RANGE_M} m (clear), which is "
                "an assumption, not a measurement — it is the number that "
                "decides how much V2X appears to be worth.",
            ],
        }

    def __repr__(self):
        state = "ideal" if self.config.is_ideal else "configured"
        return f"V2XChannel({state}, enabled={self.config.enabled})"
