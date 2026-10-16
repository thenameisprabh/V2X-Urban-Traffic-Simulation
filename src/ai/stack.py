"""
AIStack: perception + AI runtime + executor, stepped once per engine tick.

    engine.update(dt)
      ... deterministic simulation (unchanged) ...
      engine.v2x_bus.step(engine)          tick-driven V2X (always on)
      engine.ai_stack.step(engine)         optional:
          perception.step(engine)          simulated LiDAR -> tracks
          runtime.step(engine, ...)        context -> policy -> validator
                                           -> executor (bounded registries)

The deterministic engine consults the executor's registries on the NEXT
tick (speed advisories in its min() of factors, priority requests in its
preemption pass, route preferences in _select_outgoing_lane). Every one
of those hooks is inert when the registries are empty, so an engine
without an AI stack -- or with the stack in "off" mode -- behaves exactly
as before.
"""

from src.perception import KESKUSTORI_RSU_POSITION, PerceptionSystem

from .executor import EngineExecutor
from .provider import get_provider
from .runtime import AIRuntime


class AIStack:

    def __init__(self, engine, seed=0, provider="auto", mode="sync",
                 cadence_hz=2.0, timeout_s=2.0, replay=None, enabled=True,
                 force_fallback=False, evaluate_perception=False,
                 apply_actions=True, max_llm_requests=None, llm_gate=None):
        if provider == "auto":
            provider = get_provider()
        self.perception = PerceptionSystem(seed=seed,
                                           road_network=engine.road_network,
                                           evaluate=evaluate_perception)
        self.executor = EngineExecutor() if apply_actions else None
        self.runtime = AIRuntime(engine.road_network, provider=provider,
                                 mode=mode, cadence_hz=cadence_hz,
                                 timeout_s=timeout_s, replay=replay,
                                 enabled=enabled, force_fallback=force_fallback,
                                 executor=self.executor,
                                 max_llm_requests=max_llm_requests,
                                 llm_gate=llm_gate)
        engine.v2x_bus.add_fixed_receiver("rsu_keskustori",
                                          KESKUSTORI_RSU_POSITION)
        self.last_records = []

    def step(self, engine):
        self.perception.step(engine)
        self.last_records = self.runtime.step(engine, self.perception,
                                              engine.v2x_bus)
        return self.last_records

    def reset(self, engine):
        self.perception.reset()
        if self.executor is not None:
            self.executor.clear(engine)
        self.runtime.ledger.clear()
        self.runtime.reset_clock()

    def status(self):
        return {"ai": self.runtime.status(),
                "perception": self.perception.status(),
                "executor": (self.executor.stats if self.executor else None)}
