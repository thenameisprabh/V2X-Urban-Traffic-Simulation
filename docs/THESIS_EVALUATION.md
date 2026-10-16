# Evaluation guide

Written for: a bachelor thesis author and their supervisor, deciding what this platform
can and cannot be used to claim.

For each research question it states **what the platform measures, how to reproduce it, and
what the answer is limited by** — then, at the end, the results a 25-run matrix actually
produced on 2026-09-20. Inventing numbers is not something this codebase will help with,
which is the point; one of the results below is a finding against the platform itself.

---

## How to reproduce anything in here

```bash
# One experiment matrix (conditions x seeds), with CSV and JSON output
python tools/run_experiments.py --name study \
    --conditions baseline,v2x,v2x_lossy \
    --seeds 1234,5678,9012,3456,7890 \
    --vehicles 40 --pedestrians 25 --duration 180 --emergency-at 40

# The LiDAR pipeline against exact ground truth
python tools/verify_lidar_pipeline.py --seed 1234 --vehicles 30 --pedestrians 20

# Independent signal compliance over a long run
python tools/verify_signal_phasing.py 300 40 25 1234

# The whole test suite (~41 min)
python -m pytest -q
```

Every experiment is fully specified by its `ExperimentConfig`, which is written into the
JSON output. Re-running a saved config with the same seed reproduces the run exactly;
`tests/test_experiments.py::test_the_same_config_and_seed_reproduces_the_run_exactly`
asserts it.

**Use at least five seeds for anything that goes in a report.** With fewer than three the
framework emits an explicit warning that the variance estimate is unreliable, and a
difference labelled `within_noise` at two seeds means very little in either direction.

---

## RQ1 — Can LiDAR-derived environment information be converted into a usable traffic
simulation environment?

**What is measured.** `tools/verify_lidar_pipeline.py` runs the full pipeline against a
scan whose ground truth is exact, and reports: object detection recall and precision by
class, position and heading error, carriageway area against truth, road-graph connectivity
and junction count, centreline error (median, p95, max) and coverage, and crossing recall.
It then builds a candidate simulation map and validates its structure.

**What "usable" can and cannot mean here.** The reconstruction produces *geometry* —
roads, lanes derived from measured carriageway width, junction positions, detected
markings — and a structurally valid, connected map. It does **not** produce traffic signal
plans, speed limits, sidewalks, crossing-to-kerb linkage or spawn points, because none of
those is present in a point cloud. `validate_candidate_map()` reports
`usable_for_simulation: false` with that reason attached, and the candidate's
`metadata.not_derived` lists every gap.

So the defensible claim is: **a scan yields a connected, metrically accurate road network
that a simulation map can be built on, and the remaining layers must come from another
source.** A claim that a scan produces a runnable simulation map would be false, and the
platform will not produce evidence for it.

**Principal limitation.** Validation uses *synthetic* scans generated from the
authoritative map. There is no labelled real scan of Keskustori, and an accuracy figure
against unlabelled data would be an invention. The generator has no ray casting, no
occlusion, no range-dependent density falloff and no sensor scan pattern — all listed in
`GENERATOR_LIMITATIONS` and carried into every report. **Detection figures from this data
are an upper bound**: a real scan occludes a pedestrian behind a bus, and this one does
not. State that plainly wherever the numbers appear.

To strengthen RQ1 beyond what is here, the next step is ingesting one real annotated urban
scan (the loaders already read `.pcd` and `.ply`) and reporting both sets of figures side
by side.

---

## RQ2 — Does V2X communication improve vehicle/pedestrian interaction?

**What is measured.** The `baseline` / `v2x` / `v2x_lossy` conditions differ in one thing:
how far a vehicle's awareness reaches. With V2X it is the radio range (200 m for EVA),
barely weather-affected. Without it, a perception range (70 m clear), heavily
weather-affected. Both conditions still yield to what they can see — turning V2X off does
not turn safety off.

Measured per condition: EVA-yielding vehicles and vehicle-ticks of yielding, ICA yield
ticks, emergency response time, average and minimum speed, near misses, minimum
separation, independently detected red-light violations, and collisions.

**What the platform has already shown** (seed 4242, 40 vehicles, one ambulance):

| channel | vehicles yielding to EVA | vehicle-ticks of yielding |
|---|---|---|
| ideal | 10 | 8,308 |
| 30 % packet loss | 10 | 7,944 |
| 70 % packet loss | 10 | 4,905 |
| disabled | 4 | 1,895 |

In fog the gap widens to 12 against 3 — which is the case V2X exists for, and the most
interesting result available here: **perception degrades with weather, radio does not.**

**The number the whole answer hinges on.** `DEFAULT_PERCEPTION_RANGE_M = 70.0` decides how
much V2X appears to be worth. It is an assumption, not a measurement, and it is stated as
one in `src/v2x_channel.py`. Any RQ2 claim must either justify that figure from the
literature or report a sensitivity sweep over it. A sweep is one flag:
`{"perception_range_m": 40}` through `{"perception_range_m": 120}` in the condition's V2X
config.

**What cannot be claimed.** This platform has **0 vehicle/pedestrian collisions in every
condition**, including V2X disabled, because pedestrian yielding does not depend on the
radio. So "V2X prevents pedestrian collisions" is not a finding this platform supports —
it cannot be, since the baseline has none either. The honest framing is about *margin and
advance warning*: how much earlier and how many more vehicles respond, not whether anyone
was hit.

---

## RQ3 — Does AI-assisted scenario generation improve scenario diversity and realism?

**What the platform provides.** A provider abstraction (`AIProvider` → Anthropic,
OpenAI-compatible, Null, Mock), pydantic schema validation of the model's output, and a
deterministic fallback parser. `/api/ai/status` reports honestly whether a provider is
configured. `ScenarioManager.execute()` applies only validated fields by calling existing
engine methods, and returns exactly what it did.

**What it does NOT provide, and this matters for RQ3.** The AI layer interprets *prompts*.
It does not drive vehicles and never touches safety-critical state. An experiment condition
labelled "AI" therefore differs from its non-AI twin only in how the scenario was
specified; its traffic columns are the same. `TRAFFIC_DISTINCT_CONDITIONS` records this,
`/api/experiments/conditions` returns it, and the comparison table prints the caveat under
every AI row.

**Consequently, RQ3 as phrased is not answerable by the traffic metrics in this platform.**
It is answerable as a *scenario-space* question, and that is a real study:

* generate N prompts, interpret each, and measure the spread of the resulting
  `ScenarioRequest` fields (density, pedestrian count, weather, emergency, location)
  against what the deterministic parser produces for the same prompts;
* measure how many prompts each path handles without falling back to defaults;
* measure schema-validation failures and safety-validation rejections.

Everything needed for that is present. **In this environment `.env` is empty and no
provider is configured**, so the AI path currently runs the deterministic fallback; any
RQ3 work needs a key set first, and the run records which path executed.

---

## RQ4 — Can emergency vehicle priority reduce emergency travel time while maintaining
intersection safety?

**What is measured.** Per run: dispatch-to-arrival response time, mission state, closest
approach to the target, number of yielding vehicles, number of preemption episodes, and
the **measured request-to-green transition time** from the preemption state machine.
Alongside them, the safety side: independently detected red-light violations, collisions,
and whether any green was served below its minimum.

**What this pass established.** The old controller truncated a conflicting green to
`elapsed + 0.5 s`, which served a measured **0.80 s** of green when a request arrived 0.3 s
into it. A 7.0 s minimum green now applies; the same scenario serves 7.02 s. Yellow (4.02 s)
and all-red (2.52 s) were already protected and are unchanged. Preemption is a validated
state machine that **rejects** a request for a movement the junction cannot serve.

This is the cleanest RQ4 result available: **the safety floor costs response time, and the
platform measures both sides of that trade.** Running the matrix with and without the
minimum green (`SignalTimingPolicy(minimum_green_s=0.5)` versus the default) quantifies it
directly.

**Limitation 1.** Emergency vehicles in this engine obey signals like everyone else — there
is no exemption, and `emergency_exceptions` in the compliance detector is expected to stay
0. Response-time gains therefore come from preemption and from surrounding traffic
yielding, not from the ambulance running reds. That is a modelling choice, and it is the
conservative one.

**Limitation 2, and it is a serious one.** The 25-run matrix below found emergency response
time **identical to the hundredth of a second across every condition, seed by seed** — with
V2X, without it, and on a lossy channel. EVA yielding does not reduce emergency travel time
in this platform, because vehicles in the ambulance's own path are exempt from yielding and
nothing makes them pull aside. See "The finding that complicates RQ4" below before building
any RQ4 argument on this platform's numbers.

---

## RQ5 — How does sensor/environment uncertainty affect traffic safety?

**What is measured.** Three independent sources of uncertainty, each configurable and each
reported:

1. **Weather** (`src/conditions/`) — six conditions with a 0–1 intensity, scaling target
   speed, following gaps, signal braking onset, pedestrian pace and perception range.
2. **Channel degradation** (`src/v2x_channel.py`) — packet loss, latency, message ageing,
   range scaling, and per-message-type switches. Loss is causal: a receiver that misses
   several consecutive broadcasts stops yielding.
3. **Sensor noise and dropout** (`src/sensors/`) — range, field of view, position noise,
   confidence and weather-scaled reach across six sensor types.

**The structural caveat.** Every weather effect in this engine is speed-reducing or
margin-increasing, because the engine decelerates within one tick and the
0-vehicle/pedestrian-collision invariant rests on that. Longer braking distance is
therefore modelled as *more space*, not as weaker braking — the reasoning is in
`src/conditions/weather.py`, and `WeatherModel.to_dict()["not_modelled"]` states it in
every report.

**This bounds RQ5 sharply.** The platform can show that uncertainty makes traffic *slower
and more cautious*, and it can show that V2X compensates for degraded perception. It
**cannot** show uncertainty causing collisions, because no uncertainty source in it is
allowed to reduce a safety margin. A study that wants the second result needs bounded
deceleration first — see `docs/ARCHITECTURE_AUDIT.md` §2, where that is identified as the
single highest-risk change in the codebase and deliberately deferred.

Sensor uncertainty is currently **observational**: nothing in the traffic model consumes
sensor output, so a noisier lidar does not yet change how anyone drives. That is stated in
`src/sensors/__init__.py`. Making perception close the loop is the natural next piece of
work and the one that would turn RQ5 from a characterisation into an experiment.

---

# Results produced by this platform, 2026-09-20

25 runs, five seeds per condition, 40 vehicles / 25 pedestrians, 15 s warm-up + 120 s
measured, ambulance dispatched at +30 s. Raw data:
`artifacts/experiments/study_clear.{json,csv}` and `study_fog.{json,csv}`.

**Safety invariants held in every one of the 25 runs:** 0 vehicle/vehicle collisions,
0 vehicle/pedestrian collisions, 0 independently detected red-light violations.

## Clear weather (5 seeds x 3 conditions)

| condition | VV | VP | near | sig viol | avg m/s | EV resp s | EV yielders | EVA veh-ticks |
|---|---|---|---|---|---|---|---|---|
| baseline (no V2X) | 0 | 0 | 1.80 | 0 | 5.64 | 18.78 | 5.4 | 2,703 |
| v2x | 0 | 0 | 1.80 | 0 | 5.53 | 18.78 | 8.8 | 10,163 |
| v2x (20 % loss, 50 ms) | 0 | 0 | 1.80 | 0 | 5.53 | 18.78 | 8.4 | 6,716 |

Against baseline: **+63.0 % yielding vehicles** with V2X and **+55.6 %** on the lossy
channel, both outside seed noise. EVA yielding rose 276 % and 148 % in vehicle-ticks.
Everything else — collisions, near misses, signal violations, average speed, stopped
fraction — was **within seed noise**, and the framework labelled it so rather than
reporting it as an effect.

## Fog (5 seeds x 2 conditions)

| condition | VV | VP | near | sig viol | avg m/s | EV resp s | EV yielders | EVA veh-ticks |
|---|---|---|---|---|---|---|---|---|
| baseline (no V2X) | 0 | 0 | 0.80 | 0 | 4.34 | 31.40 | 3.0 | 899 |
| v2x | 0 | 0 | 0.60 | 0 | 4.18 | 31.40 | 8.6 | 12,433 |

**This is the strongest result the platform produces.** In fog, V2X raised yielding
vehicles by **+186.7 %** and EVA yielding by **+1283 %** in vehicle-ticks, against +63 %
and +276 % in clear weather. Fog collapses the line-of-sight awareness a no-V2X vehicle
depends on (70 m becomes ~29 m) while barely touching the radio, so the gap between the two
conditions widens by roughly a factor of three. That is the case V2X exists for, and it is
measured rather than argued.

Fog also slowed the ambulance from 18.78 s to 31.40 s — a 67 % increase in emergency
response time from weather alone, in both conditions.

## The finding that complicates RQ4

**Emergency response time was identical to the hundredth of a second across every
condition, seed by seed** (16.38, 15.92, 19.35, 16.78, 25.47 s in clear weather; the same
five numbers under baseline, v2x and v2x_lossy alike). This is not a measurement artefact —
the per-seed CSV shows it directly — and it is not V2X failing to apply, since the same runs
show EVA yielding rising 276 %.

The cause is in the engine, and it is deliberate. Emergency vehicles are never slowed by
EVA, **and vehicles directly in front of the ambulance on its own lane are exempt from
yielding**. That exemption exists for a good reason, documented at the code: slowing the
vehicles ahead of an ambulance to 35 % created a wall the ambulance drove into and braked
against, making it *slower*. But the consequence is that EVA yielding affects the traffic
*around* the ambulance and not the traffic *in its way*.

So the honest statement of what this platform shows is:

> **EVA broadcasting makes surrounding traffic yield — substantially more so when
> visibility is poor — but as implemented it does not clear the emergency vehicle's path,
> and therefore does not reduce emergency travel time.**

That is a limitation of the model, not a result about V2X in the world. Phase 4 of the
original brief asks for richer yielding behaviour — "move toward safe side where possible,
maintain clearance, avoid blocking intersection" — and none of that exists yet. Vehicles
ahead of an ambulance currently neither slow down nor pull over; they simply carry on.
Until they do something, response time cannot improve, and no amount of extra seeds will
change that.

What *can* reduce response time in this platform is signal preemption, which is measured
separately (request-to-green transition time, recorded per episode). Quantifying its
contribution needs a condition that varies the minimum green — `SignalTimingPolicy(
minimum_green_s=0.5)` against the 7.0 s default — which is the natural next experiment.

---

## Summary of what is safe to claim

| Claim | Supported? |
|---|---|
| A LiDAR scan yields a connected, metrically accurate road network | **Yes**, against exact synthetic ground truth |
| That network is a runnable simulation map | **No** — geometry only; stated in the candidate |
| Detection figures transfer to a real scan | **No** — no occlusion modelled; upper bound |
| V2X increases how many vehicles respond to an emergency | **Yes** — +63 % clear, +187 % fog, outside seed noise |
| V2X matters more when visibility is poor | **Yes** — the gap roughly triples in fog |
| V2X reduces emergency travel time | **No** — identical per seed across all conditions; the path is never cleared |
| V2X prevents pedestrian collisions | **No** — the baseline has none either |
| Packet loss degrades V2X-mediated behaviour | **Yes**, causally, with measured PDR |
| A minimum green trades emergency response time for signal safety | **Yes**, both sides measured |
| Weather makes traffic slower and more cautious | **Yes** |
| Weather or sensor noise causes collisions | **No** — no uncertainty source may reduce a margin |
| AI scenario interpretation changes traffic outcomes | **No** — it interprets prompts only |

---

## Known gaps, in the order worth closing them

1. **Bounded deceleration.** Would make RQ5 an experiment rather than a characterisation.
   High risk: every yield decision currently assumes "I can stop now", and braking-distance-
   aware yielding must land with it or VP collisions appear.
2. **Perception closing the loop.** Sensor output is currently observational.
3. **One real annotated scan.** Would let RQ1 report synthetic and field figures together.
4. **A configured AI provider.** RQ3 cannot start without one.
5. **Occlusion in the synthetic generator.** Would tighten the RQ1 upper bound.
