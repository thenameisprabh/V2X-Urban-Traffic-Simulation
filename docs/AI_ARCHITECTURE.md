# The AI layer — architecture, evidence and limits

Written for: engineers and a thesis supervisor who know this codebase and
the 2026-09-27 pass, deciding what the new AI layer is, what it does to the
simulation, and what to believe about it.

Every number names the tool and artifact that produced it (reproduction:
`docs/AI_ACCEPTANCE.md`). Evidence: `artifacts/ai_pass_2026_09_28/`.
Pre-change copies: `attic/pre_ai_2026_09_28/`.

## 0. What is true right now, in one paragraph

The simulation now has a tick-driven **simulated** LiDAR whose point clouds
are really processed (detection, tracking, map association, prediction),
tick-driven V2X messages, a compact AI context fusing both, a decision
policy, a deterministic safety validator, and three bounded engine hooks
through which validated decisions act. **A real hosted model has been run
through the whole chain (§12, 2026-10-06):** OpenRouter /
`nvidia/nemotron-3-ultra-550b-a55b:free` produced decision `AI-00062`, which
was parsed, schema-valid, safety-ACCEPTED, executed and recorded in the
ledger, in a controlled synchronous run. **In the live asynchronous server
that model answers in 12–95 s, longer than every freshness limit (1 / 2 / 5
s), so its answers are rejected as stale and the deterministic fallback
decides.** Every A/B and causal result in §6–§8 is from the FALLBACK
policy, and every record, endpoint and panel names the source of each
decision. The deterministic engine and V2X controller remain the real-time
controller; the model is an asynchronous advisory layer (§13). With the AI layer
attached but not acting, the engine is tick-for-tick identical to the
pre-change engine on six seeds × 300 s.

## 1. Architecture

```
 engine.update(dt)        (unchanged deterministic simulation + safety)
   │  three hooks, inert while their registries are empty:
   │   • AI speed factor inside  other_factors = min(...)   (can only slow)
   │   • AI priority request  → IntersectionManager.set_emergency_active
   │   • AI route preference  → _select_outgoing_lane, among _legal_movements
   ▼
 engine.v2x_bus.step()    BSM EVA SPaT MAP PVM ICA from engine state, own V2XChannel copy
   ▼
 engine.ai_stack.step()   (optional)
   ├─ PerceptionSystem    simulated LiDAR → points → detector → tracker → map association
   └─ AIRuntime           per scope (Keskustori junction, each ambulance, each routing decision)
        ContextBuilder     perception tracks + received V2X + map (+ own state for an ego)
        Predictor          deterministic kinematics, 0.5/1/2/3/5 s, conflicts, queues
        policy             replay log │ live/local model │ deterministic FALLBACK
        AIDecisionValidator  ACCEPTED / MODIFIED / REJECTED per item, against live state
        EngineExecutor     writes the bounded, expiring registries the hooks read
        AILedger           AI_PERCEPTION → AI_PREDICTION → AI_DECISION → SAFETY_VALIDATION
                           → ACTION_APPLIED → ACTION_RESULT   (simulation time)
```

Order within a tick: the engine moves; the bus transmits; perception
sweeps; the runtime decides; the executor writes registries; the engine
applies them on the **next** tick. The AI can therefore never act inside
the tick whose state it reasoned about — a one-tick latency by design.

Files added: `src/perception/{lidar_sensor,detector,tracker,association,
evaluation,perception_frame,system}.py`, `src/v2x_bus.py`,
`src/ai/{predictor,context_builder,decision_schema,fallback_policy,
llm_policy,runtime,executor,ledger,stack}.py`, `src/safety/ai_validator.py`,
`static/js/ai-panel.js`, `static/js/rendering/layers/ai-perception-renderer.js`,
`tools/{perception_eval,ai_identity_ab,ai_ab,ai_scenarios}.py`.
Files modified: `src/simulation_engine.py`, `server.py`, `src/ai/provider.py`,
`src/safety/ai_validator.py` (new), `static/index.html`,
`static/js/rendering/core/rendering-bootstrap.js`,
`static/js/rendering/layers/vehicle-overlay-renderer.js`, `tests/test_metrics.py`
(one test replaced, §9).

## 2. What must never happen, and why it cannot

| property | mechanism |
|---|---|
| AI raises a speed | the advisory is one more term in the engine's `min()` of non-vehicle factors; `min` cannot exceed any other term |
| AI stops a vehicle outright / permanent stall | validator floors the factor at 0.10 of free speed (a 0 would also remove the vehicle from deadlock arbitration); advisories expire (≤ 4 s); a per-vehicle hold budget (8 s per 20 s) rejects repeated holds |
| AI runs a red / overrides pedestrian or collision rules | those factors and the hard stop-line enforcement are untouched and still bind through the same `min()` |
| AI sets a signal | priority goes through the controller's own per-tick request flag; its REQUEST→VALIDATE→TRANSITION machine, minimum green, yellow and all-red apply; never overrides another approach's request; honours the engine's own yield-back rule |
| AI invents a route | preference only among `_legal_movements` (extracted verbatim from `_select_outgoing_lane`; identity proven for every junction × lane); locked once, 75–120 m out, beyond every predictive reach; part of `_predicted_turn_path`'s cache key; ignored if no longer legal on arrival |
| AI moves / spawns / disables anything | no such action exists in the schema; unknown fields are rejected |
| a hallucinated justification | every action must cite evidence ids that exist in its context |
| a slowdown credited to the AI that it did not cause | `ACTION_APPLIED` is written only on a tick where the commanded speed WITH the AI factor was lower than WITHOUT it (both recorded); otherwise the result says "never binding" |

## 3. Simulated LiDAR and perception

**Sensor** (`lidar_sensor.py`). Rays cast from the mount against vehicles
(oriented boxes, engine footprints × stated heights), pedestrians
(cylinders), building facades (`static/data/static/buildings.json`,
scenery — not part of the road map) and the ground plane. Nearest surface
per ray ⇒ real occlusion; roof hits; Gaussian range noise (σ 3 cm);
dropout (1 %); weather scales reach by `perception_range_factor` and adds
dropout. Default: a 32-channel, 0.5° roadside unit on a 4.5 m pole at the
Keskustori corner, 60 m reach, 10 Hz; each ambulance gets a roof unit.
Own numpy generator: never touches the engine's `random`.
**Not modelled:** beam divergence, multi-return, motion distortion,
retro-reflection, rain back-scatter; heights and intensity are stated
assumptions.

**Detector** (`detector.py`) sees only the point cloud (plus the ray
indices a real sensor reports). Fixed sensors learn a per-ray static
background and pass only nearer returns; otherwise RANSAC ground. Xy
Euclidean clustering (compiled; label-identical to the offline pipeline's
implementation), a roof-strip merge (one object cut into strips by channel
spacing; merged only if heights, azimuth overlap, radial gap vs the
expected channel spacing, and the engine's body-length prior all agree),
oriented footprint, **partial-view** classification (one viewpoint sees one
or two faces, so the offline full-footprint classifier would reject real
cars), one-face vehicle completion. Intensity is deliberately not used.

**Tracker** (`tracker.py`): constant-velocity Kalman filter, Mahalanobis
gate, Hungarian assignment with a class-mismatch penalty, tentative →
confirmed (3 hits) → deleted (5 misses), confidence-weighted class vote.
**Association** (`association.py`): lane (heading-gated), stop-line
distance, approach group, junction box, crossing and direction, queues.

**Measured** (`tools/perception_eval.py`, 70 v / 40 p, six seeds × 60 s,
before background subtraction, `phase2a_perception_6seeds.json`):

| sensor | recall (≥1 / ≥5 / ≥10 pts) | class recall ≥10 | precision | class precision |
|---|---|---|---|---|
| Keskustori RSU | 95.1 / 99.4 / 99.4 % | 98.9 % | 100 % | 97.9 % |
| ambulance roof | 89.9 / 98.8 / 98.8 % | 97.2 % | 99.2 % | 93.7 % |

Background subtraction (seed 7, 60 s): detect 21.4 → 5.8 ms/sweep; recall
≥10 pts 98.9 → 98.1 %, class recall 98.6 → 96.7 %, class precision 99.0 →
98.0 %. It is on by default; the loss is stated, and perception feeds only
advisory AI.

Tracking (seed 7): 1.5 ID switches per 100 updates, purity 1.00, velocity
error median 0.46 m/s (vehicles) / 0.06 m/s (pedestrians).

**Misclassification that mattered:** 44–89 vehicle fragments per minute per
seed are classified PEDESTRIAN (confusion `vehicle->PEDESTRIAN`). See §6.

## 4. V2X, now produced by the simulation

`src/v2x_bus.py` generates BSM (position, lane, speed, heading, measured
acceleration, type, emergency state, turn signal from the vehicle's own
route), EVA (+ mission route, priority state, intended junction), SPaT
(both groups, time to change, preemption state), MAP (1 Hz), PVM, ICA —
at 10 Hz in simulation time, whether or not anything polls. Delivery goes
through a `V2XChannel` built from the engine's own `ChannelConfig` (range,
loss, latency, age) with its **own** random stream, so the bus can never
change what the engine does (asserted under a lossy channel). EVA
messages also carry which receivers the engine's own channel considers
aware. `get_state()` now reads the bus; message metrics count
transmissions, no longer polls.

**Found while doing this:** the engine acts on ICA conflicts within 100 m
(`ICA_CONFLICT_RANGE_M`) while the ICA radio range constant is 60 m; the
old `get_state()` never range-checked ICA, which hid it. The bus uses the
range the engine acts on and says so.

## 5. The decision layer

**Context** (`context_builder.py`, `schema keskustori.ai_context.v1`): only
what the scope could know — its LiDAR tracks, V2X actually delivered to its
inbox, the public map, and (for a vehicle) its own state. Vehicle tracks
fuse with BSM/EVA senders, pedestrian tracks with PVM senders
(extrapolated to frame time, optimal assignment inside a gate); LiDAR-only
and V2X-only objects are kept and labelled; LiDAR/V2X speed disagreement is
flagged. ~15 KB of JSON (~4k tokens), 4.8 ms to build. Hashed
(`context_hash`) over every field, for replay.

**Prediction** (`src/ai/predictor.py`) — deterministic kinematics, reported
as such: lane-following for vehicles on a known lane, crossing path for
pedestrians on a crossing, constant velocity otherwise; uncertainty from
the track's own covariance; confidence = P(within 2 m) under that
Gaussian. Choice of acceleration model **measured** on identical tracks
(RSU, seeds 7 / 1234 / 42, 40 s): extrapolating tracked acceleration over
the horizon gave lane-following p95 errors of 96 / 122 m at 5 s; clamping
it to the engine's limits, applying acceleration for 1 s and braking for
the whole horizon gives medians 1.4–1.5 m (1 s), 3.7–4.5 m (3 s),
6.0–8.4 m (5 s), p95 19–30 m at 3 s. The remaining tail is a stated limit:
the model does not know about red lights, so it predicts vehicles through
their stop line.

**Policies.** `LLMPolicy` (Anthropic structured outputs or any
OpenAI-compatible server; fixed system prompt; schema sanitised of the
keywords structured outputs reject, full constraints re-checked locally)
and `FallbackPolicy` — **deterministic rules, not an AI**, same context in,
same schema out:

| rule | use case | what it does |
|---|---|---|
| R1 | pedestrian caution | predicted vehicle–pedestrian conflict ≤ 4 s, p ≥ 0.3: the speed from which a 2 m/s² stop reaches short of the conflict |
| R2 | SPaT | approach red (or yellow it cannot clear) on arrival: a comfortable stop-approach speed |
| R3 | emergency | EVA ambulance heading for the junction, its approach not green: signal priority; ease cross traffic; never slow vehicles ahead of it in its lane |
| R5 | congestion routing | planned outgoing lane has ≥ 4 stopped BSM senders downstream and an alternative ≥ 3 fewer: prefer the alternative (one decision per vehicle per junction) |
| R4 | V2X hazard fusion | informational: sensor disagreement, heard-but-not-seen (occluded), emergency approach, growing queue |

**Runtime.** 2 Hz cadence in simulation time plus event triggers (new EVA,
new ICA). Sync mode for evaluation; async (worker thread, never blocks the
loop; late answers validated against the state at arrival) for the live
server with a model; replay mode keyed by (scope, context_hash). Timeout,
provider error, refusal, malformed output ⇒ counted, fallback, simulation
continues. Staleness per kind: speed 1 s, priority 2 s, route 5 s.

## 6. Findings this pass produced

1. **The first pedestrian-caution rule was almost entirely wrong.** On the
   live server R1 slowed vehicle_0004 4.8 → 1.3 m/s for a "pedestrian" at
   0.97 m while `ACTION_RESULT` measured the nearest real pedestrian at
   20.4 m. Cause: vehicle fragments classified as pedestrians — a car
   braking for itself. Over two seeds × 120 s: **32 of 33 applied R1
   actions were phantoms** (no real pedestrian within 10 m). Fix: a
   LiDAR-only pedestrian inside a known vehicle footprint (two bodies
   cannot overlap) is suppressed and listed in the context. After: 1
   applied, 0 phantoms. (`r1_phantom_pedestrian_fix.txt`)
2. **Turn-arc pose speed ≈ 2.3× nominal is real** (open item 6). LiDAR
   tracking measures the world pose of turning vehicles moving 2.28–2.32×
   their engine speed (≈500 samples per sensor), 1.00× on straights. Not
   fixed here; recorded.
3. **ICA range inconsistency** (§4).
4. **Latent live-path bug:** the scenario interpreter sent schema keywords
   Anthropic structured outputs reject; it had never run with a credential.
   Fixed for both callers by sanitising the sent schema.

## 7. Engine identity (the AI changes nothing unless it acts)

`tools/ai_identity_ab.py`, 70 v / 40 p, 300 s, ambulance at 10 s: the
pre-change engine, the patched engine, and the patched engine with the full
AI stack in dry run are **identical on every tick for all six seeds**, with
0 collisions, 0 red-light violations, 0 under-yields, ~700 AI cycles and
~3 400 LiDAR sweeps per seed, 0 errors. (`identity_300s_<seed>.json`)

## 8. Behaviour with the AI acting — A/B and causal traces

Everything here is the **deterministic FALLBACK policy**; no model was run.

### 8.1 Six-seed A/B (`tools/ai_ab.py`, `ab2_*_300s_<seed>.json`, summary `ab2_summary_300s.txt`)

70 v / 40 p, 300 s, ambulance to Keskustori at t = 10 s, seeds 7 1234 2024
42 99 5. Same-seed runs diverge once any speed differs, so read totals and
means; per-seed pairs are different traffic, not paired observations.

| metric (six seeds) | no AI | fallback AI | reading |
|---|---|---|---|
| collisions v-v / v-p, red-light violations, pedestrian under-yields | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | safety unchanged |
| ambulance dispatch → arrival, mean | 22.7 s | **20.7 s** | faster on 5 seeds; the 6th had no priority action and is identical |
| ambulance arrival → clear, mean | 14.5 s | **12.2 s** | better |
| ambulance longest stall | 0 on every seed | 4.67 s on seed 1234 | **one new stall** |
| ambulance unnecessary stops | 0 | 0 | unchanged |
| hard over-yields, total | 1 110 | **1 538 (+39 %)** | **regression** (seed 42: 131 → 582) |
| soft over-yields, total | 46 716 | 47 556 (+1.8 %) | slightly worse |
| mean vehicle speed | 4.36 m/s | 4.34 m/s | −0.5 % |
| stopped vehicle-seconds | 29 366 | 29 827 | +1.6 % |
| ticks braking > 6 m/s² | 21 279 | 20 869 | −1.9 %, inside seed noise |
| congestion routing | — | 119 decisions, **0** ever saw a queued outgoing lane | inert (below) |
| AI errors | — | 0 on every seed | |
| AI decisions / items accepted-modified-rejected | — | 4 119 cycles / 1 636-4-2, 0 stale | |

Tick cost on this (loaded) machine: +5–8 ms/tick in these parallel runs;
live server back to back, same machine: 46.2 Hz without the AI stack,
42.2 Hz with it. Neither reached 60 Hz because the machine was busy
(earlier passes measured ~104 Hz idle for the engine alone); an idle
figure is still owed.

**Why routing never fired.** A vehicle decides 75–120 m before the
junction; BSM range is 80 m, so it cannot hear vehicles queued beyond the
junction. As designed, UC1 cannot work on this geometry. It was not tuned
to fire. The fix is a different information source (an RSU queue
broadcast), listed in §10.

**What causes the hard over-yield rise** (`tools/ai_ablation.py`,
`ablation_*.json`). Fallback with one action type stripped, seeds 42 and 1234:

| variant | hard over-yields s42 / s1234 | ambulance s1234 |
|---|---|---|
| no AI | 131 / 60 | arrival 18.27 s, stall 0 |
| speed advisories only | **131 / 60** (= no AI) | = no AI |
| priority requests only | **582 / 100** (= full fallback) | arrival 16.87 s, stall 4.67 s (one necessary stop) |

The rise, and the one new ambulance stall, are caused entirely by the AI
signal-priority requests; speed advisories change essentially nothing.
Earlier preemption reshuffles signal phases and the traffic that follows
diverges; per seed the effect ranges from −171 (seed 99) to +451 (seed 42).
Six seeds cannot separate a systematic mechanism from that divergence.

**Stress with the AI acting** (120 v / 60 p, 180 s, seeds 1234 and 7,
`stress_summary_120_60.txt`): 0 collisions, 0 red-light violations, 0
under-yields, 0 AI errors in both conditions; longest stall 28.5 s in both;
ambulance arrival 17.7 → 16.4 s (s1234), 21.65 → 21.65 s (s7); hard
over-yields 200 → 505 and 174 → 276; ambulance longest stall 0 → 4.05 s
and 1.2 → 2.63 s.

### 8.2 Causal traces (`tools/ai_scenarios.py`, `causal_traces_v2.json`)

At the end of the tick in which the executor writes an AI item, the whole
simulation is deep-copied into two twins; WITH keeps that one item, WITHOUT
drops it, neither runs the AI afterwards, both share the random stream.
Every difference is caused by that item. First occurrence of each kind,
seeds 7…5, 300 s:

**Trace 1 — signal priority (UC3), seed 7, t = 18.5 s, AI-00059.**
Perception: 4 objects (2 LiDAR+V2X, 2 LiDAR-only), EVA from vehicle_0070;
SPaT NS GREEN / EW RED. Decision (R3a): priority for vehicle_0070 at
intersection_main, EW approach not green. Validation: ACCEPTED (emergency
vehicle on mission, next junction, within 160 m). Applied through the
controller flag for 90 ticks. Result: **dispatch → arrival 26.32 s WITH vs
33.57 s WITHOUT (−7.25 s)**; ambulance peak deceleration 3.58 vs 2.68 m/s²;
0 collisions, 0 red-light violations in both.

**Trace 2 — prepare for red (SPaT), seed 7, t = 4.0 s, AI-00011.**
vehicle_0001 approaching a red; R2 advised 11.26 m/s (factor 0.84);
ACCEPTED; bound 6 ticks. Result: the vehicle began slowing earlier (11.26
vs 13.46 m/s at +0.5 s) and the engine's worst single-tick speed drop fell
from **137.6 to 30.2 m/s²**; from +1 s on the twins are identical; closest
pedestrian 6.43 vs 6.42 m. (The engine brakes without a deceleration limit,
so these magnitudes are per-tick artefacts; the reduction is real, the
numbers are not physical decelerations.)

**Trace 3 — pedestrian caution (UC2), seed 7, t = 125.0 s, AI-00341.**
Predicted conflict with LiDAR track trk_rsu_keskustori_81 in 1.1 s at
2.21 m (p = 0.55); R1 advised 3.65 m/s; ACCEPTED; bound **1 tick**. Result:
3.65 vs 4.67 m/s for that tick, then the engine's own pedestrian rule
braked the vehicle to a stop in both twins; closest pedestrian 4.53 m in
both. **No effect on the outcome** — the deterministic layer already
handles this case.

**Trace 4 — V2X hazard fusion (UC4, informational).** In the same Trace 2
decision the rule set also raised a `sensor_disagreement` hazard
(R4-disagree): LiDAR-measured speed vs BSM-reported speed of a fused
vehicle — consistent with the 2.3× turn-arc pose speed (§6). R4 has no
control effect by design.

**Trace 5 — the phantom brake (§6)**, the pre-fix live-server decision
AI-00020: perception 6 objects, predicted conflict at 0.97 m / 0 s,
R1 → MODIFIED to the stop floor, vehicle_0004 4.79 → 1.29 m/s, result:
nearest real pedestrian 20.42 m. The trace that exposed the defect.

**Not observed** in six seeds × 300 s: `YIELD_TO_EMERGENCY` (cross traffic
eased for an ambulance) and `route`.

### 8.3 What the AI layer actually improves — the answer

Measured with the deterministic fallback policy: **emergency response**
(signal priority requested earlier than the engine's own "impeded" rule:
−7.25 s arrival in the counterfactual trace, −2.0 s mean over six seeds)
and **smoothness of individual stops** where SPaT lets a vehicle start
braking earlier. It does **not** improve pedestrian safety (already 0
under-yields; its advisories are subsumed by the engine), congestion
(routing inert), mean speed or stopped time, and it **increases hard
over-yields by 39 %** over six seeds. Whether a language model would do
better is unknown: none was run.

## 9. Test changes

Full suite after all changes (`full_suite_post_ai.txt`): **764 passed,
1 skipped, 1 failed** (was 633 / 1 / 0 before; +132 new tests). The one
failure, `test_pedestrians.py::test_pvm_message_generated_only_for_active_pedestrians`,
set pedestrian states and called `get_state()` without advancing the
simulation, relying on `get_state()` to create messages. Its assertions are
unchanged; it now runs one tick-driven bus round instead (original:
`attic/pre_ai_2026_09_28/tests/test_pedestrians.py.orig`); the file passes
19/19. The full suite was not re-run end to end after that one-test change.

A second existing test was replaced, not loosened:
`tests/test_metrics.py::test_messages_per_second_increases_with_more_polling`
required the message rate to RISE when `/api/state` was polled more — the
behaviour the brief ordered removed. Replaced by
`test_messages_per_second_is_independent_of_polling` (same scenario; old
test kept in `attic/pre_ai_2026_09_28/tests/`). `test_ica_conflict.py`'s
failure was fixed in the bus (point-to-point receiver shape, §4), not in
the test.

## 10. Known limitations

* **Live model validated only in a controlled synchronous run (§12).** In
  the live server the free Nemotron endpoint is too slow (12–95 s) for any
  answer to be fresh, so live behaviour is the FALLBACK. Every measured
  traffic effect is the FALLBACK policy.
* Simulated LiDAR (see §3 "not modelled"); every vehicle is connected;
  V2X positions carry no GNSS error.
* Prediction is kinematic and signal-unaware (§5).
* Perception cost: roughly +10 ms/tick for the AI stack on a loaded
  machine; the live server's achieved rate must be checked (§8).
* Background subtraction: an object standing still on a ray for the whole
  2 s warm-up is background until it moves.
* Vehicles have no destinations, so "routing" changes where a vehicle
  goes, not how fast it reaches a goal.
* Open engine items 1–9 of the brief are untouched except as measured in §6.

## 11. Live provider: why the panel said "none", and how to turn it on (2026-10-01)

Evidence: `artifacts/live_ai_2026_10_01/`. Pre-change copies:
`attic/pre_live_ai_2026_10_01/`.

**Root cause.** `keskustori-v2x/.env` exists but is 0 bytes, and no
credential is set in the process, user or machine environment (no
`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ant auth login` profile,
`OPENAI_API_KEY` or `OPENAI_BASE_URL`; no Ollama / LM Studio listening).
`get_provider()` therefore returned `NullProvider`, `AIRuntime.llm` was
`None`, and every cycle took `_fallback` -- correctly, but without
recording why (`tools/ai_provider_diagnose.py`, `diagnose_before.json`).

**What changed.**
* Every decision record carries `decision_source` = `llm` | `fallback` |
  `replay` | `test` (MockProvider), set from the code path taken, plus
  provider, served model, request id, latency, wall timestamp, tick,
  `provider_error` and `fallback_reason`.
* `provider_state`: not_configured | configured_unavailable | pending |
  connected | failed | forced_fallback. `mode` is live/local only while
  pending or connected; `connected` is true only after a successful call.
* Provider errors are named, secret-free categories (authentication_error,
  permission_error, invalid_model, rate_limited, bad_request, server_error,
  connection_error, timeout, refusal, truncated, malformed_output,
  queue_expired) and shown on `/api/ai/status` and the panel.
* Providers count requests where they are actually sent.
* `server.py` loads `.env` before any setting is read (the module-level
  `KESKUSTORI_AI_DECISIONS` / `KESKUSTORI_AI_TIMEOUT_S` reads used to precede
  it) and prints a safe PRESENT/MISSING diagnostic at start-up. The decision
  layer has its own provider instance, so a concurrent prompt request cannot
  overwrite its per-call record.
* The async worker does not send a job that already waited longer than the
  timeout (its answer could only be stale); counted as `queue_expired`.
* The fallback path is unchanged: pre- vs post-change fallback runs are
  identical (`fallback_identity.json`).

**To activate** (never paste the key into chat or commit it):

    # keskustori-v2x/.env
    ANTHROPIC_API_KEY=<your key>
    KESKUSTORI_AI_MODEL=claude-opus-5        # default; any model id your key can use
    KESKUSTORI_AI_TIMEOUT_S=10               # optional; live server default 5

or, for a local server: `OPENAI_BASE_URL=http://localhost:11434/v1` and
`KESKUSTORI_AI_MODEL=<a model the server serves>`. Then:

    python tools/ai_provider_diagnose.py                 # safe config trace
    python tools/ai_live_controlled.py --require-live    # ONE real decision
    python server.py                                     # panel: LIVE, Source: LLM
    python tools/ai_ab.py 70 40 300 --conditions=live --out ...   # only after the above

**Cost of the live A/B, estimated before running it.** Measured at 70/40
(seed 7): a request averages about 20,600 characters (system prompt +
schema + context), and a 300 s run makes about 1,040 decision cycles.
At roughly 3 characters per token for this JSON (an estimate -- token
counting needs a credential), that is about 7k input tokens per call,
about 7M per seed and about 43M for six seeds -- on the order of $200
input on Claude Opus 5 plus output/thinking tokens -- and, in sync mode
at a few seconds per call, several hours of wall time. Confirm it on one
seed first.

## 12. OpenRouter live LLM (2026-10-06)

Evidence: `artifacts/openrouter_live_2026_10_06/`. Pre-change backups: `attic/pre_openrouter_2026_10_06/`.

**Provider.** `OpenRouterProvider` (src/ai/provider.py) subclasses `OpenAICompatibleProvider`, so it goes through
the same openai SDK path to `https://openrouter.ai/api/v1/chat/completions`. The key comes from `OPENROUTER_API_KEY`,
or from `OPENAI_API_KEY` only when `OPENAI_BASE_URL` points at openrouter.ai. The model is `KESKUSTORI_AI_MODEL`
(default `nvidia/nemotron-3-ultra-550b-a55b:free`). Selection: an explicit `KESKUSTORI_AI_PROVIDER=openrouter`; otherwise
auto-detected after Anthropic. An OpenAI key is never sent to OpenRouter.

**No structured output assumed.** OpenRouter's listing for the free Nemotron endpoint has no `response_format` or
`structured_outputs`. So `response_format` is not sent. The full AIDecision JSON Schema goes in the system prompt, and
`extract_json_object` selects the object (it strips `<think>` blocks, code fences and surrounding prose, and records
which in `call.response_wrapping`). The answer then goes through parse_decision -> AIDecisionValidator -> executor ->
ledger, the same as for every other source. OpenRouter's HTTP-200 error bodies (no `choices`) and `finish_reason: error`
map to named categories (an upstream 503 becomes `server_error`).

**Runtime changes.**
- **Safety rejection now falls back.** If the validator REJECTS a model decision as a whole (stale, context mismatch,
  every item refused), nothing of it is executed and the fallback answers that cycle. The model record stays in the
  ledger with `superseded_by`.
- **Only decisions that answered a cycle are counted.** `decision_sources` and `last_decision_source` count those
  alone; rejected model answers are counted as `rejected_llm`, and whole-decision staleness as `stale_llm`.
- **Request budget.** `max_llm_requests` (server: `KESKUSTORI_AI_MAX_REQUESTS`) caps the requests sent. When it is
  used up, `provider_state` is `budget_exhausted`.
- **429 back-off.** After HTTP 429 there are no further requests until Retry-After, or 60 s when the header is absent
  (`provider_state` `rate_limited`).
- **Gate.** `llm_gate(scope, ctx)` lets the controlled test spend exactly one request on the decision under test.

**Measured.** Five real requests in total:
1. Controlled tool, attempts 1–2: upstream 503 "Nvidia: Service temporarily overloaded". `--require-live` failed both
   times, correctly.
2. Controlled tool, attempt 3: decision `AI-00062`, request id `gen-1791295619-UPhrG0Pq2jipnT2ica4q`, 95 440.57 ms,
   3543 prompt / 1557 completion tokens, served by Nvidia. The model proposed signal priority for ambulance
   vehicle_0020 on RED. Validation ACCEPTED, then ACTION_APPLIED and ACTION_RESULT; 0 collisions, 0 red-light
   violations.
3. Live server (async), two runs: answers in 12 733 ms and 16 141 ms. Both were rejected as stale (7.60 s and 9.00 s
   of simulation after their context) and superseded by the fallback. The simulation kept ticking during each request.

OpenRouter's `/generation?id=` lookup returned 404 for these free-tier ids, so no server-side confirmation exists.

**Limitation that matters.** The validator's freshness limits are 1 s (speed), 2 s (priority) and 5 s (route/hazard).
This model answers in 12–95 s. In the async live server, its decisions therefore cannot be applied: they are rejected
as stale and the fallback decides. That is correct behaviour, not a defect. A model that takes seconds cannot steer
sub-second traffic.

**Tests.** `conftest.py` (root) sets `KESKUSTORI_DOTENV=off` and removes credential variables, so no test can load the
real `.env`. `tests/test_ai_openrouter.py` (28 tests) runs the real openai SDK against a local OpenRouter-format stub.

## 13. Final release status (2026-10-06)

Evidence: `artifacts/release_2026_10_06/`. Pre-change backups: `attic/pre_release_2026_10_06/`.

**Architecture as built.** The deterministic engine and V2X controller are the real-time controller. The AI
decision layer is an asynchronous advisory layer:

    PERCEPTION -> PREDICTION -> CONTEXT -> ASYNC LLM (or deterministic fallback)
      -> SCHEMA VALIDATION (parse_decision) -> SAFETY VALIDATION incl. FRESHNESS (AIDecisionValidator)
      -> EXECUTOR (bounded, expiring registries) -> LEDGER
    any failure (no provider, budget, 429, timeout, malformed, context mismatch, stale, unsafe)
      -> DETERMINISTIC FALLBACK for that cycle

While a request is in flight, that scope gets no new AI decision (`skipped_busy`). The engine's own
deterministic rules keep controlling every vehicle meanwhile, and the fallback answers once the late or
failed reply arrives.

**Proven.** OpenRouter connectivity; a real NVIDIA Nemotron response; parsing; schema validation; safety
validation; execution of a real model decision in a controlled run (`AI-00062`, §12); the causal ledger chain;
asynchronous operation; safe fallback; stale-answer rejection; the simulation keeps ticking while a request
is pending.

**Limitation.** The free `nvidia/nemotron-3-ultra-550b-a55b:free` endpoint answered in 12–95 s in §12, and in
168 980 ms in the release run. The freshness limits are 1 s (speed advice), 2 s (signal priority) and 5 s
(route preference). This model/provider combination is therefore not suitable for real-time in-loop vehicle
control: in the live server its answers are always stale-rejected and the fallback decides. This is a
provider/model latency limitation, not a validator defect, and the freshness limits were not changed.

**Four defects fixed in this pass** (one engine, three AI-layer).
1. *Stale model answers counted as model decisions.* Hazard items were never freshness- or context-checked.
   A stale model answer that listed a hazard therefore validated as PARTIAL/ACCEPTED instead of REJECTED. It was
   not superseded, it counted as `decision_sources.llm`, and it set `last_decision_source = "llm"`, so the panel
   could say LIVE LLM. Hazards are informational, so the executor never acted on one and no stale action reached
   the engine. Seen live: `{"fallback": 363, "llm": 3}` with `stale_llm: 3`, `rejected_llm: 0`. Fix: hazard
   items get the same `context_match` and `fresh` checks as every other kind
   (`src/safety/ai_validator.py`; test `test_stale_or_mismatched_decision_with_hazards_is_rejected`).
2. *Panel said LIVE LLM before any model decision.* While `provider_state` was `pending` (key configured, no
   answer yet), the pill read "LIVE LLM · CONNECTING". The pill now says LIVE LLM (or LOCAL) only when
   `last_decision_source == "llm"`; otherwise FALLBACK, with the provider, model and connection state in the
   rows (`static/js/ai-panel.js`; check `tools/browser_ai_pill_states.py`).

3. *Ambulance could share a live car's id.* `spawn_emergency_response` named the vehicle
   `vehicle_{len(vehicles)}`, while every other spawn uses the monotonic `_next_vehicle_seq`. After any vehicle
   had left, or the population was reduced, that id could name a car still on the map. Seen in browser
   acceptance: EV-01 and a car were both `vehicle_0060`, so check 15 failed. Fix: the dispatch uses the same
   sequence (`src/simulation_engine.py`; test `test_dispatch_never_reuses_a_live_vehicle_id`).

4. *AI layer went silent after a reset, and an old answer could pass as fresh.* `engine.clear()` (the Reset
   button, or a prompt scenario that clears traffic) sets sim time back to 0. `AIStack.reset` did not reset the
   runtime's clock-bound state. The cadence therefore stayed due at the old time: in 30 sim-s, 60 cycles before a
   clear and 0 after it. A model answer in flight across the clear also arrived with a negative age, which passed
   the freshness check. Seen live: `decision_sources.llm = 1` after a prompt scenario cleared traffic. Fix:
   `AIRuntime.reset_clock()`, called from `AIStack.reset`, discards in-flight requests and resets
   cadence/trigger/route/hold-budget state; the validator also treats a context more than 10 ms ahead of the
   engine clock as stale. Tests: `test_engine_clear_restarts_the_ai_clock`,
   `test_answer_in_flight_across_an_engine_clear_is_discarded`, `test_context_ahead_of_the_engine_clock_is_rejected`.

`/api/ai/status` field `mode` still describes the provider *path* (`live` while pending or connected), not the
source of the decision in force. `last_decision_source` and `decision_sources` are the authoritative fields
for "who decided".

**Future work (not implemented).** A lower-latency hosted model or a local low-latency model for in-loop
advice. LLM use for slower, strategic tasks: high-level planning, scenario interpretation, traffic management
recommendations, offline traffic analysis.
