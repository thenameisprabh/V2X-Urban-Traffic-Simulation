# Thesis blueprint — Keskustori V2X

Written for: the thesis author and their supervisor. It sets out what the
thesis will argue, which parts of the codebase and evidence support each
chapter, and what is left to do before submission.

Status date: 2026-11-03. Every number below comes from a file in this
repository and names that file. Where the evidence is old, thin or missing,
this document says so. It does not fill the gap.

**Corrections to the original brief, found while inspecting the code:**

| Brief said | Repository shows | Consequence for the thesis |
|---|---|---|
| "browser-based 3D visualisation", "Three.js" | The frontend is a layered **2D HTML5 Canvas** renderer (`static/js/rendering/`, 2D context only). Buildings are drawn as pseudo-3D extruded blocks. No Three.js or WebGL is loaded. The only Three.js mentions are stale comments in `view-mode-controller.js` and `rendering-bootstrap.js`. | Say "browser-based 2D map visualisation". Do not claim 3D. |
| "zebra interlock 12.17 s → ~2 s" | 12.17 s → 2.0 s in the exact targeted reproduction. On the final engine the interlock no longer arises (0 s) (`PASS_2026_10_16.md` §10). | Report both, and say which is which. |
| "pose jumps 69 → 2" | 69 at commit ef575e3 (mid-pass), 67 on the pre-realism engine, 2 on the final engine. Both remaining jumps are counted last-resort releases (§5b, §11). | Use 67 → 2 against the original baseline. |
| "browser acceptance 41/41" | 41/41 on 2026-10-23. **45/45** on 2026-11-03 (the 41 plus 4 AI-panel checks) (§12, §15). | Use 45/45 with the date. |
| Packet loss "reduces yield share" | True with the per-encounter metric: 0.998 → 0.603 at 70 % loss (§13). The older raw-total metric *rose* under loss, because exposure doubled. | Explain why the metric was normalised. |
| Native OpenAI "provider work" | Implemented and tested offline only. **No live request has ever been sent.** `OPENAI_API_KEY` is absent (§14). | Label it work in progress, with no performance claim. |
| Full test suite green | Last complete run: **846 passed, 1 skipped, 1 failed** (2026-10-23). The failing test was then rewritten, and every focused run since passes. A complete run on the final tree started 2026-11-03 00:20 and had not finished when this was written. | Quote the final suite result only once that run completes. |
| — | All work since commit ef575e3 (zebra fix, arc recovery, OpenAI provider, packet-loss test) is **uncommitted** (15 modified files, 5 new). | Commit and tag the evaluated tree before writing the results chapter. |

---

# A. Supervisor blueprint (1–2 pages)

**Provisional title.** *Safety-Validated AI Decision Support for V2X
Emergency-Vehicle Priority: Design and Evaluation of an Urban Traffic
Simulation*

**Background.** Connected vehicles exchange short, frequent messages:
position (BSM), signal timing (SPaT), road topology (MAP), pedestrian
presence (PVM), emergency alerts (EVA) and intersection collision alerts
(ICA). In an emergency, these messages could let surrounding traffic clear
a path and let signals turn green ahead of an ambulance. Large language
models (LLMs) are increasingly proposed as decision makers in such
systems. However, they are slow, non-deterministic and can produce
malformed or ungrounded output. Traffic control is safety-critical and
sub-second. A simulation makes it possible to study both questions without
real vehicles, and to measure safety directly.

**Research problem.** How can an urban traffic simulation use V2X
communication to give emergency vehicles measurable priority, and admit
AI-generated decisions, while every safety-critical behaviour stays
deterministic, independently measured, and protected from late, malformed
or unsafe AI output?

**Research questions.**
1. **RQ1. V2X causality.** To what extent do simulated V2X messages
   causally change vehicle behaviour, and how does channel degradation
   (packet loss, V2X disabled, fog) change that effect?
2. **RQ2. Emergency priority under safety constraints.** How much do
   in-lane corridor formation and ETA-based signal preemption reduce
   ambulance travel and stopped time? Do they do so while collisions,
   red-light violations and pedestrian under-yields stay at zero?
3. **RQ3. Driving realism.** What does kinematically consistent turning
   (arc-length driving, curvature-limited speed, indicators, lateral
   manoeuvres) change in motion plausibility, throughput and safety-margin
   metrics?
4. **RQ4. LLM feasibility.** Can a hosted LLM act as an in-loop advisory
   decision source under 1 / 2 / 5 s freshness limits? If not, what role
   remains for it?
5. **RQ5. Containment.** Does a layered validation pipeline (schema,
   evidence, legality, bounds, freshness, deterministic fallback) prevent
   every AI output from acting outside its bounds?

**Objectives.**
1. Build a modular V2X traffic simulation on an authored Finnish
   city-centre map.
2. Implement emergency priority: corridor, routing and preemption.
3. Implement an AI advisory layer that cannot override deterministic safety.
4. Measure safety with detectors that are independent of the control logic.
5. Evaluate everything with seeded, reproducible experiments.

**Scope.** In scope: an authored map inspired by Keskustori (16 roads, 18
junctions, 44 crossings), simulated vehicles, pedestrians, signals and V2X
messages, a simulated LiDAR, kinematic prediction, LLM and fallback
decision layers, and a browser visualisation. Out of scope: real vehicles,
roadside units or sensors, certified safety, city-scale demand modelling,
and any LLM that controls vehicles directly.

**Methodology.** Design Science Research. The work iterates through
requirements → design → implementation → controlled experiment →
validation → refinement, across nine documented passes
(2026-09-20 → 2026-11-03). Evaluation uses seeded experiments,
counterfactual twins, before/after A/B runs against archived engines
(`attic/`), and automated browser acceptance. There are no user studies.

**Architecture (one line).** Map → deterministic 60 Hz engine (signals,
pedestrians, emergency corridor, collision rules) → V2X channel and bus →
simulated LiDAR perception → prediction → context → LLM *or* deterministic
fallback → schema / safety / freshness validation → bounded, expiring
engine hooks that can only slow a vehicle, request priority, or choose
among legal turns → ledger and metrics → browser.

**Results already available.**
- Six seeds × 620 s at 70 vehicles / 40 pedestrians, final engine: 0
  collisions, 0 overlaps, 0 red-light violations, 0 pedestrian
  under-yields, 0 end-of-run gridlocks.
- Ambulance dispatch → arrival improved from 25.44 → 19.16 s mean and
  36.07 → 26.50 s worst, over 12 dispatches.
- Total ambulance stopped time fell from 35.98 → 14.35 s.
- Heading snaps fell from 8 447 → 2. Pose jumps fell from 67 → 2.
- Under 70 % packet loss, the per-encounter EVA yield share fell from
  0.998 → 0.603 (AUC 1.0).
- A real NVIDIA Nemotron decision passed the whole AI chain in a controlled
  run (95.4 s). In the live server, every model answer (12.7–169 s) arrived
  stale and was rejected, and the deterministic fallback decided.

**Main limitations.**
- The cloud LLM latency is 1–2 orders of magnitude above the freshness
  limits.
- Realistic turning costs about 24 % of turn throughput.
- 2 last-resort arc releases remain per six-seed batch.
- One transient 210 s queue occurs (seed 2024).
- The engine does not sustain 60 Hz at the default population on the
  development machine.
- LiDAR and V2X are simulated.

**Expected chapters.**
1. Introduction
2. Background and related work
3. Requirements and design principles
4. System architecture
5. Traffic behaviour model
6. V2X communication and emergency priority
7. Perception, prediction and the AI decision layer
8. Evaluation method
9. Results
10. Discussion
11. Conclusion

About 55–60 pages.

**Current status.** The software is functionally complete for the thesis
scope. Remaining software work:
- Commit and tag the evaluated tree.
- Finish the full-suite run that is in progress.
- Re-run two pre-realism experiment sets (the V2X condition matrix and the
  AI fallback A/B) on the final engine.
- Run the OpenAI latency benchmark if a key becomes available. Otherwise,
  report it as work in progress.

The thesis text has not been started.

---

# B. Full thesis blueprint

## B1. Title options

1. **Safety-Validated AI Decision Support for V2X Emergency-Vehicle
   Priority: Design and Evaluation of an Urban Traffic Simulation**
2. *Deterministic Safety, Advisory AI: Emergency-Vehicle Priority with V2X
   Communication in a Simulated Finnish City Centre*
3. *Design and Evaluation of a V2X Urban Traffic Simulation with
   Emergency Corridors, Signal Preemption and a Validated LLM Advisory
   Layer*

**Recommended: 1.** It names all five required elements:
- V2X
- emergency priority
- AI decision support
- safety validation
- simulation

It also puts the thesis's central claim first: the AI is validated and
advisory. "Design and Evaluation" signals an engineering thesis. If the
supervisor wants the location in the title, add a subtitle: *"…: A
Keskustori Case Study"*.

## B2. Thesis purpose

An ambulance in a city centre loses time behind queues and at red lights.
V2X communication can warn traffic and signal controllers early enough to
act: an EVA broadcast reaches 200 m, while unaided line-of-sight
perception is modelled at 70 m. That gap widens in fog. Testing such
behaviour on real streets is unsafe and expensive. A simulation can
reproduce the same situation exactly, change one variable at a time, and
count every collision, red-light crossing and pedestrian conflict.

Emergency priority is a demanding test case. It asks the system to bend
normal traffic rules (vehicles pull aside, signals change out of plan)
without breaking safety rules (minimum green, all-red clearance,
pedestrian protection, no collisions). The same tension appears when AI
is added. An LLM can reason over a rich scene description, but it answers
in seconds or minutes, may answer in the wrong format, and may cite things
that do not exist. The purpose of this thesis is to design, build and
evaluate a platform in which:

- V2X measurably shapes behaviour,
- emergency vehicles measurably gain priority, and
- AI may advise but can never become the safety controller.

Safety stays with deterministic rules that are tested, replayable and
independently measured.

## B3. Research problem

> **How can an urban traffic simulation integrate V2X communication,
> emergency-vehicle priority and AI-assisted decision making so that
> priority gains are measurable while safety-critical control remains
> deterministic, independently verified, and robust to late, malformed or
> unsafe AI output?**

This formulation fits the implementation better than "build a simulator".
It has three parts, and each maps to evidence that exists:
1. **Measurable priority.** Emergency A/B runs, scripted scenes and the
   arrival sweep.
2. **Independently verified safety.** The detectors in `src/safety/`
   observe outcomes, never the controller's intentions.
3. **Robustness to AI failure.** The validator, freshness limits,
   fallback, the identity A/B, and the measured LLM latency.

## B4. Research questions and their evidence

| RQ | Question | Answerable from | Status of evidence |
|---|---|---|---|
| RQ1 | To what extent do simulated V2X messages causally change vehicle behaviour, and how does channel degradation change that effect? | Causal V2X ledger (`src/v2x_events.py`). Per-encounter packet-loss test (`tests/test_v2x_channel.py`). Condition matrix baseline / V2X / lossy / fog (`src/experiments/`, `tools/run_experiments.py`). | Packet loss: **final engine** (2026-11-02). Condition matrix: **2026-09-20, pre-corridor; must be re-run**. |
| RQ2 | How much do corridor formation and ETA-based preemption reduce ambulance travel and stopped time, with zero collisions, red-light violations and pedestrian under-yields? | `tools/realism_metrics.py` scripted scenes. `tools/realism_ab_batch.py` → `realism_health.py` six-seed batch. `tools/zebra_interlock_trace.py`. `tools/emergency_arrival_sweep.py`. `src/safety/emergency_observer.py`. | **Final engine** (2026-10-22/23). Arrival sweep is pre-realism (2026-09-27). |
| RQ3 | What does kinematically consistent turning change in plausibility, throughput and safety margins? | `tools/realism_health.py` (snaps, jumps, turns, speed). `tools/near_miss_census.py` (RAW and HAZARDOUS). `tools/arc_release_census.py`. | **Final engine.** |
| RQ4 | Can a hosted LLM act as an in-loop advisor under 1 / 2 / 5 s freshness limits? If not, what role remains? | `artifacts/openrouter_live_2026_10_06/`, `artifacts/release_2026_10_06/perf_clean_10min.json`, `tools/ai_openai_benchmark.py`. NL prompt → ScenarioRequest via OpenRouter (browser check 13, 2026-10-06). | Nemotron: **measured, small n (10 requests sent, 6 answered, 2 upstream 503s)**. OpenAI: **blocked, no key**. |
| RQ5 | Does layered validation prevent every AI output from acting outside its bounds? | `tests/test_ai_decision_safety.py`, `test_ai_runtime.py`, `test_ai_engine_integration.py`, `test_ai_openai.py`, `test_ai_openrouter.py`. `tools/ai_identity_ab.py`. `tools/ai_ab.py`. `tools/ai_scenarios.py` counterfactual twins. | Tests: **final tree** (157 AI tests pass). Identity A/B and fallback A/B: **2026-09-28, pre-realism**. |

RQ3 is secondary. Keep it if the page budget allows, because it holds the
thesis's clearest before/after result. Drop it if the supervisor wants a
tighter scope.

**Questions the platform cannot answer.** These are stated in
`docs/THESIS_EVALUATION.md` and still hold:
- "V2X prevents pedestrian collisions" — the baseline has none either.
- "Weather or sensor noise causes collisions" — no uncertainty source may
  reduce a margin.
- "An LLM improves traffic outcomes" — no model answer was ever fresh in
  the live loop.

## B5. Scope and limitations

**In scope**

- An authored map of a Keskustori-inspired Finnish downtown: 16 roads, 32
  lanes (one per direction), 18 junctions, 18 signal controllers, 32
  sidewalks, 44 crossings (32 at junctions, 12 unsignalised mid-block),
  23 spawn points, about 1.1 × 1.2 km (`data/maps/keskustori.json`).
- Vehicles and pedestrians on a fixed 60 Hz time step. The boot
  population is 70 vehicles and 40 pedestrians.
- Fixed-plan signals with queue extension, a 7 s minimum green, 4 s
  yellow, 2.5 s all-red, protected pedestrian phases, and a preemption
  state machine.
- Six V2X message types at 10 Hz (MAP at 1 Hz), sent over a configurable
  channel (range, loss, latency, ageing).
- Emergency missions with route guidance, corridor pull-aside, ETA-based
  preemption and an independent stop classifier.
- A simulated roadside LiDAR and an ambulance roof LiDAR, with detection,
  tracking and map association. An offline LiDAR-file → candidate-map
  pipeline, validated on synthetic scans.
- Kinematic prediction, AI context, an LLM policy (OpenRouter, OpenAI,
  Anthropic, OpenAI-compatible local servers), a deterministic fallback,
  a validator, an executor and a ledger.
- Natural-language scenario prompts (LLM or deterministic parser → closed
  schema).
- Weather effects.
- Browser visualisation, HTTP API, automated tests and acceptance tools.

**Out of scope**

- Real vehicles, CAN bus, on-board units, roadside units, real radio
  (802.11p / C-V2X PHY and MAC), real LiDAR hardware, GNSS error.
- Certification of any kind (ISO 26262, ISO 21448/SOTIF). The platform is
  a research simulation.
- City-scale demand modelling. Vehicles have no origins or destinations
  (only ambulances have a mission target).
- Multi-lane roads and lane changes. Every road has one lane per
  direction, so the "corridor" is a pull-aside *within* the lane.
- Any design where an LLM controls vehicle physics or signals directly.
- Real-world calibration of driver behaviour.

**Known technical limitations.** These come from the evidence and must
appear in the thesis.

| # | Limitation | Evidence |
|---|---|---|
| L1 | Cloud LLM latency (12.7–169 s measured) far exceeds the freshness limits (1 s speed, 2 s priority, 5 s route). Every live model answer was stale-rejected, so the deterministic fallback is authoritative in practice. | `AI_ARCHITECTURE.md` §12–13; `release_2026_10_06/perf_clean_10min.json` |
| L2 | Every measured AI traffic effect is from the deterministic FALLBACK policy, not from an LLM. | `AI_ARCHITECTURE.md` §8 |
| L3 | 2 last-resort turn-arc releases (6.19 m, 7.36 m jumps) per six-seed batch. There is no continuous way out when a turning body blocks a sidewalk pedestrian. | `PASS_2026_10_16.md` §5b, §8 item 5 |
| L4 | A transient 209.98 s queue on seed 2024 (pedestrian-saturated junction). It is not a gridlock: it clears by 440 s. | §5b, §8 item 6 |
| L5 | Realistic turning reduced completed turns by 24.1 % and mean speed by 16.9 %. Raw near-misses rose (191 → 397). Hazardous near-misses did not rise (5 → 4 and 5 → 3 on the two seeds classified). | §5b, §6b |
| L6 | Deceleration is unbounded: a vehicle can stop within one tick. This is safety-conservative and some invariants rest on it, but it is physically implausible. | `ARCHITECTURE_AUDIT.md` §2 |
| L7 | The engine does not sustain 60 Hz at 70 vehicles / 40 pedestrians on the development machine. One live 10-minute run with the AI stack measured a median of ~30 Hz (real-time factor 0.54) under unknown load. The loop falls behind wall time rather than enlarging dt, so safety is unaffected. No idle-machine figure exists for the final engine. | `FINAL_VALIDATION_2026_09_23.md` §J; `perf_clean_10min.json` |
| L8 | Signal preemption is an engine-side request. It is not delivered over the lossy channel. EVA *yielding* is channel-gated. | `src/simulation_engine.py` `_emergency_requests_preemption`, `v2x_channel.has_current_message` |
| L9 | Prediction is kinematic and signal-unaware: it predicts vehicles through red stop lines. | `AI_ARCHITECTURE.md` §5 |
| L10 | Perception is simulated (no beam divergence, multi-return, motion distortion). Offline LiDAR accuracy is an upper bound from synthetic scans. | `AI_ARCHITECTURE.md` §3; `SUBSYSTEMS.md` §6 |
| L11 | Every vehicle is V2X-equipped. The 70 m no-V2X perception range is an assumption that drives how much V2X appears to be worth. | `THESIS_EVALUATION.md` RQ2 |
| L12 | The map is hand-authored. Its fidelity to the real street geometry is not claimed or validated. | `data/maps/keskustori.json` metadata |
| L13 | Emergency pedestrian policy: an ambulance proceeds when a pedestrian on the zebra is clear of its predicted path (crossed at 1.98 m). The independent detector counts 0 under-yields. | §8 item 8 |

## B6. Development methodology

**Design Science Research (DSR)** (Hevner et al., 2004; Peffers et al.,
2007), carried out as an iterative engineering process.

| DSRM activity | What happened in this project | Where it is recorded |
|---|---|---|
| Problem identification | Audit of the initial system: no minimum green, a hard-coded `signal_violations: 0`, weather parsed but not simulated, an ambulance that was never cleared a path | `ARCHITECTURE_AUDIT.md`, `THESIS_EVALUATION.md` |
| Objectives | Per-pass briefs: realism, emergency priority, AI advisory, honest metrics | each `PASS_*.md` "Scope of the brief" |
| Design and development | Nine passes, each audit → fix → measure | `PASS_2026_09_22` … `PASS_2026_10_16` |
| Demonstration | Live server, demo scenes (`/api/demo/corridor`), browser acceptance | `tools/browser_*.py` |
| Evaluation | Seeded A/B against archived engines in `attic/`, counterfactual twins, independent detectors | `artifacts/` |
| Communication | Pass reports, this thesis | `docs/` |

**Why DSR fits.** The contribution is an artefact plus evidence about how
it behaves. The research questions are answered by building the artefact
and measuring it under controlled conditions. The development history
contains real refinement loops worth describing:
- A pedestrian rule that braked for phantom pedestrians (32 of 33 applied
  actions).
- Arc-recovery variants v1–v3 rejected by measurement.
- A packet-loss metric redefined after exposure confounded it.
- A validator bug that let stale hazards count as LLM decisions.

Each loop is a documented build → evaluate → refine cycle.

**Engineering practices to describe as part of the method.** These are
what make the evidence defensible.

1. **Identity by default.** Every subsystem (weather, channel, sensors,
   AI) defaults to a state proven bit-identical to the engine without it.
2. **Independent measurement.** Safety detectors observe outcomes and
   never read the controller's reasons.
3. **Archived baselines.** The engine before each pass is kept in `attic/`
   for same-tool A/B comparison.
4. **Counterfactual twins.** The simulation is deep-copied, and one AI
   item is kept or dropped.
5. **Seeded reproducibility.** `ExperimentConfig` plus the seed reproduce
   a run exactly (asserted by a test).
6. **Frozen safety rules.** A declared list of rules is not rewritten,
   only extended, with each extension listed.

There were **no** user studies, interviews or surveys. Do not add them to
the method.

## B7. Evaluation methodology

| # | Evaluation area | Metrics | Instrument | Pass/fail criterion |
|---|---|---|---|---|
| 1 | Functional validation | Behaviours present and correct per subsystem | pytest suite (56 files), `tools/prove_*.py` | All tests pass |
| 2 | Safety validation | VV / VP collisions, independent SAT overlap pairs, red-light violations (`SignalComplianceDetector`), pedestrian under-yields (`PedestrianConflictDetector`), stop-line guard holds, vehicles stalled > 60 s at end | `tools/realism_health.py`, `src/safety/*` | All zero on every seed |
| 3 | Emergency vehicle performance | Dispatch → arrival, full trip, time stopped (total / longest), stops necessary vs unnecessary (`EmergencyObserver`), first preemption request time, request → green, yielding vehicles, vehicles moved aside ≥ 0.4 m, arrival rate, watchdog trips | `realism_metrics.py`, `realism_ab_batch.py`, `emergency_arrival_sweep.py`, `zebra_interlock_trace.py` | Improvement over the pre-realism engine with the safety row still zero |
| 4 | V2X causal behaviour | Causal episodes (sender → receivers → measured speed change), EVA yielders, vehicle-ticks of yielding, per-encounter yield share, PDR, exposure, Mann-Whitney AUC | `src/v2x_events.py`, `tests/test_v2x_channel.py`, `tools/run_experiments.py` | Lossy share < 0.85 × ideal; reduction ≥ 0.15; AUC ≥ 0.8 |
| 5 | Vehicle realism | Heading snaps > 10°/tick, pose jumps > 2 m, pose / commanded speed ratio on arcs, max heading step, turn entry speed, indicator on before entry, indicator lead time, turns completed, last-resort releases | `realism_health.py`, `realism_metrics.py`, `arc_release_census.py` | Snaps and jumps near zero, ratio ≈ 1.0 |
| 6 | Safety margins | Engine near-misses (gap < 1 m), RAW vs HAZARDOUS classification (gap < 0.3 m or TTC < 1 s while closing), validated corridor passes, hard and soft over-yields | `near_miss_census.py`, `diag_over_yield_taxonomy.py` | HAZARDOUS not increased |
| 7 | AI decision validation | Cycles, decision source (llm / fallback / replay), items ACCEPTED / MODIFIED / REJECTED, `stale_llm`, `rejected_llm`, `queue_expired`, provider errors by category, LLM latency, tokens, schema success, freshness per kind, engine identity when AI is inert | `/api/ai/status`, `AILedger`, `ai_identity_ab.py`, `ai_ab.py`, `ai_scenarios.py`, `ai_openai_benchmark.py` | No unvalidated action reaches the engine; identity holds |
| 8 | Browser / visual acceptance | 45 checks decided from what the client receives and draws (indicators, corridor, beacon pixels, yaw rate, pass gaps, AI panel truthfulness, credential leakage) | `tools/browser_corridor.py`, `tools/browser_acceptance.py` | All pass |
| 9 | Regression | Full suite, frozen-rule identity (SHA-256 of state after N ticks), pre/post engine A/B | pytest, `attic/` engines | No regressions, or each one documented |
| 10 | Performance | ms/tick, Hz, real-time factor, with and without the AI stack | `tools/tickrate_ab.py` (same-process only), `measure_tickrate.py`, `live_soak.py` | Reported honestly; only same-process comparisons |

**Reporting rules to state in the thesis.**
- Use at least 5 seeds (the framework warns below 3).
- Report the seed-to-seed spread and label differences inside it as
  `within_noise`.
- Same-seed runs diverge once any speed differs, so compare totals and
  distributions, not per-seed pairs. The exception is ambulance dispatches,
  which share seed and dispatch time.
- Never compare tick rates across sessions.

## B8. Experiment design

Status key: **HAVE** means the evidence exists on the final engine.
**HAVE (old)** means it exists but predates the 2026-10-16 realism pass,
which changed throughput and every traffic statistic, so it must be
re-run before being quoted as a final-engine result. **TO RUN** means no
evidence exists.

| # | Experiment | Hypothesis | Independent variable | Dependent metrics | Scenario | Source / tool | Status |
|---|---|---|---|---|---|---|---|
| E1 | Normal traffic baseline | The engine runs indefinitely with zero safety events and no end gridlock | Seed (7, 1234, 2024, 42, 99, 5); density (70/40, 120/60) | Safety row, longest stall, mean speed, stopped fraction, turns | 620 s live traffic (ambulances at 120 s / 360 s); stress 120/60 × 180 s | `realism_ab_batch.py`, `run_stress.py` | HAVE (with ambulances). A no-ambulance final-engine baseline is optional (TO RUN). |
| E2 | Ambulance without enhanced corridor | Without a corridor, the ambulance is held behind traffic | Engine = `attic/pre_realism_2026_10_16` | Arrival, stopped time, longest stop, vehicles moved aside | Red-light queue scene, moving-traffic scene, 6-seed batch | `realism_metrics.py --engine=pre_realism_2026_10_16` | HAVE |
| E3 | Ambulance with enhanced corridor | Corridor + ETA preemption cut arrival and stopped time, with safety unchanged | Engine = final | as E2, plus pass gaps and overlaps | as E2, plus zebra scene | `realism_metrics.py`, `realism_ab_batch.py`, `zebra_interlock_trace.py` | HAVE |
| E4 | Signal preemption | Earlier requests reduce red-light stops. A minimum green costs response time but prevents sub-second greens. | Request rule (60 m vs ETA ≤ 13.5 s); `minimum_green_s` 0.5 vs 7.0 | First request time, request → green, arrival, served green length | Scripted queue scene; preemption unit scenario | `realism_metrics.py`, `test_emergency_preemption.py`; `SignalTimingPolicy(minimum_green_s=0.5)` | Request rule: HAVE. Served green 0.80 → 7.02 s: HAVE (old, unit level). Min-green trade-off on arrival: **TO RUN** (configuration only). |
| E5 | Pedestrian interaction | Path-projected hazard rules remove under-yields without collisions | Engine before / after K1 fix; ambulance pedestrian policy | Under-yields, collisions, over-yields, closest approach | 70/40 × 620 s; turning-pedestrian (7 cases); zebra with pedestrian | `k1_ab_compare.py`, `turning_pedestrian_scenario.py`, `test_driving_realism.py` §G | HAVE (old) for K1. HAVE for the final-engine zebra scene and the six-seed under-yield row. |
| E6 | V2X packet loss / V2X off / fog | Loss lowers the share of eligible encounters that yield. Disabling V2X shrinks awareness range, and fog widens the gap. | Channel: ideal / 30 % / 70 % loss / disabled; weather clear / fog | Per-encounter yield share, PDR, exposure, EVA yielders, **ambulance arrival** | Seed 4242, 40/20, 45 s; matrix 5 seeds × conditions | `test_v2x_channel.py`; `run_experiments.py --conditions baseline,v2x,v2x_lossy` | Packet loss (ideal vs 70 %): HAVE. Matrix incl. fog: HAVE (old, pre-corridor — and its "travel time identical across conditions" finding is superseded). **Re-run on the final engine: TO RUN.** |
| E7 | Turn realism before / after | Arc-length driving removes heading snaps and pose jumps at a throughput cost | Engine pre-realism / ef575e3 / final | Snaps, jumps, ratio, turn speed, indicators, turns, speed, near-misses RAW / HAZARDOUS | Seed 7 × 180 s; 6 seeds × 620 s | `realism_metrics.py`, `realism_health.py`, `near_miss_census.py` | HAVE |
| E8 | AI decision pipeline | Attached-but-inert AI changes nothing. The acting fallback improves emergency arrival without safety cost. A real LLM decision can traverse the chain. | AI off / dry run / fallback acting / live LLM (sync, controlled) | Tick identity, safety row, arrival, over-yields, ACCEPTED / MODIFIED / REJECTED, ledger chain | 70/40 × 300 s × 6 seeds; counterfactual twins; controlled single decision | `ai_identity_ab.py`, `ai_ab.py`, `ai_ablation.py`, `ai_scenarios.py`, `ai_live_controlled.py` | Controlled LLM: HAVE. Identity / A/B / twins: **HAVE (old) — re-run on the final engine**, because ETA preemption now gives the ambulance its green without AI (`PASS_2026_10_16.md` §7). |
| E9 | LLM latency / freshness | A hosted model's latency exceeds 1 / 2 / 5 s, so its answers are stale-rejected and the fallback decides | Provider/model: OpenRouter Nemotron (free); OpenAI gpt-6-luna standard / fast | Latency, answered, schema-valid, safety-accepted, fresh-for-kind, stale / queue-expired, tokens | Live async server; controlled requests | server log, `perf_clean_10min.json`, `ai_openai_benchmark.py` | Nemotron: HAVE (small n). OpenAI: **BLOCKED (no key)**. |
| E10 | Performance | The AI stack and realism rules cost tick time. The fixed time step keeps safety intact when behind real time. | AI stack on/off; population | ms/tick, Hz, real-time factor | 70/40, 120/60 | `tickrate_ab.py` on an idle machine | **TO RUN** for the final engine |
| E11 | Browser acceptance | What the user sees matches what the engine does | — | 45 checks | Demo scenes S1–S7, AI panel P1–P7 | `browser_corridor.py` | HAVE (45/45) |

## B9. Results already available

Final engine unless marked otherwise.

**Safety (six seeds × 620 s, 70 / 40, two ambulances per run;
`final_2026_10_22/six_seed/summary.txt`)**

| | Pre-realism | Final |
|---|---|---|
| VV / VP collisions | 0 / 0 | **0 / 0** |
| Independent overlap pairs | 0 | **0** |
| Red-light violations | 0 | **0** |
| Pedestrian under-yields | 0 | **0** |
| Vehicles stalled > 60 s at end | 0 | **0** |

**Emergency priority**

| Measure | Before | After | Source |
|---|---|---|---|
| Ambulance behind red-light queue: reaches stop line | 36.98 s | **18.50 s** (−50 %) | `realism_metrics.py`, §4 |
| … longest stop | 9.68 s | **0.00 s** | §4 |
| … first preemption request | 6.53 s | **0.22 s** | §4 |
| … vehicles moved aside ≥ 0.4 m | 0 | **11 of 13** yielding | §4 |
| Ambulance behind moving traffic: reaches stop line | 43.02 s | **19.03 s** (−56 %) | §4 |
| Six seeds, 12 dispatches: dispatch → arrival, mean / max | 25.44 / 36.07 s | **19.16 / 26.50 s** (−24.7 % / −26.5 %) | §5b |
| … full trip, mean / max | 40.77 / 55.18 s | **34.29 / 43.75 s** | §5b |
| … time stopped, total / longest | 35.98 / 7.05 s | **14.35 / 4.08 s** | §5b |
| Zebra interlock (seed 2024), held before crossing | 12.17 s (ef575e3) | **2.0 s** (exact reproduction); 0 s on the final engine | §10 |
| Arrival sweep, 18 targets × 2 seeds: arrival rate / worst | 97.2 % / 85.43 s | **100 % / 54.40 s** (route guidance) | `PASS_2026_09_27.md` §3.2 (old) |
| Preemption: green served when a request arrives 0.3 s into it | 0.80 s | **7.02 s** (minimum green); request → green 7.05 s | `SUBSYSTEMS.md` §2 (old) |

**Driving realism (six seeds × 620 s)**

| | Pre-realism | Final |
|---|---|---|
| Heading snaps > 10°/tick | 8 447 | **2** |
| Pose jumps > 2 m | 67 | **2** (both counted last-resort releases) |
| Pose / commanded speed on arcs (seed 7) | median 1.27, max 2.87 | **1.00 / 1.00** |
| Max heading step on a turn | 21.89°/tick | **1.98°/tick** |
| Turn entry speed, median / max | 7.38 / 11.34 m/s | **2.49 / 3.78 m/s** |
| Turns signalled before entry | 0 of 15 | **5 of 5**, lead 2.68–9.35 s |
| Turn arcs completed | 4 992 | 3 790 (**−24.1 %**) |
| Mean speed | 4.412 m/s | 3.668 m/s (−16.9 %) |
| Engine near-misses (gap < 1 m) | 191 | 397 |
| HAZARDOUS near-misses, seed 7 / 1234 (one ambulance) | 5 / 5 | **4 / 3** |
| Longest single-vehicle stall, worst seed | 47.02 s | 209.98 s (transient, clears) |

**V2X**

| Result | Value | Source |
|---|---|---|
| Per-encounter EVA yield share, ideal vs 70 % loss | **0.998 vs 0.603**; PDR 1.000 vs 0.302; AUC 1.000; 10 vs 12 encounters | §13 (final) |
| Exposure under loss | Eligible vehicle-ticks 9 702 → 17 437: the ambulance stays in range longer when fewer cars clear | §13 |
| EVA yielders: ideal / 30 % / 70 % / disabled | 10 / 10 / 10 / 4 (vehicle-ticks 8 308 / 7 944 / 4 905 / 1 895) | `SUBSYSTEMS.md` §4 (old) |
| Yielding vehicles, V2X vs no V2X, 5 seeds | +63 % clear, **+187 % fog** | `THESIS_EVALUATION.md` (old, pre-corridor) |
| Causal ledger: one EVA episode | 14 vehicle responses, all with a measured slowdown | `FINAL_VALIDATION_2026_09_23.md` §I |
| Bus identity | Attaching the bus leaves the engine bit-identical, even on a lossy channel | `test_prediction_v2x_context.py` |

**Perception and prediction (old, 2026-09-28; perception is unchanged by
the realism pass, but engine traffic differs)**

| | Value |
|---|---|
| RSU recall (≥ 10 points) / precision / class recall | 99.4 % / 100 % / 98.9 % |
| Ambulance roof LiDAR recall / precision | 98.8 % / 99.2 % |
| Tracking | 1.5 ID switches per 100 updates, purity 1.00, velocity error median 0.46 m/s |
| Phantom-pedestrian fix | 32 of 33 applied R1 actions were phantoms → 0 |
| Prediction error, median, 1 / 3 / 5 s | 1.4–1.5 / 3.7–4.5 / 6.0–8.4 m |
| Offline LiDAR pipeline (synthetic scan) | 30/30 vehicles, mean position error 1.1 cm; 44/44 crossings; connected road graph |

**AI layer**

| Result | Value | Source |
|---|---|---|
| Engine identity, AI attached in dry run | Identical on every tick, 6 seeds × 300 s, ~700 AI cycles and ~3 400 LiDAR sweeps per seed | `AI_ARCHITECTURE.md` §7 (old) |
| Fallback acting, 6 seeds × 300 s | Safety row 0 in both arms. Arrival 22.7 → 20.7 s. **Hard over-yields +39 %**; on the two ablation seeds (42, 1234), entirely caused by priority requests. Routing fired 119 times and never saw a queue (inert by geometry). | §8 (old) |
| Counterfactual twin, AI priority request | Arrival 26.32 s with vs 33.57 s without (−7.25 s) | §8.2 (old) |
| Validator over 4 119 cycles | 1 636 accepted / 4 modified / 2 rejected items, 0 errors | §8.1 (old) |
| Real LLM through the full chain | OpenRouter / `nvidia/nemotron-3-ultra-550b-a55b:free`, decision `AI-00062`: parsed → schema-valid → ACCEPTED → applied → result; 95 440.57 ms; 3 543 / 1 557 tokens | §12 |
| Live async latency | 12 733 ms and 16 141 ms (both stale, rejected); release run latest 168 980 ms. Over 10 min: 5 sent, 3 answered, 3 stale, 15 queue-expired, fallback answered 363 cycles. | §12, `perf_clean_10min.json` |
| Provider failures seen | 2 upstream HTTP 503s ("overloaded") | §12 |
| LLM for a non-real-time task | Typed prompt → OpenRouter → valid `ScenarioRequest` → executed scenario (browser check 13) | `release_2026_10_06/browser_acceptance_final.txt` |
| Native OpenAI | 12 offline tests through the real SDK against a local stub. Live benchmark: `BLOCKED: OPENAI_API_KEY NOT CONFIGURED` | §14, `openai_live_single_request.json` |
| Defects found by the validation design | Stale hazards counted as LLM decisions. Panel showed LIVE LLM before any decision. Negative-age answers passed freshness after reset. All fixed and tested. | §13 |

**Tests**

| Run | Result |
|---|---|
| Complete suite, 2026-10-23 | 846 passed, 1 skipped, 1 failed (`test_packet_loss_is_causal_not_merely_counted`), 4 h 50 min |
| Focused, final tree, 2026-11-02 | V2X 25/25; all AI tests 157/157; realism + emergency + pedestrian (16 files) 213/213 |
| Browser, 2026-11-03 | **45/45** |
| Complete suite on the final tree | Started 2026-11-03 00:20, **in progress** |

## B10. Thesis contribution

> **A modular, reproducible urban V2X traffic simulation in which
> emergency-vehicle priority (in-lane corridor formation, route guidance
> and ETA-based signal preemption) is measurably effective while
> independently measured safety stays at zero events, together with an
> AI decision architecture that confines LLM output to three bounded,
> expiring, validated hooks behind a deterministic controller, and an
> empirical demonstration that a current hosted LLM is too slow for
> in-loop traffic advice, so the deterministic fallback must remain
> authoritative.**

Four sub-contributions can be defended separately:
1. **An emergency-priority model on single-lane roads.** It uses lateral
   pull-aside within the lane rather than lane changes, combined with
   preemption timed to the protected intervals.
2. **An "advisory-only" AI integration pattern.** Its components:
   - min()-composition, so the AI can only slow a vehicle;
   - evidence citation;
   - legality sets;
   - per-kind freshness;
   - hold budgets;
   - fallback on any failure;
   - a causal ledger.
   It comes with tests and a measured failure mode.
3. **A measurement methodology.** It combines:
   - independent outcome detectors;
   - identity-by-default subsystems;
   - archived-engine A/B;
   - counterfactual twins;
   - exposure-normalised V2X metrics.
4. **Honest negative and trade-off results.**
   - LLM latency.
   - The throughput cost of realism.
   - The fallback's over-yield regression.
   - Pre-corridor V2X not reducing travel time.

Avoid these claims: "solves autonomous driving"; "AI improves traffic
safety"; "validated against real traffic"; "real-time on commodity
hardware".

## B11. Chapter blueprint

Page allocations assume a ~55–60 page main text. Adjust them to your
institution's template.

The usual separate "Implementation" chapter is folded into chapters 4–7.
Each subsystem is described once, as design with its implementation,
instead of twice. Chapter 8 then holds the cross-cutting engineering
practice (testing, reproducibility).

### Chapter 1 — Introduction (4 pp)

- **Objective:** motivate the problem and state the RQs, scope and
  contribution.
- **Explain:**
  - Emergency response delay in urban traffic.
  - The promise of V2X.
  - The current pull toward LLM decision making.
  - Why safety must stay deterministic.
  - The thesis structure.
- **Project support:** `README.md`, this blueprint §B2–B4, §B10.
- **Figures/tables:**
  - A screenshot of the running app with an ambulance corridor
    (`final_2026_10_22/browser_2026_11_03/S2_queue_2_corridor_full.png`).
  - An RQ table.
- **Evidence:** none beyond 2–3 headline numbers as a preview.

### Chapter 2 — Background and related work (8 pp)

- **Objective:** give the reader the concepts the design depends on, and
  position the work.
- **Explain:**
  - V2X: the SAE J2735 message set (BSM, SPaT, MAP, PVM; EVA as in J2735;
    ICA); the ETSI ITS equivalents (CAM / DENM); DSRC / 802.11p vs
    C-V2X; packet delivery ratio, latency and message ageing.
  - Microscopic traffic simulation: car-following, gap acceptance; tools
    such as SUMO, Veins and CARLA, and why a custom engine was used here.
  - Signal control: fixed plans, minimum green, yellow / all-red
    clearance, emergency preemption.
  - Emergency corridor practice (e.g. the *Rettungsgasse*) and Finnish
    rules on yielding to emergency vehicles.
  - Perception: LiDAR, ground segmentation (RANSAC), clustering, Kalman
    tracking, Hungarian assignment.
  - LLMs in driving and traffic management: capabilities, latency,
    hallucination.
  - Safety architectures that pair an untrusted advanced controller with a
    trusted simple one: the Simplex architecture, runtime monitors /
    "safety shields". This is the most direct related work for RQ5.
- **Project support:** constants and citations already in code: MUTCD
  4D.17 minimum green in `intersection_manager.py`; J2735 10 Hz rates in
  `v2x_bus.py`.
- **Figures/tables:**
  - A table of the six message types (content, rate, range, receiver).
  - A related-tools comparison table.
- **Evidence:** literature only. Every source must be verified; see
  §D, item T2.

### Chapter 3 — Requirements and design principles (3 pp)

- **Objective:** turn the problem into requirements and state the
  principles that constrain every later design decision.
- **Explain:**
  - Functional requirements: two-way traffic, signals, pedestrians,
    emergency missions, V2X, perception, AI advisory, visualisation.
  - Safety requirements: no collisions, no red-light running, pedestrian
    protection, minimum green, all-red.
  - The **frozen safety rules** list (`ARCHITECTURE_AUDIT.md` §7).
  - Principles: deterministic real-time control; AI may only advise;
    identity by default; independent measurement; honest absence of data
    (`None`, never 0).
- **Project support:** `ARCHITECTURE_AUDIT.md`, `SUBSYSTEMS.md` intro,
  `AI_ARCHITECTURE.md` §2.
- **Figures/tables:**
  - A requirements table (ID, requirement, verified by — test or tool).
  - The "what must never happen and why it cannot" table, adapted from
    `AI_ARCHITECTURE.md` §2.
- **Evidence:** traceability from each requirement to a test file.

### Chapter 4 — System architecture (5 pp)

- **Objective:** give a whole-system view and the order of execution
  within a tick.
- **Explain:**
  - The single authoritative map and its derived indexes (lane → crossings
    and stop lines).
  - The engine, intersection manager, V2X bus, AI stack, safety detectors
    and metrics.
  - The tick order: the engine moves, then the bus transmits, then
    perception sweeps, then the runtime decides, then the executor
    writes. The engine applies decisions on the next tick, which gives a
    one-tick latency by design.
  - The FastAPI server and its fixed-timestep loop (60 Hz; it falls behind
    rather than enlarging dt).
  - The API surface.
  - The 2D Canvas renderer and its layers.
- **Project support:** `server.py`, `src/road_network.py`,
  `src/simulation_engine.py`, `src/ai/stack.py`, `static/js/rendering/`.
- **Figures/tables:**
  - The architecture diagram (§C1).
  - A tick-sequence diagram.
  - The map-to-screen pipeline (from `README.md`).
  - An endpoint table.
  - A map figure with the junctions and crossings labelled.
- **Evidence:** map statistics (§B5); the identity A/B result as proof
  that the layering holds.

### Chapter 5 — Traffic behaviour model (6 pp)

- **Objective:** explain how vehicles and pedestrians move and why the
  movement is safe.
- **Explain:**
  - The vehicle state: lane fraction plus lateral offset.
  - The multiplicative-factor speed model (`min` / product of signal,
    following, pedestrian, ICA, EVA, junction-entry, crossing-gate and
    turn factors), with accelerations limited and decelerations not (and
    why).
  - The stop-line swept-interval guard (the tick-rate defect from
    `PASS_2026_09_22.md` §1).
  - Yellow commit logic.
  - Junction entry blocking, deadlock arbitration and the wait-for graph.
  - Turn arcs: Bezier, arc-length LUT, curvature-limited speed.
  - Indicators.
  - The arc-stall recovery ladder, including the last resort.
  - Pedestrians: sidewalk polylines, kerb-to-kerb crossings, the
    path-projected hazard factor (K1).
  - Weather as margin-only effects.
- **Project support:** `src/simulation_engine.py`,
  `src/vehicle_kinematics.py`, `src/intersection_manager.py`,
  `src/conditions/weather.py`, `src/safety/pedestrian_conflict.py`.
- **Figures/tables:**
  - A speed-factor composition diagram.
  - A turn-arc geometry figure (before: 8.5 m of progress; after:
    arc-length).
  - The arc-recovery ladder flowchart (`PASS_2026_10_16.md` §11).
  - Signal timing policy table.
  - A pedestrian state machine.
- **Evidence:** the RQ3 results belong in Chapter 9, but cite the defects
  that motivated each mechanism here (heading snap 21.9°/tick; K1 172
  under-yields).

### Chapter 6 — V2X communication and emergency-vehicle priority (7 pp)

- **Objective:** describe how messages are produced and delivered, and
  how they change behaviour, focusing on the ambulance.
- **Explain:**
  - Message generation from engine state at J2735 rates.
  - The channel model: radio vs 70 m perception awareness, loss per
    10 Hz attempt, a 0.3 s hold, latency, ageing, weather.
  - The two channels: the engine's own channel for behaviour, and the bus
    with its own random stream for consumers.
  - The causal ledger.
  - Which message types are *behaviourally* gated:
    - EVA: range and loss.
    - ICA: range only.
    - SPaT and PVM: credited, with the confound stated, because signals
      and pedestrians are visible without radio.
  - The emergency mission: dispatch, route guidance, outcome
    arrived / timeout / lost, and the watchdog.
  - `_emergency_relation` (ahead within 120 m, oncoming within 80 m),
    pull-aside planning, the ambulance corridor offset (≤ 2.6 m),
    passability (≥ 0.5 m gap), and yield termination and recovery.
  - Preemption: the ETA rule (≤ 13.5 s, ≤ 200 m) and the state machine
    REQUEST → VALIDATE → TRANSITION → ACTIVE → RECOVERY with minimum
    green.
  - The zebra interlock and its fix.
  - The `EmergencyObserver` (necessary vs unnecessary stops).
  - The ICA range inconsistency found (60 m display vs 100 m acted).
- **Project support:** `src/v2x_bus.py`, `src/v2x_channel.py`,
  `src/v2x_events.py`, `src/simulation_engine.py` (emergency functions),
  `src/intersection_manager.py`, `src/safety/emergency_observer.py`,
  `src/experiments/corridor.py`.
- **Figures/tables:**
  - The V2X data-flow diagram (§C2).
  - The preemption state diagram.
  - A corridor sequence figure (screenshots S1/S2: indicators → pull-aside
    → pass → recovery).
  - A message parameter table (rate, range, gating).
- **Evidence:** a ledger example; browser checks S1–S6.

### Chapter 7 — Perception, prediction and the AI decision layer (7 pp)

- **Objective:** show exactly how AI participates and why it cannot
  endanger the simulation.
- **Explain:**
  - Simulated LiDAR (32 channels, 0.5°, 60 m, noise and dropout, and what
    is not modelled).
  - The detector: background subtraction, clustering, roof-strip merge,
    partial-view classification.
  - The tracker (CV Kalman, Mahalanobis gate, Hungarian assignment) and
    map association.
  - Fusion with BSM / EVA / PVM, and phantom-fragment suppression.
  - The kinematic predictor.
  - The context schema `keskustori.ai_context.v1` (~15 KB, hashed).
  - Policies: LLM (system prompt, schema in prompt, JSON extraction) and
    the fallback rules R1–R5.
  - The closed decision schema.
  - The validator: evidence ids, legality, minimum speed factor 0.10,
    hold budget 8 s / 20 s, route window 70–200 m, freshness 1 / 2 / 5 /
    5 s, context hash match.
  - The executor's three hooks.
  - The ledger chain AI_PERCEPTION → … → ACTION_RESULT.
  - Runtime modes: sync, async, replay; budget, 429 back-off,
    `skipped_busy`.
  - The provider abstraction: OpenRouter, OpenAI, Anthropic, local, Null,
    Mock.
  - The separate NL-scenario path (prompt → ScenarioRequest).
  - UI truthfulness: the pill shows LIVE LLM only when an LLM decision
    was executed.
- **Project support:** `src/perception/*`, `src/ai/*`,
  `src/safety/ai_validator.py`, `static/js/ai-panel.js`.
- **Figures/tables:**
  - The AI pipeline diagram (§C3).
  - The validator decision table.
  - The fallback rule table.
  - A decision-record example (`AI-00062`).
  - An AI panel screenshot.
- **Evidence:** perception quality table; defects found by the validator
  design.

### Chapter 8 — Evaluation method (4 pp)

- **Objective:** make the results reproducible and trustworthy.
- **Explain:**
  - DSR evaluation.
  - The test strategy: unit / integration / scenario / soak / browser.
  - Independent detectors and their definitions:
    - under-yield;
    - over-yield (hard / soft);
    - near-miss RAW / HAZARDOUS;
    - overlap (SAT);
    - necessary stop.
  - Seeds and populations.
  - Archived-engine A/B; counterfactual twins.
  - Exposure-normalised metrics.
  - Statistical treatment: seed spread, `within_noise`, Mann-Whitney AUC.
    Add a Wilcoxon signed-rank test over the 12 paired dispatches.
  - Threats to validity (internal: a single map, unbounded deceleration,
    and so on).
- **Project support:** `src/experiments/`, `tools/`, `tests/`,
  `conftest.py`, `docs/AI_ACCEPTANCE.md`.
- **Figures/tables:**
  - The experiment matrix (§B8).
  - A metric definition table (§B7).
  - The test inventory by area.

### Chapter 9 — Results (9 pp)

- **Objective:** answer each RQ with numbers.
- **Structure:**
  - 9.1 Safety across all experiments.
  - 9.2 RQ2 emergency priority (E2–E4).
  - 9.3 RQ3 realism and its cost (E7).
  - 9.4 RQ1 V2X (E6).
  - 9.5 RQ5 AI containment (E8, tests).
  - 9.6 RQ4 LLM latency (E9).
  - 9.7 Performance and browser acceptance (E10, E11).
- **Figures/tables:**
  - A per-dispatch arrival-time bar chart (before / after, 12
    dispatches).
  - A box plot of per-encounter yield share (ideal vs 70 %).
  - A heading-snap / pose-jump before–after table.
  - The near-miss category stacked bar.
  - An LLM latency strip plot against freshness-limit lines (1 / 2 / 5 s).
  - The safety-row table.
- **Evidence:** §B9, with the final-engine re-runs from §D.

### Chapter 10 — Discussion (4 pp)

- **Objective:** interpret the results, their trade-offs and validity.
- **Explain:**
  - Realism cost vs plausibility (−24 % turns).
  - Near-miss growth vs hazardous episodes.
  - Why pre-corridor V2X could not cut travel time, and what changed.
  - The fallback over-yield regression and its cause.
  - ETA preemption subsuming the AI's main measured benefit.
  - What LLMs are and are not suited for here: strategic,
    scenario-interpretation and offline-analysis tasks, not
    sub-second advice.
  - The limitations L1–L13.
  - Generalisability: a single map, one lane per direction, all vehicles
    equipped.

### Chapter 11 — Conclusion and future work (2 pp)

- **Objective:** answer the research problem and list future work.
- **Future work** (already identified in docs; none of it is needed for
  submission):
  - A lower-latency or local model for in-loop advice.
  - An RSU queue broadcast so congestion routing can work.
  - Bounded deceleration with braking-distance-aware yielding.
  - Perception closing the loop into traffic behaviour.
  - A real annotated LiDAR scan.
  - Multi-lane roads and lane changes.
  - Channel-gated preemption (EVA / SRM → controller).
  - Partial V2X penetration.
  - A continuous recovery for the last-resort arc case.

**Appendices** (not counted in the page total):
- Reproduction commands (from `PASS_2026_10_16.md` §9).
- The full metric tables.
- The decision schema.
- The test inventory.

---

# C. Implementation blueprint

## C1. System architecture diagram

```mermaid
flowchart TD
    subgraph IN["Inputs"]
        MAP["Authoritative map<br/>data/maps/keskustori.json"]
        PROMPT["Prompt / API / demo scene"]
    end

    MAP --> RN["RoadNetwork<br/>src/road_network.py<br/>lanes, junctions, stop lines, crossings"]
    PROMPT --> SI["ScenarioInterpreter<br/>LLM or deterministic PromptParser"]
    SI --> SR["ScenarioRequest<br/>closed pydantic schema"]
    SR --> SM["ScenarioManager<br/>validated request to engine calls"]

    subgraph RT["REAL-TIME CONTROL: deterministic, every 60 Hz tick"]
        ENG["SimulationEngine<br/>vehicles, pedestrians, turns, corridor"]
        RULES["Deterministic safety rules<br/>stop-line guard, pedestrian hazard,<br/>following, crossing gate, deadlock arbitration"]
        IM["IntersectionManager<br/>phases, 7 s min green, yellow, all-red,<br/>preemption state machine"]
        CH["Engine V2XChannel<br/>awareness: range, loss, latency, age"]
        ENG --- RULES
        ENG <--> IM
        ENG <--> CH
    end

    RN --> ENG
    SM --> ENG

    ENG --> BUS["V2XMessageBus<br/>BSM SPaT MAP PVM EVA ICA<br/>same channel config, own RNG"]
    ENG --> LID["Simulated LiDAR<br/>RSU + ambulance roof"]

    subgraph AI["AI ADVISORY LAYER: asynchronous, optional, never authoritative"]
        PER["Perception<br/>detector, Kalman tracker, map association"]
        CTX["ContextBuilder<br/>tracks + delivered V2X + map, hashed"]
        PRED["Predictor<br/>kinematic, 0.5 to 5 s, conflicts"]
        POL{"Policy for this cycle"}
        LLM["LLMPolicy<br/>OpenRouter / OpenAI / Anthropic / local"]
        FB["FallbackPolicy<br/>deterministic rules R1 to R5"]
        SCH["Schema validation<br/>parse_decision"]
        VAL["Safety validation<br/>evidence ids, legality, bounds, hold budget"]
        FRS["Freshness check<br/>speed 1 s, priority 2 s, route 5 s"]
        EXE["EngineExecutor<br/>bounded, expiring registries"]
        LED["AILedger<br/>perception to action result"]
    end

    LID --> PER --> CTX
    BUS --> CTX
    CTX --> PRED --> POL
    POL -->|provider ready| LLM
    POL -->|no provider, busy, budget, error| FB
    LLM --> SCH
    FB --> SCH
    SCH --> VAL --> FRS
    SCH -. malformed .-> FB
    VAL -. unsafe .-> FB
    FRS -. stale .-> FB
    FRS -->|accepted items| EXE
    EXE -->|"next tick, as one more min() term:<br/>slow only, priority request, legal turn"| ENG
    VAL --> LED
    EXE --> LED

    subgraph MON["INDEPENDENT MEASUREMENT: read-only"]
        SC["SignalComplianceDetector"]
        PC["PedestrianConflictDetector"]
        EO["EmergencyObserver"]
        VL["V2XEventLog causal ledger"]
        MET["Metrics"]
    end

    ENG --> SC & PC & EO & VL
    SC & PC & EO & VL --> MET

    subgraph UI["SERVER AND BROWSER"]
        SRV["server.py FastAPI<br/>/api/state, /api/metrics, /api/ai/*, /api/demo/*"]
        WEB["2D Canvas map layers<br/>indicators, beacon, V2X overlay,<br/>AI panel, perception overlay"]
    end

    MET --> SRV
    LED --> SRV
    ENG --> SRV
    SRV --> WEB
```

What the diagram must make clear in the thesis:
- The AI path's only arrow into the engine goes through the executor's
  bounded registries. Those registries are read on the next tick as one
  more term in the engine's `min()`.
- The AI layer has no path to vehicle positions, signals, spawning or
  speed increases.
- Every failure arrow ends at the deterministic fallback.

## C2. V2X data-flow diagram

```mermaid
flowchart LR
    subgraph S["Senders: built from engine state"]
        V["Vehicle"]
        A["Ambulance on mission"]
        SG["Signal controller"]
        RSU["Map / RSU"]
        P["Pedestrian"]
        J["Junction conflict detector"]
    end

    V -->|BSM 10 Hz, 80 m| CHN
    A -->|EVA 10 Hz, 200 m| CHN
    SG -->|SPaT 10 Hz| CHN
    RSU -->|MAP 1 Hz| CHN
    P -->|PVM 10 Hz| CHN
    J -->|ICA 10 Hz, 100 m effective| CHN

    subgraph CHN["Channel: src/v2x_channel.py"]
        RNG["Range: radio range with V2X,<br/>70 m perception range without;<br/>weather scales perception strongly"]
        LOSS["Packet loss: one draw per 10 Hz attempt,<br/>delivery holds awareness 0.3 s"]
        LAT["Latency, jitter, message age"]
        RNG --> LOSS --> LAT
    end

    CHN --> R1["Vehicles ahead in lane, 120 m;<br/>oncoming, 80 m"]
    R1 --> B1["Indicator, then pull aside to kerb,<br/>slow; return when strip is clear"]

    CHN --> R4["Lower-priority vehicle<br/>of a conflicting pair"]
    R4 --> B4["ICA yield factor<br/>(range-gated)"]

    CHN --> R5["Vehicles near a crossing"]
    R5 --> B5["Pedestrian yield credited to PVM<br/>(engine yields without radio too)"]

    CHN --> R6["Approaching vehicles"]
    R6 --> B6["Stop at red credited to SPaT<br/>(signal is visible without radio)"]

    CHN --> BUSIN["Bus inboxes: RSU, ambulance,<br/>route-deciding vehicles"]
    BUSIN --> CTXN["AI context"]
    CTXN --> B7["Fallback or LLM advice:<br/>R2 prepare-to-stop from SPaT,<br/>R3 priority from EVA,<br/>R5 routing from BSM queues"]

    A -. "engine-side request, NOT radio-gated:<br/>ETA to stop line within 13.5 s, 200 m max" .-> PRE["IntersectionManager preemption<br/>REQUEST, VALIDATE, TRANSITION,<br/>ACTIVE, RECOVERY; min green 7 s,<br/>yellow 4 s, all-red 2.5 s"]
    PRE --> B8["Ambulance approach turns green<br/>after protected intervals"]

    B1 & B4 & B5 & B6 --> LEDG["V2XEventLog: sender, receivers,<br/>distance, speed before and after"]
```

How each message actually gates behaviour. The thesis must state this
precisely.

| Message | Sender | Behavioural consequence | Gated by channel? |
|---|---|---|---|
| EVA | Ambulance | Yield, pull-aside, corridor; cross traffic eases | **Range and loss** (`has_current_message`) |
| ICA | Junction conflict detection | Loser of a predicted conflict slows | **Range only** (`awareness_range_m`) |
| SPaT | Signal | Ledger credits braking at red; AI R2 uses it | No. Vehicles brake for signals regardless (stated confound). |
| PVM | Pedestrian | Ledger credits pedestrian yields | No. Pedestrian rules do not depend on radio. |
| BSM | Vehicle | AI context fusion; routing evidence (R5) | Only for the AI's inbox |
| MAP | RSU | Topology in AI context | Only for the AI's inbox |
| Preemption | Ambulance → controller | Signal priority | **No**: engine-side request (L8) |

## C3. AI architecture

**Hierarchy.**

```
REAL-TIME CONTROL  = deterministic SimulationEngine + IntersectionManager
                     + deterministic safety rules           (every tick, always)
AI                 = advisory decision support                (2 Hz + event
                     triggers; async with a model)
```

**Pipeline.**

```
Perception -> Prediction -> Context -> LLM (async) or deterministic fallback
  -> Decision schema (parse_decision: closed pydantic model, unknown fields rejected)
  -> Safety validator (evidence exists, vehicle known and connected, action legal,
                       factor >= 0.10 of free speed, hold budget, route window,
                       priority only for an emergency vehicle on mission)
  -> Freshness (age vs MAX_AGE_S: speed 1 s, priority 2 s, route 5 s, hazard 5 s;
                context hash must match; context ahead of clock rejected)
  -> Executor (three hooks, registries expire <= 4 s)
  -> Ledger  (AI_PERCEPTION -> AI_PREDICTION -> AI_DECISION -> SAFETY_VALIDATION
              -> ACTION_APPLIED -> ACTION_RESULT)
```

**Fallback takes the cycle when the LLM answer is:**

| LLM outcome | Mechanism | Counter |
|---|---|---|
| Late | Validator age check, or the worker drops a job queued longer than the timeout | `stale_llm`, `queue_expired` |
| Malformed | `extract_json_object` / `parse_decision` fails | `malformed_output` |
| Unsupported action | Not in the schema; rejected on parse | parse error |
| Unsafe | Validator REJECTS every item | `rejected_llm` |
| Based on stale or mismatched context | Context-hash and age check | `stale_llm` |
| Provider failure | 503, 429 (back-off to Retry-After or 60 s), timeout, auth error, budget exhausted | `provider_state` |

**What the AI can do** (only these three, all bounded):
1. Slow a vehicle. The advisory is one more term in a `min()`, so it can
   never raise speed.
2. Request signal priority for an emergency vehicle on a mission. The
   request goes through the controller's own state machine with minimum
   green.
3. Prefer one of the engine's own legal turns. It is locked 75–120 m out
   and ignored if no longer legal.

**What the AI cannot do:**
- move, spawn or remove a vehicle;
- raise a speed;
- set a signal;
- bypass a red light, collision rule or pedestrian rule;
- act in the tick it reasoned about.

**Evidence to present.**
- **Proven (2026-10-06):** OpenRouter connectivity → a real Nemotron
  answer → parse → schema → ACCEPTED → applied → result. Decision
  `AI-00062`, 95.4 s, controlled synchronous run.
- **Live, asynchronous:** answers took 12.7 s, 16.1 s and up to 169 s.
  All were stale against 1 / 2 / 5 s. The fallback decided 363 of 366
  answered cycles in a 10-minute run. The 3 the counter attributed to the
  LLM were the stale-hazard bug, since fixed: no stale action ever
  reached the engine.
- **Interpretation:** this is a property of the model/provider
  combination, not a validator defect. The freshness limits were not
  relaxed to make the LLM look usable.
- **Native OpenAI (gpt-6-luna):** implementation and offline tests only.
  Configuration, `reasoning_effort` handling, service-tier recording,
  explicit-provider routing and the benchmark tool are done. **No live
  latency exists.** The thesis must label it work in progress and make no
  claim about whether it meets the freshness limits.
- **Anthropic provider:** implemented and tested against a stand-in
  client. Never run live in the recorded evidence.

## C4. Thesis topic → code → evidence map

| Thesis topic | Implementation module/file | Responsibility | Evidence / tests |
|---|---|---|---|
| **Road network** | `data/maps/keskustori.json` | Single source of map truth: 16 roads, 32 lanes, 18 junctions, 18 signals, 32 sidewalks, 44 crossings, 23 spawns | `tools/verify_geometry.py`, `audit_signal_geometry.py`, `audit_sidewalks.py` |
| | `src/road_network.py` | Load the map; derive crossing kerb points, lane → crossings, lane → stop lines (13 m setback); sidewalk paved segments | `test_geometry_and_lifecycle.py`, `test_signal_stopline.py`, `test_sidewalk_termini_and_signal_plans.py`, `test_pedestrian_placement.py` |
| **Simulation engine** | `src/simulation_engine.py` (11.8 k lines) | 60 Hz tick: vehicles, pedestrians, factor-based speed, collisions, deadlock arbitration, emergency logic, realism | `test_traffic_flow.py`, `test_stress_invariants.py`, `test_intersection_progression.py`, `test_turn_commit_interlock.py` |
| **Signals** | `src/intersection_manager.py` | Phase clock, `SignalTimingPolicy` (min green 7 s, max 60 s, queue extension), preemption state machine | `test_emergency_preemption.py`, `test_signal_compliance_hard.py`, `tools/verify_signal_phasing.py` |
| | `src/safety/signal_compliance.py` | Independent red-light detection from stop-line crossings | `test_signal_compliance_detector.py` |
| **Emergency vehicles** | `simulation_engine.py`: `spawn_emergency_response`, `_emergency_guided_movement`, `_emergency_requests_preemption` | Mission, route guidance, ETA preemption (≤ 13.5 s, ≤ 200 m) | `test_emergency_mission.py`, `test_emergency_priority.py`, `test_emergency_priority_routing.py`, `tools/emergency_arrival_sweep.py` |
| | `_emergency_relation`, `_plan_pull_aside`, `_plan_corridor`, `_passable_by_emergency`, `_return_is_clear` | Corridor: who yields, pull-aside to kerb, ambulance offset ≤ 2.6 m, pass at ≥ 0.5 m gap, recovery | `test_driving_realism.py`, `test_emergency_exit_corridor.py`, `tools/browser_corridor.py` S1–S5 |
| | `_stationary_corridor_step`, `_emergency_crossing_blocker` | Zebra-interlock fix | `test_driving_realism.py` §G, `tools/zebra_interlock_trace.py` |
| | `src/safety/emergency_observer.py` | Classify each ambulance stop as necessary or unnecessary from geometry alone | `test_emergency_observer.py` |
| | `src/experiments/corridor.py`, `emergency_exit.py` | Scripted scenes (queue, moving, turn_left/right, zebra) | `/api/demo/corridor`, `tools/realism_metrics.py` |
| **Vehicle realism** | `src/vehicle_kinematics.py` | Bezier arc-length LUT, `arc_rate_scale`, turn handles, quintic lateral profile, curvature speed | `test_driving_realism.py`, `test_no_teleportation.py` |
| | `_turn_speed_factor`, `_turn_entry_yield_factor` | Corner speed 3–9 m/s (U-turn 2.5); hold short while a committed arc conflicts | `realism_health.py` |
| | `_update_indicator`, `_planned_turn_indicator`, `_start_lateral_maneuver` | Indicators: 30 m / 4 s before a turn, 1 s before a lateral move, 1.5 Hz blink | browser S3/S4 |
| | `_rollback_unstarted_turn`, `_arc_stall_recover`, `_arc_stall_reverse` | Arc-stall ladder: rollback → pedestrian wait → back up → bounded drop → last resort after 30 s (counted) | `tools/arc_release_census.py`, `test_no_teleportation.py` |
| **Pedestrians** | `simulation_engine.py` pedestrian update, `_pedestrian_hazard_factor`, crossing gate | Sidewalk walking, kerb waiting, crossing; path-projected vehicle yielding | `test_pedestrians.py`, `test_pedestrian_routes.py`, `test_pedestrian_hazard.py`, `test_crossing_clearance.py`, `test_turning_pedestrian_safety.py` |
| | `src/safety/pedestrian_conflict.py` | Independent under-/over-yield detector (route-aware) | `test_pedestrian_conflict.py`, `test_over_yield_definition.py` |
| **V2X** | `src/v2x_bus.py` | BSM / EVA / SPaT / PVM / ICA at 10 Hz, MAP at 1 Hz, from engine state; per-receiver delivery; inboxes | `test_prediction_v2x_context.py`, `test_ica_conflict.py` |
| | `src/v2x_channel.py` | `ChannelConfig`: range, loss, latency, ageing, per-type switches; radio vs perception awareness | `test_v2x_channel.py` (25 tests, including per-encounter packet loss) |
| | `src/v2x_events.py` | Causal ledger: trigger → receivers → measured responses | `test_v2x_causality.py`, `test_v2x_causal_chains.py`, `test_v2x_behaviour_change.py`, `tools/prove_v2x_event.py` |
| **Perception** | `src/perception/lidar_sensor.py`, `detector.py`, `tracker.py`, `association.py`, `system.py`, `evaluation.py` | Ray-cast LiDAR, detection from points, Kalman / Hungarian tracking, lane / crossing association, scoring | `test_perception_lidar.py`, `test_perception_tracking.py`, `tools/perception_eval.py` |
| | `src/lidar/*`, `src/sensors/*` | Offline point cloud → candidate map; sensor uncertainty models | `test_lidar_*.py`, `test_sensors.py`, `tools/verify_lidar_pipeline.py` |
| **Prediction** | `src/ai/predictor.py` | Lane-following / crossing / CV prediction at 0.5–5 s, Gaussian confidence, conflicts | `test_prediction_v2x_context.py` |
| **AI context** | `src/ai/context_builder.py` | Tracks + delivered V2X + map; fusion; fragment suppression; `context_hash` | `test_prediction_v2x_context.py` |
| **AI providers** | `src/ai/provider.py` | `AIProvider` → Null, Mock, Anthropic, OpenAI-compatible, OpenRouter, native OpenAI; error categories; JSON extraction; budget, back-off | `test_ai_provider_live_path.py`, `test_ai_openrouter.py` (stub), `test_ai_openai.py` (stub), `tools/ai_provider_diagnose.py`, `tools/ai_openai_benchmark.py` |
| | `src/ai/llm_policy.py`, `fallback_policy.py` | System prompt + schema; deterministic rules R1–R5 | `test_ai_decision_safety.py` |
| **AI validation** | `src/ai/decision_schema.py` | Closed decision schema, `parse_decision` | `test_ai_decision_safety.py` (13 malformed variants) |
| | `src/safety/ai_validator.py` | Evidence, legality, bounds, hold budget, freshness, context match | `test_ai_decision_safety.py`, `test_ai_runtime.py` |
| **AI execution** | `src/ai/executor.py` | Write the bounded, expiring registries the engine hooks read | `test_ai_engine_integration.py` |
| | `src/ai/runtime.py`, `stack.py` | Cadence, triggers, sync / async / replay, fallback routing, reset clock | `test_ai_runtime.py`, `tools/ai_identity_ab.py`, `ai_ab.py`, `ai_scenarios.py` |
| | `src/ai/ledger.py` | Decision records and the causal chain | `test_ai_engine_integration.py` |
| **NL scenarios** | `src/ai/scenario_interpreter.py`, `schemas.py`, `src/prompt_parser.py`, `src/scenario_manager.py` | Prompt → validated `ScenarioRequest` → engine calls | `test_ai_scenario.py`, `test_scenario_population.py`, `tools/prove_ai_provider.py` |
| **Weather / experiments** | `src/conditions/weather.py`, `src/experiments/*` | Margin-only weather effects; seeded condition × seed matrices | `test_weather.py`, `test_experiments.py`, `tools/run_experiments.py` |
| **Frontend** | `static/index.html`, `static/js/rendering/` (core, adapters, 12 layers) | 2D Canvas map, roads at 8.5 m, vehicles at physical size, interpolation, indicator lamps, emergency beacon, V2X overlay | `tools/browser_corridor.py`, `browser_acceptance.py`, `check_viewport.py` |
| | `static/js/ai-panel.js`, `ai-perception-renderer.js` | AI status pill (LIVE LLM only when executed), provider / model rows, "DETERMINISTIC · always in control", perception overlay | `tools/browser_ai_pill_states.py`, `browser_ai_status_rows.py`, browser P1–P7 |
| **Server** | `server.py` (FastAPI) | 60 Hz fixed-step loop; `/api/state`, `/api/metrics`, `/api/road-network`, `/api/ai/*`, `/api/perception`, `/api/v2x/*`, `/api/emergency/*`, `/api/demo/*`, `/api/lidar/*`, `/api/weather`, `/api/experiments/*`, `/api/scenario/*` | `test_api_subsystems.py`, `test_state_payload.py`, `test_lidar_api.py` |
| **Testing** | `tests/` (56 files), `conftest.py` (blocks `.env`), `pytest.ini` | Unit → integration → scenario → soak | `final_2026_10_22/full_suite_*.txt`, `focused_2026_11_02/` |
| | `tools/` (102 scripts) | Measurement, A/B, census, trace, browser acceptance | `artifacts/` |
| | `attic/` | Archived pre-change engines for A/B | used by every before/after table |

## C5. Implementation status

| Component | Status | Implementation | Evidence | Remaining work |
|---|---|---|---|---|
| Map | DONE | `keskustori.json`, `road_network.py` | geometry and audit tools, tests | None. State in the thesis that it is hand-authored. |
| Traffic engine | DONE | `simulation_engine.py` | 6-seed safety row all zero | None (L6, L7 are limitations) |
| Signals | DONE | `intersection_manager.py` | min green 0.80 → 7.02 s; 0 red-light violations | Optional min-green trade-off run (E4) |
| Vehicles | DONE | engine + `vehicle_kinematics.py` | `realism_health.py` | — |
| Pedestrians | DONE | engine, `pedestrian_conflict.py` | K1 14 → 0; 0 under-yields on 6 seeds | — (pedestrians walk round vehicles only while crossing: L3 cause) |
| Emergency corridor | DONE | corridor functions, zebra fix | arrival −24.7 %, stopped 35.98 → 14.35 s | — (L13, near-miss margin noted) |
| Signal preemption | DONE / LIMITATION | ETA rule + state machine | first request 6.53 → 0.22 s | Not channel-gated (L8): document it, do not build |
| Indicators | DONE | engine + renderer | 5/5 turns; browser S3/S4 | — |
| Smooth turns | DONE / LIMITATION | arc-length LUT, recovery ladder | snaps 8 447 → 2; jumps 67 → 2 | 2 last-resort releases remain (L3): document |
| V2X | DONE | bus, channel, ledger | per-encounter 0.998 vs 0.603 | Re-run condition matrix on the final engine (E6) |
| Perception | DONE (simulated) | `src/perception/*` | recall 99.4 %, precision 100 % | — (L10) |
| Prediction | DONE / LIMITATION | `predictor.py` | median errors 1.4 / 3.7 / 6.0 m | Signal-unaware (L9): document |
| AI context | DONE | `context_builder.py` | ~15 KB, 4.8 ms, hashed | — |
| AI validator | DONE | `ai_validator.py`, `decision_schema.py` | 157 AI tests pass; 3 defects found and fixed | — |
| OpenRouter | DONE / LIMITATION | `OpenRouterProvider` | `AI-00062` end to end; 12.7–169 s latency | — (L1) |
| OpenAI provider | IN PROGRESS | native OpenAI path, benchmark tool | 12 offline tests; live benchmark BLOCKED | Live run only if a key is available. Otherwise report as WIP. |
| Anthropic provider | IN PROGRESS | `AnthropicProvider` | stub-client tests only | None required. Mention it as implemented and untested live. |
| Fallback | DONE | `fallback_policy.py` | identity A/B; fallback A/B | Re-run A/B on the final engine (E8) |
| Frontend | DONE | 2D Canvas layers, AI panel | browser 45/45 | Optional: remove the stale "Three.js" comments |
| Tests | IN PROGRESS | 56 files | last complete run 846 / 1 / 1; focused runs all pass | Finish the full run on the final tree (running) |
| Version control | IN PROGRESS | branch `wip/realism-pass` | 15 modified + 5 untracked files | Commit and tag the evaluated tree |
| Performance | LIMITATION | fixed-step loop | ~30 Hz live with AI under load | Idle-machine measurement (E10) |
| Documentation | IN PROGRESS | `docs/` engineering reports | 12 docs | Thesis text not started |

---

# D. Thesis work plan

## D1. Software and evidence work (genuine remaining items only)

In priority order. Items 1–2 block the results chapter. Items 3–5 are
experiment runs with existing tools, not new code.

| # | Task | Why | How |
|---|---|---|---|
| S1 | **Let the running full suite finish. Record the result.** | No complete green run exists on the final tree | `final_2026_10_22/full_suite_2026_11_03.txt`. If it is not 0 failures, fix or document before quoting. |
| S2 | **Commit and tag the evaluated tree** | All final evidence comes from uncommitted code. The thesis needs a citable version (tag, commit hash). | Commit on `wip/realism-pass`, merge to `main`, tag e.g. `thesis-eval-v1` |
| S3 | **Re-run the V2X condition matrix on the final engine** (baseline / v2x / v2x_lossy, clear + fog, ≥ 5 seeds), including ambulance arrival | The only V2X on/off and fog results are pre-corridor. Their key finding ("V2X does not reduce travel time") may no longer hold, and RQ1 needs a current answer. | `tools/run_experiments.py`. Optional perception-range sweep 40–120 m (L11). |
| S4 | **Re-run the AI identity and fallback A/B on the final engine** (6 seeds) | ETA preemption now does in the engine what the fallback's R3 did. The AI's measured benefit may have changed or vanished. RQ5 also needs a current identity proof. | `tools/ai_identity_ab.py`, `tools/ai_ab.py`, optionally `ai_scenarios.py` |
| S5 | **Idle-machine tick-rate measurement** of the final engine, with and without the AI stack | No performance figure exists for the final engine | `tools/tickrate_ab.py`, nothing else running |
| S6 | Optional: OpenAI live benchmark | Gives RQ4 a second provider. Only if a key is available. | `ai_openai_benchmark.py --requests 1 --tiers standard`, then `--requests 5`, then `--tiers standard fast` |
| S7 | Optional: min-green trade-off (E4) | Quantifies the safety-vs-response trade-off flagged in `THESIS_EVALUATION.md` | `SignalTimingPolicy(minimum_green_s=0.5)` vs 7.0 |
| S8 | Optional: statistics on existing data | Wilcoxon signed-rank over the 12 paired dispatches; seed spread for the six-seed tables | a small script over `six_seed/*.json` and the pre-realism `ab/` JSON |

The known limitations (L3, L4, L6, L8, L9, L13) are **not** listed as
work. They are documented and belong in the Discussion chapter. Fixing
them would reopen frozen safety logic close to submission.

## D2. Thesis writing work

In priority order.

| # | Task | Notes |
|---|---|---|
| T1 | Agree the title, RQs and scope with the supervisor | Use Section A. Ask specifically whether to keep RQ3. |
| T2 | **Literature review** (Chapter 2) | Collect and *verify* sources. Candidate topics: SAE J2735 and ETSI ITS messages; IEEE 802.11p / C-V2X; SUMO, Veins, CARLA; emergency vehicle preemption studies; emergency corridor practice and Finnish traffic law on yielding; Kalman / Hungarian / RANSAC basics; LLMs for autonomous driving and traffic management; the Simplex architecture and runtime safety monitors. For methodology: Hevner et al. (2004) and Peffers et al. (2007). The names here are pointers, not verified citations. |
| T3 | Methodology chapter (Ch. 8 + DSR framing in Ch. 1) | §B6–B7. No user studies. |
| T4 | Architecture diagrams | Render §C1, §C2 and the AI pipeline from Mermaid to vector figures. Add a tick-sequence diagram, the preemption state diagram and the arc-recovery flowchart. |
| T5 | Requirements and design chapter (Ch. 3) | Requirements → test traceability table. Frozen rules. "What must never happen" table. |
| T6 | Implementation chapters (Ch. 4–7) | Use §C4 as the skeleton. Pick screenshots from `final_2026_10_22/browser_2026_11_03/`. |
| T7 | Experiment presentation | §B8 matrix. Write it after S3–S5, so every table is final-engine. |
| T8 | Results chapter (Ch. 9) | §B9 plus the S1, S3–S5 outputs. Make the charts listed under Ch. 9. |
| T9 | Discussion (Ch. 10) | Trade-offs, the AI's role, validity threats, L1–L13. |
| T10 | Limitations section | L1–L13, each with its evidence. |
| T11 | Conclusion and future work (Ch. 11) | Answer each RQ in one paragraph. List future work. |
| T12 | Introduction and abstract (write last) | Abstract in English, plus Finnish (*tiivistelmä*) if your institution requires it. |
| T13 | Appendices and proofreading | Reproduction commands, schema, metric definitions. Check every number against its artifact. |

**Suggested order:** T1 → S1/S2 → T2 in parallel with S3–S5 → T4–T6 →
T7–T8 → T9–T11 → T12–T13.

---

## References to verify before citing

- Hevner, A. R., March, S. T., Park, J., & Ram, S. (2004). Design science
  in information systems research. *MIS Quarterly*, 28(1), 75–105.
- Peffers, K., Tuunanen, T., Rothenberger, M. A., & Chatterjee, S. (2007).
  A design science research methodology for information systems research.
  *Journal of Management Information Systems*, 24(3), 45–77.
- SAE J2735, *V2X Communications Message Set Dictionary* (use the current
  revision).
- MUTCD Section 4D.17 (minimum green), already cited in
  `src/intersection_manager.py`.
