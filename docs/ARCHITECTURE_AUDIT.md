# Phase 0 — Architecture Audit (2026-09-20)

Audit only. No source file was modified to produce this report.

## 1. What the repository actually is

| Layer | Implementation | Size |
|---|---|---|
| HTTP/API | `server.py` — FastAPI, 26 endpoints, owns the 60 Hz sim loop | 1440 lines |
| Simulation | `src/simulation_engine.py` — single `SimulationEngine` class | **7380 lines** |
| Network model | `src/road_network.py` — Road/Lane/Intersection/SignalPhase/SpawnPoint + loader + geometry repair | 1573 lines |
| Signal control | `src/intersection_manager.py` — phase timer + adaptive/preemption durations | 256 lines |
| V2X ledger | `src/v2x_events.py` — causal message→response event log | 333 lines |
| AI | `src/ai/{provider,schemas,scenario_interpreter}.py` | 892 lines |
| NL fallback | `src/prompt_parser.py` — deterministic parser | 317 lines |
| Scenario | `src/scenario_manager.py` — validation + application | 285 lines |
| Metrics | `src/metrics.py` — count history aggregator only | 130 lines |
| Frontend | **2D HTML5 Canvas**, 23 ES modules under `static/js/rendering/` | 8914 lines |
| Tests | 19 files, 194 tests | ~3700 lines |
| Tools | 46 scripts in `tools/` (verifiers, provers, diagnostics, map fixers) | — |

**Correction to the brief:** the visualization is *not* Three.js. It is a layered 2D canvas
renderer (`sim-canvas` + `map-canvas`) with its own projector, adapters and 11 render layers.
There is no WebGL/Three.js anywhere in the repo. Phase 15 is therefore "improve the 2D canvas
research UI", not "improve the Three.js frontend" — converting to Three.js would be the
full rewrite the brief forbids.

## 2. Vehicle motion model (relevant to Phase 2)

`Vehicle.speed` is **not** m/s. It is *fraction of the parent road's length per second*.
Real speed is recovered by `speed * road_length`. Behaviour is a **multiplicative factor
model**:

```
commanded = base_speed * f_signal * f_following * f_pedestrian * f_ica * f_eva
            * f_intersection_entry * f_crossing * f_turn_clearance * ...
speed     = _accel_limited_speed(commanded)   # limits INCREASES only
position += speed * dt
```

* Acceleration **is** rate-limited (`VEHICLE_MAX_ACCEL_MPS2`).
* Deceleration is **not** limited — a factor of 0.0 stops a vehicle within one tick.
  This is physically implausible but *safety-conservative*; it is the mechanism by which
  several invariants (0 VP collisions in particular) are currently guaranteed.
* Vehicle state already covers: position, lane, speed, base_speed, acceleration field,
  turn_arc, committed_intersection_id, pedestrian_stall_time, stall_time, deadlock_grants,
  creep_claim, crossing_dwell_time, awaiting_uturn, smoothed_speed_mps.
* Missing vs. the brief: explicit `target_speed`/`desired_speed`, explicit named
  braking/following/turning/intersection *state enums*, and bounded deceleration.

**Risk note:** introducing a deceleration limit is the single highest-risk change in the
whole brief. Every yield decision in the engine currently assumes "I can stop now". Bounded
braking must be paired with anticipatory (braking-distance-aware) yield decisions or it
will produce VP collisions. Treated as P3, behind the independent detectors that would
have to prove it safe.

## 3. Signal control (relevant to Phases 3 and 5)

Phases in the authoritative map (`data/maps/keskustori.json`, 18 intersections):

| State/group | count | durations |
|---|---|---|
| GREEN NS | 14 | 12–26 s |
| GREEN EW | 18 | 12–26 s |
| YELLOW | 32 | 4.0 s (uniform) |
| RED ALLRED (clearance) | 28 | 2.5 s (uniform, `INTERGREEN_CLEARANCE_S`) |
| RED PED (protected pedestrian) | 4 | 18.0 s |

Present: GREEN/YELLOW/ALL-RED/PED states, fixed cycle, queue-adaptive green extension
(`x1.5`, 45 s cap), emergency green extension (`elapsed+5`, `x2`, 60 s cap), emergency
truncation of a *conflicting* green, and a documented guarantee that yellow, all-red and
pedestrian phases always run in full.

**Gap G1 (safety, P1).** There is **no minimum-green floor**. `_update_intersection`
truncates a conflicting green to `phase_timers + 0.5 s` measured from the tick preemption
is first seen. If an emergency request arrives 0.3 s into a green, that green is served for
~0.8 s total. Phase 3 explicitly requires a minimum green; a sub-second green is also a
real-world safety violation (drivers released, then immediately arrested). The yellow and
all-red *are* protected, so this is not a conflicting-green or short-intergreen defect —
it is a missing minimum-service floor.

**Gap G2 (honesty, P2).** `get_metrics()["safety"]["signal_violations"]` is a **hard-coded
`0`** with a structural-enforcement argument in its docstring. The argument is sound for the
current architecture, but Phase 5 requires an *independent* detector, and three tests
currently assert the constant (`test_metrics.py:205`, `test_traffic_flow.py:100`,
`test_intersection_progression.py:265`). An independent detector already exists offline in
`tools/verify_signal_phasing.py`; it is not wired into the engine or the API.

## 4. Honest-but-unsimulated features

* **Weather** — parsed by both the AI schema and the fallback parser, stored on the
  scenario, and `scenario_manager.py:229` emits an explicit warning that it is *recorded but
  not simulated*. Nothing in the engine models grip, visibility or braking distance.
  (Phase 13 gap.)
* **V2X channel** — `pdr` is real range-based reachability under a lossless channel, and
  latency is reported as a named constant `ASSUMED_LATENCY_MS`, documented as an assumption
  rather than a measurement. No packet loss, no latency, no message ageing. (Phase 7 gap.)
* **AI** — `.env` is empty (0 bytes) and neither `ANTHROPIC_API_KEY` nor `OPENAI_API_KEY` is
  set, so the live path is `NullProvider` → deterministic fallback parser. `/api/ai/status`
  already reports this correctly. The AI architecture the brief asks for in Phase 10
  substantially **already exists** (ABC + Anthropic + OpenAI-compatible + Null + Mock,
  pydantic validation, safety validation in `ScenarioManager`).

## 5. Entirely missing subsystems

| Brief phase | Status |
|---|---|
| P8/P9 LiDAR ingestion → environment → map | **absent** — no `src/lidar/`, no point-cloud code, no dataset |
| P14 Sensor abstraction | **absent** — no `src/sensors/` |
| P13 Weather physics | **absent** (parsed only, see above) |
| P16/P17 Experiment framework | **partial** — `tools/regression_harness.py`, `run_matrix.py`, `final_matrix.py` produce JSON, but there is no seeded experiment *registry*, no condition matrix (baseline vs V2X vs V2X+AI…), no CSV export |
| P12 AI traffic intelligence (advisory) | **absent** |

Available third-party support for LiDAR work: `numpy 2.4.2`, `scipy 1.17.1` present;
`open3d`, `laspy`, `plyfile`, `scikit-learn` **not installed**. The LiDAR pipeline must
therefore be written against numpy/scipy only (own PCD/PLY readers, own ground
segmentation, own clustering) — which is also better for reproducibility.

## 6. Dead and duplicated code

* `src/intersection.py` (legacy second `IntersectionManager` + `IntersectionState`) —
  **imported by nothing**. Confirmed by grep across `.py` files.
* `src/state_machine.py` — **imported by nothing**.
* `src/core/` (435 lines: application/asset_manager/scene_manager/configuration/errors/
  event_system/logger) — only `ApplicationContext` is touched, inside a `try:` in
  `server.py:44`. Largely scaffolding.
* `artifacts/` holds ~200 files including 70 `_em_*/_ped_*` frame dumps and 9
  `scratch_diag_out*.txt` at the repo root — clutter, not code.

Removal is deferred until after P0–P2 land, per the brief's "prove it is unused first".

## 7. Safety-critical code paths (do not casually modify)

Declared frozen by the user and confirmed present: deadlock arbitration + wait-for graph
(`_resolve_deadlocks`), intersection entry blocking, `_select_outgoing_lane`, pedestrian
vehicle-path projection, emergency yielding, EVA/ICA/PVM generation, collision detection
(`_update_collision_metrics`), stop-line geometry, the 13 m setback
(`JUNCTION_STOP_LINE_SETBACK_M`), the 2.5 s all-red, and turn-arc pedestrian checks.

## 8. Technical risks

1. **Feedback loop cost.** A full pytest run takes ~28 minutes (measured: 1675.85 s).
   Development must use targeted tests, with full runs at phase boundaries only.
2. **Monolith.** 7380 lines in one class. The brief's Phase 20 layout (`src/traffic/`,
   `src/safety/`…) cannot be reached by moving this file without risking every invariant.
   New subsystems go in new packages; the monolith is left in place and only *extended*.
3. **Bounded deceleration vs. 0 VP collisions** — see §2.
4. **No LiDAR ground truth.** Without a reference dataset, detection "accuracy" cannot be
   claimed. Mitigation: generate a *synthetic* point cloud from the known Keskustori map so
   ground truth is exact, and keep real-file ingestion separate and unclaimed.
5. **Three.js expectation mismatch** — see §1.

## 9. Planned order (follows the brief's Phase 22 priorities)

* **P1-a** Minimum green floor + preemption state machine (Gap G1).
* **P2-a** Independent signal-compliance detector in `src/safety/`, wired to the engine and
  `/api/metrics`, replacing the hard-coded `0` (Gap G2).
* **P2-b** Promote collision/deadlock detection into the same independent-detector package.
* **P4/P5** `src/lidar/` ingestion → `EnvironmentModel` → candidate simulation map, with a
  synthetic-from-map generator for exact ground truth.
* **P6/P7** AI layer is largely present; add advisory-only traffic intelligence behind the
  deterministic controller's veto.
* **P9** Weather → real effects on desired speed, braking distance, sensor confidence,
  pedestrian behaviour.
* **P11** Seeded experiment framework with condition matrix + CSV/JSON.
* **P10** Research UI panels for the above (last, per the brief).

---

# Addendum — measured cost of the 2026-09-20 pass

The independent compliance detector adds one `get_upcoming_stop` +
`get_lane_group` + `get_signal_state` per vehicle per tick. Measured with
`tools/measure_tickrate.py`, against the figures recorded in
`artifacts/final/engine_tick_rate_serial.txt`:

| vehicles | before | after | change |
|---|---|---|---|
| 25 | 420.3 Hz | 354.5 Hz | −15.7 % |
| 40 | 227.7 Hz | 209.9 Hz | −7.8 % |
| 50 | 170.7 Hz | 164.5 Hz | −3.6 % |

The before/after runs were taken on different occasions rather than
back-to-back on an otherwise idle machine, so treat these as indicative
rather than exact. The figure that matters is the margin: the server paces
the engine at 60 Hz, and the heaviest case still runs at 2.74x real time.

Weather, the V2X channel and the sensor layer add no per-tick cost in
their default configurations — the weather accessors are a multiply by
1.0, the channel's awareness check is a comparison, and the sensor layer
runs only when something asks it to.
