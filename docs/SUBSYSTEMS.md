# Subsystems added in the 2026-09-20 pass

Written for: engineers and a thesis supervisor reading this codebase for the first time.

Every subsystem below was added under one shared constraint: **its default configuration
is the identity.** Weather defaults to clear, the V2X channel defaults to ideal, the
sensor layer and the safety detectors are read-only. An engine carrying all of them
behaves bit-for-bit as it did before they existed, which is what keeps every baseline
measurement in this project valid. Two tests exist solely to prove that
(`test_weather.py::test_clear_weather_run_is_bit_identical_to_an_explicitly_cleared_one`,
`test_v2x_channel.py::test_default_channel_run_is_bit_identical_to_an_explicitly_ideal_one`).

---

## 1. `src/safety/` — independent signal compliance

**Problem it solves.** `get_metrics()["safety"]["signal_violations"]` was a hard-coded `0`,
justified by the argument that `_signal_speed_factor` makes a red-light crossing
structurally impossible. The argument is sound; it is still an argument, and the brief
(Phase 5) requires a metric that is not produced by the behaviour being tested.

**How it works.** `SignalComplianceDetector` snapshots every vehicle's relationship to the
stop line ahead before `update()` and classifies what happened after. It never asks the
control layer whether a vehicle complied — it looks at where the vehicle ended up.

Crossing a stop line has two outcomes in this engine: the vehicle continues on the same
lane (position now past the line), or it is moved onto an outgoing lane, which rewrites
its position into a different frame. The second case is why `Vehicle.last_transition_tick`
was added — purely observational bookkeeping that nothing in the simulation reads, so it
cannot change behaviour. A dead-end turnaround also changes lane but clears the marker, so
it is not mistaken for a crossing.

**Measured, 180 s / 40 vehicles / 25 pedestrians, ambulance at t=60:**

| | |
|---|---|
| red-light violations | **0** |
| committed-yellow crossings | 10 |
| yellow crossings | 12 |
| green crossings | 176 |
| stop-line crossings | 198 |
| valid stops | 42 |
| green releases | 42 |
| emergency exceptions | 0 |

`emergency_exceptions` is expected to stay 0: emergency vehicles in this engine obey
signals like everyone else. A non-zero value would mean the emergency path had acquired an
exemption nobody asked for.

---

## 2. Signal timing policy and preemption state machine

**Defect found and fixed.** `_update_intersection` truncated a conflicting green to
`elapsed + 0.5 s` measured from the tick preemption was first seen. Measured on the real
controller: an ambulance requesting EW **0.3 s into a 26 s NS green** got NS served for
**0.80 s**, then YELLOW 4.02 s, then ALL-RED 2.52 s. A 0.8 s green releases a standing
queue and arrests it again before the first vehicle has cleared the stop line.

`SignalTimingPolicy` now carries a **7.0 s minimum green** (MUTCD 4D.17 sets 4 s as the
floor for through movements; 7 s is common agency practice, and this map's shortest planned
green is 12 s, so it never binds during normal operation — only against preemption). The
same scenario now serves **7.02 s**. Yellow and all-red were already protected and are
unchanged.

Preemption is now a real state machine — `REQUEST → VALIDATE → TRANSITION → ACTIVE →
RECOVERY` — instead of a boolean. A request naming a movement the junction cannot serve is
**rejected and recorded**, and the request-to-green transition time is measured (7.05 s on
the live map) rather than assumed.

One test assertion was re-baselined: `test_emergency_preemption.py` asserted
`t_with <= 0.5 + clearance`, which encoded the defect. The new bound derives from the
policy constant. The assertions that matter — preemption genuinely helps, clearance is
never skipped — are unchanged, and a new test asserts no completed green is ever below its
minimum.

---

## 3. `src/conditions/` — weather that changes traffic

**Before:** weather was parsed and `scenario_manager.py` emitted a warning that it was
"recorded but NOT simulated".

**Now:** six conditions (clear, rain, heavy rain, fog, snow, ice) with an `intensity`
between 0 and 1, scaling target speed, following gaps, signal braking onset, pedestrian
pace and perception range.

**The design decision that makes this safe.** This engine decelerates within one tick —
increases are rate-limited, decreases are not. That is physically implausible but
safety-conservative, and the 0-VP-collision invariant rests on it. Modelling "longer
braking distance" as *weaker braking* would attack exactly that guarantee. So longer
braking distance is modelled the way a driver experiences it: **more space**. Every weather
effect is speed-reducing or margin-increasing, which is why weather can be switched on
without re-litigating any invariant.

Following gaps scale with the *square root* of the braking-distance factor, not the factor
itself: stopping distance grows with the square of speed, and a vehicle already travelling
`desired_speed_factor` slower needs proportionally less extra room. Applying the full
factor on top of the speed reduction would double-count and empty the road.

Explicitly **not** modelled, and stated in every report: the yellow commit distance (would
widen the dilemma zone and spend the frozen 2.5 s all-red), signal phase timings, and
reduced braking authority. The profile numbers are engineering estimates in the range
transport literature reports, labelled as estimates, not measurements of this simulation.

Verified: 0 VV, 0 VP, 0 signal violations under snow, ice and fog; signal timings
bit-identical between dry and icy; snow measurably reduces average speed in a live run.

---

## 4. `src/v2x_channel.py` — a configurable channel

**Before:** an ideal channel, honestly reported as such (PDR was range-based reachability,
latency was a named constant `ASSUMED_LATENCY_MS`).

**Now:** range scaling, baseline and distance-dependent packet loss, latency with jitter,
message ageing, and per-message-type switches.

**The awareness model.** Turning V2X "off" cannot simply delete every yield, because a
driver without V2X still *sees* the ambulance in front of them. What V2X buys is range and
timeliness. So:

* V2X on → the radio range (200 m for EVA), barely weather-affected
* V2X off → a **perception range** (70 m clear), heavily weather-affected

That makes "with V2X" vs "without V2X" a comparison of awareness distance under the same
conditions, rather than a comparison between a simulation that yields and one that does not.
The 70 m figure is an assumption, stated in `DEFAULT_PERCEPTION_RANGE_M`, and it is the
single number that decides how much V2X appears to be worth.

**Loss is causal, not merely counted.** A transmission is attempted at most once per
message interval (10 Hz default) and a successful one keeps the receiver aware for 0.3 s.
Rolling loss per 60 Hz tick would apply the rate six times per message and make a vehicle
flicker in and out of yielding.

**Measured, seed 4242, 40 vehicles, ambulance dispatched:**

| channel | EVA yielders | vehicle-ticks of yielding | measured PDR |
|---|---|---|---|
| ideal | 10 | 8,308 | 1.00 |
| 30 % loss | 10 | 7,944 | 0.706 |
| 70 % loss | 10 | 4,905 | 0.302 |
| disabled | 4 | 1,895 | n/a |

In fog the gap widens sharply — 12 yielders with V2X against 3 without — which is the case
V2X exists for: perception fails, radio does not.

---

## 5. `src/sensors/` — a perception-uncertainty model

Six sensors (lidar, camera, radar, ultrasonic, GPS, IMU) with range, field of view, noise,
weather-scaled reach, confidence and dropout, plus a `SensorManager` that runs suites
against the live simulation and fuses their detections.

**What it is not.** There is no ray tracing, no radar cross section, no GNSS constellation
geometry. Every sensor reads the simulation's ground truth and *degrades* it. Every reading
carries `model = "geometric visibility model with stated noise and dropout; not a physical
sensor simulation"`, and every sensor lists its own limitations. Fusion associates by
object id, which means it cannot make an association error — so a study using it isolates
range, weather and noise effects, not fusion robustness, and `fuse()` says so.

The differences that matter for a traffic-safety study are captured: in fog, the camera
loses most of its range, the lidar most of the rest, and the radar barely notices.

---

## 6. `src/lidar/` — point cloud to candidate map

```
LiDAR file  →  loaders  →  preprocessing  →  ground segmentation
            →  kerb split  →  clustering  →  detection/classification
            →  markings + road graph  →  EnvironmentModel  →  candidate map
```

Written against numpy and scipy only. `open3d`, `laspy`, `plyfile` and `scikit-learn` are
not installed in this environment, and hand-written readers keep ingestion reproducible for
anyone without the same wheels. Supported: `.pcd` (ascii/binary), `.ply` (ascii/binary
either endianness), `.xyz`, `.csv`, KITTI `.bin` (explicit, never extension-dispatched).
LAS/LAZ are **refused with an actionable message** rather than guessed at — a partial LAS
reader would silently mis-scale every coordinate while the pipeline kept working.

**Validation uses synthetic scans generated from the authoritative map**, so ground truth
is exact. There is no labelled real scan of Keskustori, and an accuracy figure against
unlabelled data would be an invention. `GENERATOR_LIMITATIONS` travels with every cloud,
into the environment's provenance, into every report.

**Measured against exact ground truth** (live 30-vehicle / 20-pedestrian traffic state,
405,834 points, 2.31 s pipeline):

| | |
|---|---|
| vehicles | 30/30, recall 1.000, precision 1.000 |
| vehicle position error | mean 1.1 cm, max 3.2 cm |
| vehicle heading error | mean 0.36°, max 0.91° |
| pedestrians | 20/20, recall 1.000, precision 1.000 |
| road graph | **connected**, 1 component, 22 junctions (map has 18) |
| centreline error | median 0.408 m, p95 1.02 m, 97.6 % within 2 m |
| network coverage | 98.6 %, 16/16 roads fully covered |
| crossings | 44/44 (recall 1.000) from 518 detected markings |
| carriageway area | +7.0 % vs truth (raster dilation, explained) |

Three bugs were found and fixed by measurement during development, each recorded in the
code where it was fixed:

1. Object sampling too sparse — vehicles fragmented into 3-4 clusters.
2. A *cell-level* kerb split misclassified 26 % of the carriageway: a 1 m grid cell cannot
   resolve a 0.12 m kerb, so the split moved to point level.
3. A minimum-based height reference was biased ~0.07 m low by noise (the minimum of *n*
   noisy returns, compounded by a running minimum), pushing 80 % of the road into the
   footway class. Cell means are unbiased and fixed it.

**The candidate map is honest about what it cannot know.** `traffic_signals`, `sidewalks`
and `spawn_points` are empty, every `speed_limit` is `0` meaning unknown, every
intersection has no phases, and `metadata.not_derived` lists all of it.
`usable_for_simulation` is `false` with a stated reason. `write_candidate_map` **raises**
if asked to overwrite `data/maps/keskustori.json`.

---

## 7. `src/experiments/` — reproducible comparison

An experiment is a seeded, fully-specified run whose config and results are both
serialisable. Re-running a saved config reproduces the run exactly, and a test asserts it.

**Named conditions, and the caveat on two of them.** The brief asks for BASELINE vs V2X vs
V2X+AI vs LiDAR+V2X vs LiDAR+AI+V2X. In this platform:

* **AI** interprets scenario *prompts*. It does not drive vehicles and never touches
  safety-critical state. With the same resulting population its traffic behaviour is
  identical to its non-AI twin.
* **LiDAR** reconstructs an environment; it never feeds the running traffic model. Its
  traffic columns match its non-LiDAR twin by construction.

Only `baseline`, `v2x` and `v2x_lossy` change how traffic behaves. That is recorded in
`TRAFFIC_DISTINCT_CONDITIONS`, returned by `/api/experiments/conditions`, and printed as a
CAVEAT under every comparison row. A table showing "V2X+AI" beating "V2X" on collisions
would be reporting noise, and a reader finds that out before they read the table.

**Honest absence.** A run with no emergency reports `response_time_s: None`, never 0 — a
zero response time would average into a comparison as an excellent result.

**Honest comparison.** Every difference is reported with the pooled seed-to-seed spread and
flagged `within_noise` when the difference does not exceed it. Fewer than three seeds
triggers an explicit warning that the variance estimate is unreliable.

**Pilot result** (3 conditions × 2 seeds, 30 vehicles, 20 pedestrians, 60 s measured,
ambulance at +15 s):

| condition | VV | VP | near | sig viol | avg m/s | EV resp s | EV yielders | EVA ticks |
|---|---|---|---|---|---|---|---|---|
| baseline | 0 | 0 | 0.5 | 0 | 6.06 | 18.28 | 4.5 | 2,028 |
| v2x | 0 | 0 | 0.5 | 0 | 5.76 | 20.24 | 8.5 | 7,784 |
| v2x_lossy | 0 | 0 | 0.5 | 0 | 5.80 | 19.86 | 8.5 | 6,126 |

V2X produced **+88.9 % yielding vehicles** (outside seed noise). The emergency
response-time difference (+10.7 %) was **within seed noise at 2 seeds** and is therefore
not claimed — which is the framework working as intended. 0 collisions and 0 independently
detected red-light violations across all 6 runs.

---

## API surface added

| endpoint | purpose |
|---|---|
| `GET /api/lidar/status` | subsystem state; says plainly when no scan is loaded |
| `POST /api/lidar/scan` | ingest a file or synthesise a scan; never touches the live sim |
| `GET/POST /api/weather` | read and set conditions; reports what was *actually* applied |
| `GET/POST /api/v2x/channel` | read and configure the channel; rejects unknown settings |
| `GET /api/sensors` | sensor specs and their stated fidelity |
| `POST /api/sensors/sense` | one reading per vehicle, fused; read-only |
| `GET /api/experiments/conditions` | conditions with caveats and which are traffic-distinct |
| `POST /api/experiments/run` | one headless experiment; refuses runs over 600 s |

A bug found by a test here: `ChannelConfig`, `ExperimentConfig` and `PipelineConfig` used
`kwargs.get()`, so `packet_los=0.3` was silently ignored and the response still said "ok".
All three now reject unknown settings.
