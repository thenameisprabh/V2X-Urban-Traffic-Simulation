# Keskustori V2X

A traffic simulation of a small Finnish downtown, with real V2V/V2X message
exchange, pedestrians that use crossings, signalised junctions, emergency
response, and natural-language scenario control.

```
python server.py          # http://localhost:8000
```

The simulation starts on boot with 70 vehicles and 40 pedestrians, paced at
60 Hz against wall-clock time.

---

## The authoritative map

**`data/maps/keskustori.json` is the single source of map truth.** There is
no second map file. Every road, lane, junction, signal, pavement, crossing
and spawn point in the simulation and on screen is derived from it.

```
data/maps/keskustori.json
    |
    +-- src/road_network.py : RoadNetwork.load_from_json()
    |       roads[]         -> Road      (id, name, geometry, speed_limit)
    |       roads[].lanes[] -> Lane      (id, direction, width, centerline, speed_limit)
    |       intersections[] -> Intersection (position, incoming/outgoing lanes, phases)
    |       traffic_signals[]-> signal dicts (id, pos, phases)
    |       sidewalks[]     -> {id, geometry, width}
    |       crosswalks[]    -> {id, pos, direction, road_id, kind, traffic_signal_id}
    |       spawn_points[]  -> SpawnPoint (lane_id, offset -> fraction)
    |
    |   then three derived indexes, built once at load:
    |       _build_crosswalk_geometry() : crossing -> the two kerb points a
    |            pedestrian walks between, resolved from the real sidewalk
    |            network (a/b, plus the sidewalk ids and their fractions)
    |       _build_lane_crosswalks()    : lane -> crossings on its own road,
    |            as fractions in that lane's own direction-of-travel frame
    |       _build_lane_stops()         : lane -> stop lines, each pulled
    |            BACK behind the crossing on its own approach
    |
    +-- src/simulation_engine.py : SimulationEngine
    |       drives vehicles along lane centrelines, pedestrians along
    |       sidewalk polylines and across crosswalk segments
    |
    +-- server.py  GET /api/road-network   (static geometry, once)
    |              GET /api/state          (agents + messages, 10 Hz)
    |              GET /api/metrics        (measured KPIs)
    |
    +-- static/js/rendering/adapters/road-network-adapter.js
            normalises the payload into typed render objects, then
            static/js/rendering/layers/*.js draw it
```

### How each element is represented

| Element | In the map JSON | In the engine | On screen |
|---|---|---|---|
| Road | `roads[]` with a 2-point `geometry` | `Road` | `road-renderer.js` |
| Lane | `roads[].lanes[]`, each with its own laterally-offset `centerline` | `Lane`; `vehicle.position` is a 0..1 fraction along it | vehicles are placed by `_lane_world_pos` |
| Junction | `intersections[]` with `position`, `incoming_lanes`, `outgoing_lanes`, `phases` | `Intersection` + `IntersectionManager` phase clock | `road-renderer.js` junction fill |
| Signal | `traffic_signals[]`, joined to a junction by `traffic_signal_id` | live state from `IntersectionManager.get_signal_state(id, group)`, split per NS/EW approach | `traffic-signal-renderer.js` |
| Pavement | `sidewalks[]` polylines | pedestrians walk fraction 0..1 along them | `sidewalk-renderer.js`, clipped to `paved_segments` |
| Crossing | `crosswalks[]` (`pos`, `direction`, `road_id`, `kind`) | kerb-to-kerb segment from `crosswalk_geometry`; also gates vehicles via `lane_crosswalks` | `crosswalk-renderer.js` |
| Spawn point | `spawn_points[]` (`lane_id`, `offset` in metres) | converted to a lane fraction at load | not drawn |
| Buildings / trees / squares | **not** in the map | not simulated | `static/data/static/*.json`, generated OFFLINE from the authoritative map by `tools/generate_city_layout.py`; visual only |

`paved_segments` deserves a note: this map stores each sidewalk as one
straight polyline for a road's whole length, so every sidewalk runs through
the carriageway of every road that crosses it.
`RoadNetwork.sidewalk_paved_segments()` returns the stretches that are
genuinely footway — the same stretches the simulation will place and walk a
pedestrian on — and the renderer draws only those. Drawn pavement and
walkable pavement are therefore one computation, not two.

---

## Architecture

| Concern | File |
|---|---|
| Map loading, lane/crossing/stop-line geometry | `src/road_network.py` |
| Simulation engine (vehicles, pedestrians, V2X, collisions) | `src/simulation_engine.py` |
| Signal phase clock, emergency preemption | `src/intersection_manager.py` |
| Tick-driven V2X messages (BSM/SPaT/MAP/PVM/EVA/ICA) | `src/v2x_bus.py`, `src/v2x_channel.py` |
| Simulated LiDAR perception (points -> detections -> tracks) | `src/perception/` |
| AI decision layer (context, prediction, policy, executor, ledger) | `src/ai/{context_builder,predictor,fallback_policy,llm_policy,runtime,executor,ledger,stack}.py` |
| AI safety validator (schema, evidence, legality, freshness) | `src/safety/ai_validator.py` |
| Causal V2X ledger (message -> receiver -> response) | `src/v2x_events.py` |
| Metric aggregation | `src/metrics.py` |
| Scenario schema (the only thing an AI may emit) | `src/ai/schemas.py` |
| AI provider abstraction + fallback | `src/ai/provider.py`, `src/ai/scenario_interpreter.py` |
| Deterministic prompt fallback | `src/prompt_parser.py` |
| Scenario execution (validated request -> engine calls) | `src/scenario_manager.py` |
| HTTP API + 60 Hz simulation loop | `server.py` |
| Frontend entry point | `static/index.html` |
| Render bootstrap / layer manager / projector | `static/js/rendering/core/` |
| Individual render layers | `static/js/rendering/layers/` |

## Natural language and AI

```
prompt text
  -> ScenarioInterpreter        (src/ai/scenario_interpreter.py)
       -> AIProvider.complete_json()   if a provider is configured
       -> PromptParser.to_scenario_request()   otherwise
  -> ScenarioRequest            (pydantic, src/ai/schemas.py — validated either way)
  -> ScenarioManager.execute()  (deterministic; maps fields onto engine calls)
  -> SimulationEngine
```

A model never touches engine state. It returns JSON, that JSON is validated
against a closed schema with no free-form field, and only then does anything
reach the simulation. `GET /api/ai/status` reports honestly which path is
live.

To enable a provider, add one line to `.env` (read at start-up, never
overriding the shell) and restart:

```
ANTHROPIC_API_KEY=...          # or
OPENROUTER_API_KEY=...         # with KESKUSTORI_AI_PROVIDER=openrouter, or
OPENAI_API_KEY=...             # optionally with OPENAI_BASE_URL for any
                               # OpenAI-compatible server
KESKUSTORI_AI_MODEL=...        # optional; default claude-opus-5
KESKUSTORI_AI_EFFORT=...       # optional; default low
KESKUSTORI_AI_PROVIDER=...     # optional: anthropic | openrouter | openai | none
KESKUSTORI_AI_MAX_REQUESTS=20  # optional cap on model requests per server run
```

`.env.example` is the template; `.env` is git-ignored and must never be
committed. `/api/ai/status` reports only whether a credential is PRESENT or
MISSING, never its value, and the root `conftest.py` stops every test from
loading `.env`.

### AI decision layer — final status

The deterministic engine and V2X controller are the real-time controller.
The AI decision layer is an asynchronous advisory layer on top of it:

```
perception -> prediction -> context -> (async) model or deterministic fallback
  -> schema validation -> safety validation (incl. freshness) -> executor -> ledger
```

Any stage that fails hands the cycle to the deterministic fallback. A model
decision can act only through three bounded hooks (slow a vehicle, request
signal priority for an emergency vehicle, prefer one of the engine's own legal
movements), and only if it parsed, matched its context, cited evidence that
exists, passed every safety check and is still fresh. It cannot move, spawn
or speed up a vehicle, change a signal directly, or bypass red lights,
collision prevention or pedestrian protection.

**Proven** (`artifacts/openrouter_live_2026_10_06/`, `docs/AI_ARCHITECTURE.md`
§12): OpenRouter connectivity; a real NVIDIA Nemotron
(`nvidia/nemotron-3-ultra-550b-a55b:free`) response; parsing; schema
validation; safety validation; execution of a real model decision in a
controlled run (`AI-00062`, 95 440.57 ms); the full causal ledger chain;
asynchronous requests with the simulation ticking meanwhile; stale-answer
rejection; safe fallback.

**Limitation.** That free endpoint answers in about 12–95 s (one answer in
the 2026-10-06 release run took 169 s). The validator's freshness limits are
1 s (speed advice), 2 s (signal priority) and 5 s (route preference). So in
the live server every answer from this model arrives stale, is rejected, and
the deterministic fallback decides. This is a provider/model latency
limitation, not a validator defect. This model/provider combination is not
suitable for real-time in-loop vehicle control. The AI panel shows
**LIVE LLM** only when the decision in force actually came from the model;
otherwise it shows **FALLBACK** with the provider, the connection state and
how many model answers were too late.

**Future work (not implemented):** a lower-latency hosted model or a local
low-latency model for in-loop advice; using an LLM for strategic, slower
tasks instead: high-level planning, scenario interpretation, traffic
management recommendations, offline traffic analysis.

An environment variable is not the only credential the Anthropic backend
accepts. The SDK resolves, in order, `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN`, a profile written by `ant auth login`, then
workload-identity federation — and `AnthropicProvider` checks all of them,
so signing in with the CLI is enough. `GET /api/ai/status` names which one
is in play under `credential_source`.

With none set, prompts are handled by the deterministic parser and the UI
says so. To see exactly what the AI layer does in either state:

```
python tools/prove_ai_provider.py
```

It reports the resolved provider, runs the full chain with a mock standing
in for the network hop only, runs the same prompts through the fallback
parser, and — only if a real credential exists — makes one real call per
prompt and records the model's own JSON. No credential means that section
says so and the tool still exits 0.

## Verification tools

Everything under `tools/` measures the real engine or the live application;
none of it fabricates a result.

```
python tools/regression_harness.py --vehicles 50 --pedestrians 25 --seed 1234
python tools/run_matrix.py 300              # every density x seed
python tools/measure_tickrate.py 25 40 50   # wall-clock tick rate
python tools/prove_pedestrian_crossing.py   # kerb-to-kerb crossing, real coordinates
python tools/prove_emergency_chain.py       # prompt -> EVA -> yields -> recovery
python tools/browser_acceptance.py          # 22 checks against the live app
python tools/check_viewport.py 70 40 60 300 # agents inside the default camera frame
python tools/profile_tick.py 70             # where tick time goes
python tools/prove_ai_provider.py           # prompt -> ScenarioRequest -> engine, both paths
python tools/measure_corner_walking.py      # how much footway crosses a side-street mouth
```

Added in the 2026-09-27 pass:

```
python tools/diag_over_yield_taxonomy.py 70 40 300 1234   # every over-yield tick, classified A/B/C/D
python tools/detector_model_ab.py 300 out.json            # the detector's path model, A/B on one engine
python tools/emergency_arrival_sweep.py --targets=all     # does the ambulance actually get there?
python tools/turning_pedestrian_scenario.py               # turning vehicle x crossing pedestrian, 7 cases
python tools/browser_signal_demo.py --secs=150            # the lights controlling traffic, in the browser
python tools/inlane_cache_ab.py 70 40 60 3                # same-process A/B of the pedestrian position cache
```

### Two over-yield figures, not one

Since 2026-09-27 the independent pedestrian-conflict detector projects an
uncommitted vehicle along **both** routes it may drive — straight on, and the
turn `_select_outgoing_lane` will make at the stop line. `/api/metrics`
therefore reports `over_yields` (route-aware) **and**
`over_yields_straight_model` (the pre-2026-09-27 definition, computed exactly),
so every figure published before that pass stays comparable. Neither is "the
real one"; they answer slightly different questions and
[docs/PASS_2026_09_27.md](docs/PASS_2026_09_27.md) §1 says which.

`observation_errors` in the same block must be **0** for any other number in it
to mean anything: a detector that has crashed reports zero of everything,
including zero under-yields.

## Subsystems

Each of these defaults to the **identity** — weather clear, the V2X channel ideal, the
safety and sensor layers read-only — so an engine carrying all of them behaves exactly as
it did before they existed. Two tests exist only to prove that. See
[docs/SUBSYSTEMS.md](docs/SUBSYSTEMS.md) for what each one measures and what it
deliberately does not model.

| package | what it does |
|---|---|
| `src/safety/` | Independent signal-compliance detection. Watches vehicles cross stop lines; knows nothing about why they did. Replaces a hard-coded `signal_violations: 0`. |
| `src/conditions/` | Weather as a causal effect: target speed, following gaps, braking onset, pedestrian pace, perception range. Clear is bit-identical to no weather. |
| `src/v2x_channel.py` | Configurable range, packet loss, latency and message ageing. V2X off falls back to a 70 m perception range — a driver without V2X still sees the ambulance in front of them. |
| `src/sensors/` | Six sensor models with range, field of view, noise and weather-scaled reach. A perception-uncertainty model, not a physical sensor simulation, and every reading says so. |
| `src/lidar/` | Point cloud → ground/kerb segmentation → clustering → detection → road graph → candidate map. numpy and scipy only. Never writes the authoritative map. |
| `src/experiments/` | Seeded, reproducible condition × seed matrices with CSV/JSON export and noise-aware comparison. |

```
python tools/verify_lidar_pipeline.py        # reconstruction scored against exact ground truth
python tools/run_experiments.py --help       # condition x seed matrix -> CSV + JSON
python tools/verify_signal_phasing.py 300 40 25 1234
```

For what the platform can and cannot be used to claim, see
[docs/THESIS_EVALUATION.md](docs/THESIS_EVALUATION.md).

## Importing a real LiDAR scan

**Import → Preview → Validate → Apply.** A scan never replaces the running map by being
imported. Applying is a separate, confirmed request, and it is refused for any candidate
that is not usable for simulation — which today is every scan-derived candidate, because a
point cloud contains no signal plans, sidewalks or spawn points. The refusal carries that
reason. `data/maps/keskustori.json` is written by no step of this workflow.

**Supported formats:** `.pcd` (ascii, binary), `.ply` (ascii, binary either endianness),
`.xyz` / `.txt` / `.pts` (whitespace, 3+ columns), `.csv` (with or without header).
**Refused with a stated reason:** `.las`, `.laz`, `.e57`, `.bin` (KITTI `.bin` is readable
only through `load_kitti_bin()`, never by extension), and PCD `binary_compressed`.
Convert LAS with `pdal translate in.las out.ply` or CloudCompare. Minimum 100 points,
maximum 512 MiB.

**Command line** (processes locally; touches nothing):

```
python tools/import_lidar.py path/to/scan.pcd                  # statistics
python tools/import_lidar.py path/to/scan.pcd --out cand.json  # write the candidate
python tools/import_lidar.py path/to/scan.pcd --set voxel_size=0.1
python tools/import_lidar.py --formats                         # what is read / refused
python tools/import_lidar.py --make-sample sample.pcd          # SYNTHETIC test scan
```

Against a running server:

```
python tools/import_lidar.py scan.pcd --server http://localhost:8000
python tools/import_lidar.py --server http://localhost:8000 --preview <import_id>
python tools/import_lidar.py --server http://localhost:8000 --apply <import_id>
```

**HTTP API:**

| endpoint | purpose |
|---|---|
| `GET  /api/lidar/formats` | supported and refused formats, with reasons |
| `POST /api/lidar/upload?filename=scan.pcd` | raw file bytes as the body (`application/octet-stream`); validates, runs the pipeline, builds a candidate |
| `POST /api/lidar/import` | `{"path": "..."}` for a file already inside the project |
| `GET  /api/lidar/imports` | imports held this session, newest first |
| `GET  /api/lidar/imports/{id}` | full record including the candidate map |
| `GET  /api/lidar/imports/{id}/preview` | drawable geometry, marked `is_candidate_only` |
| `POST /api/lidar/imports/{id}/apply` | requires `{"confirm": true}`; refused unless usable |

Every rejection returns a stable `code` (`unsupported_format`, `unreadable_file`,
`too_few_points`, `degenerate_extent`, `empty_file`, `too_large`, …) and a sentence saying
what to do. Upload is a raw body rather than multipart so the project needs no
`python-multipart`. In the dashboard: **LiDAR environment → LiDAR Environment Import**.


## Tests

```
pytest -q                 # everything
pytest -q -m "not soak"   # skip the multi-minute soak tests
```
