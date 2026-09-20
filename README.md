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
| Signal phase clock, emergency preemption | `src/intersection_manager.py`, `src/intersection.py` |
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
OPENAI_API_KEY=...             # optionally with OPENAI_BASE_URL for any
                               # OpenAI-compatible server
KESKUSTORI_AI_MODEL=...        # optional; default claude-opus-5
KESKUSTORI_AI_EFFORT=...       # optional; default low
KESKUSTORI_AI_PROVIDER=...     # optional: anthropic | openai | none
```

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

## Tests

```
pytest -q                 # everything
pytest -q -m "not soak"   # skip the multi-minute soak tests
```
