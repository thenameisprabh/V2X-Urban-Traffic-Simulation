# AI layer — acceptance: how to reproduce every result

Written for: anyone re-running the 2026-09-28 AI pass's evidence on this
repository. Every command runs from `keskustori-v2x/`. Outputs named here
are the files the numbers in `docs/AI_ARCHITECTURE.md` were read from.

Two rules for the machine you run on:

* **Timing numbers are only comparable within one process.** Every ms/tick
  figure below was taken on a loaded machine; use `tools/tickrate_ab.py`
  style same-process comparisons before quoting a speed.
* **Parallel batches need memory.** More than ~10 heavy processes exhausted
  16 GB during this pass and OpenBLAS allocation failures killed runs
  without a Python traceback. Set `OPENBLAS_NUM_THREADS=1` and check that
  every process of a batch is alive before trusting it.

## 1. Unit and integration tests (fast, ~15 min)

```
python -m pytest -q tests/test_perception_lidar.py tests/test_perception_tracking.py \
    tests/test_prediction_v2x_context.py tests/test_ai_decision_safety.py \
    tests/test_ai_provider_live_path.py tests/test_ai_runtime.py \
    tests/test_ai_engine_integration.py tests/test_ai_scenario.py
```

| file | what it establishes |
|---|---|
| `test_perception_lidar.py` | ray-cast sensor (range, occlusion, noise σ, dropout rate, weather, determinism, building cache keyed by file identity); detector works from points only; roof-strip merge; queued cars not merged; compiled clustering identical to the reference; background subtraction; perception cannot change the engine (global `random` untouched, state identical) |
| `test_perception_tracking.py` | detection ≠ track; persistence, velocity, acceleration, coast/delete, opposing traffic; LiDAR→detection→track on sweeps; lane/stop-line/crossing/queue association on the real map; engine-scene tracking quality bar |
| `test_prediction_v2x_context.py` | 1/2/3/5 s horizons; lane following on forward AND backward lanes; braking never reverses; crossing path; vehicle–pedestrian conflict; BSM/EVA generated headless without `get_state()`; payloads = engine state; range; packet loss share; latency; **bus leaves the engine bit-identical even on a lossy channel**; context built only from perception + received V2X; context hash; V2X-off ⇒ LiDAR-only; vehicle-fragment suppression |
| `test_ai_decision_safety.py` | schema: valid / 13 malformed variants / non-JSON; validator: accepts safe, never raises speed, stop floor, unknown vehicle, not connected, missing/invented evidence, stale, context mismatch, expired, conflict zone, emergency vehicle, duplicates, hold budget; route needs the engine's legality set; priority only for an emergency vehicle on mission; fallback: labelled, pure, R1/R2/R3 behaviour |
| `test_ai_provider_live_path.py` | Anthropic request construction (model, sanitised schema, effort, timeout with 0 retries, refusal fallbacks), refusal/max_tokens/timeout/other errors, served model recorded, truthful status with no credential, local vs live OpenAI-compatible mode. **Uses a stand-in client; not a live call.** |
| `test_ai_runtime.py` | cadence; sync mode; provider error / malformed / timeout ⇒ fallback and the simulation continues; unavailable provider; async late answer rejected as stale; **replay reproduces every decision**; runtime errors contained and counted; emergency scope + event trigger |
| `test_ai_engine_integration.py` | `_select_outgoing_lane` unchanged at every junction/lane vs the pre-patch engine; hooks inert when empty; advisory binds / never raises / expires / cannot override red; priority sets the controller flag only for the next junction; route preference taken and invalidates the turn cache; `get_state()` creates no messages; full stack acts and the ledger proves it |

## 2. Full suite (~2.5 h on this machine)

```
python -m pytest -q --ignore=tests/browser_demo.py
```

Pre-AI baseline: `artifacts/ai_pass_2026_09_28/baseline_full_suite_pre_ai.txt`
(633 passed, 1 skipped).

## 3. The engine is unchanged unless the AI acts

```
python tools/ai_identity_ab.py 70 40 300 <seed> --out artifacts/ai_pass_2026_09_28/identity_300s_<seed>.json
```
seeds 7 1234 2024 42 99 5. Compares tick by tick: pre-patch engine
(`attic/pre_ai_2026_09_28/`), patched engine without AI, patched engine with
the full AI stack in dry run. Prints `ALL IDENTICAL` or the first divergent
tick.

## 4. Perception quality (simulated LiDAR, scored against ground truth)

```
python tools/perception_eval.py 70 40 60 7 1234 2024 42 99 5 --ambulance \
    --out artifacts/ai_pass_2026_09_28/phase2a_perception_6seeds.json
python tools/perception_eval.py 70 40 60 7 --no-background     # without background subtraction
```
Reports detection recall by point support, class recall/precision,
splits, merges, confusion, position error, tracking ID switches, purity,
velocity error, prediction error by horizon and model, the turn-arc
pose-speed ratio, and per-stage timing.

## 5. Behaviour: baseline vs AI

```
OPENBLAS_NUM_THREADS=1 python tools/ai_ab.py 70 40 300 <seed> --conditions=baseline,fallback,live \
    --out artifacts/ai_pass_2026_09_28/ab_<condition>_300s_<seed>.json
```
`live` runs only with a configured provider and is otherwise reported as
`not_run` with the reason.

## 6. Causal traces (counterfactual twins)

```
OPENBLAS_NUM_THREADS=1 python tools/ai_scenarios.py 7 1234 2024 42 --seconds 240 \
    --out artifacts/ai_pass_2026_09_28/causal_traces.json
```

## 7. Live provider (when a credential exists)

Add one of these to `keskustori-v2x/.env` (never to source code) and restart:

```
ANTHROPIC_API_KEY=...                       # hosted Claude (claude-opus-5 by default)
# or
OPENAI_BASE_URL=http://localhost:11434/v1   # local OpenAI-compatible server (Ollama etc.)
KESKUSTORI_AI_MODEL=<model name>
```
Optional: `KESKUSTORI_AI_EFFORT` (default `low`), `KESKUSTORI_AI_FALLBACKS=off`
(disables server-side refusal fallbacks), `KESKUSTORI_AI_TIMEOUT_S`
(default 5), `KESKUSTORI_AI_DECISIONS=off` (decision layer off).
Then `GET /api/ai/status` must report `mode: live` (or `local`) and
`connected: true`, and `tools/ai_ab.py ... --conditions=live` will run.
To make a live run reproducible, record it with a `ReplayLog(path, "record")`
and re-run with `mode="replay"` (see `tests/test_ai_runtime.py`).

## 8. Live server and browser

```
python server.py
```
Endpoints: `/api/ai/status`, `/api/ai/config` (POST), `/api/ai/decisions`,
`/api/ai/decision/{id}`, `/api/perception[?points=true]`,
`/api/perception/object/{track_id}`. Existing browser checks:
`python tools/browser_acceptance.py`.
