# TAMK Bachelor's Thesis Blueprint — Keskustori V2X

> Blueprint only: headings, bullets and notes. The student writes all thesis
> text. The ABSTRACT is not drafted here. Formatting rules: see section 0 of
> the TAMK template (Arial 12, 1.5 spacing, margins L4/R2/T2/B2 cm, justified,
> max 3 heading levels, Level 1 ALL CAPS, levels 2–3 Title Case, APA 7 TAMK).
>
> Filled from: `docs/THESIS_SUMMARY.md` (research questions),
> `docs/THESIS_BLUEPRINT.md` (full plan), `docs/PASS_2026_10_16.md`,
> `docs/AI_ARCHITECTURE.md`, `artifacts/`. Numbers marked **[re-run]** come
> from an older engine version; confirm them on the final version before
> using them (see section 12).

---

## 1. Cover page

- Title: `Safety-Validated AI Decision Support for V2X Emergency-Vehicle Priority`
- Subtitle: `Design and Evaluation of an Urban Traffic Simulation`
- Author: `Prabhjot Singh`
- `BACHELOR'S THESIS`
- `[Month Year]`
- Degree Programme: `Software Engineering`
- Option: `[if applicable]`

---

## 2. ABSTRACT — student writes it alone, no AI

Header block (template order):
- Tampereen ammattikorkeakoulu
- Tampere University of Applied Sciences
- `Software Engineering`
- `[Name of the Option]`
- `SINGH, PRABHJOT:`
- `Safety-Validated AI Decision Support for V2X Emergency-Vehicle Priority`
- `Bachelor's thesis [xx] pages, appendices [x] pages`
- `[Month Year]`

Body: **left empty on purpose.** `Key words:` the student chooses them.

Language and maturity test:
- [ ] Finnish/Swedish school education → tiivistelmä + English abstract
- [ ] Otherwise → one abstract (English or Finnish), serving as the maturity test

---

## 3. USE OF AI IN THESIS

- ☐ No / ☒ Yes
- Names of the tools and versions:
  - Claude (Anthropic), Claude Code with Claude Opus 5.5: thesis planning
  - `[confirm: AI coding assistants used during software development, with versions]`
- Purpose of the use:
  - Planning the thesis structure and format; mapping thesis sections to code and evidence; checking numbers against result files
  - `[confirm: coding and documentation assistance during development]`
- Parts in which AI was used:
  - Thesis blueprint and outline (not thesis text)
  - `[confirm: software modules / docs written with AI assistance]`
- Keep the template's responsibility sentence unchanged.

> **Do not list here** the LLMs used *inside* the simulation (NVIDIA Nemotron
> via OpenRouter; the OpenAI and Anthropic provider code). They are research
> content and belong in chapters 2, 4 and 5.

---

## 4. CONTENTS

- Auto-generated in Word; update at the end.

---

## 5. ABBREVIATIONS AND TERMS

| Term | Meaning |
|---|---|
| API | Application Programming Interface |
| BSM | Basic Safety Message (vehicle position, speed, heading) |
| ETA | Estimated Time of Arrival |
| EVA | Emergency Vehicle Alert |
| ICA | Intersection Collision Alert |
| LiDAR | Light Detection and Ranging |
| LLM | Large Language Model |
| MAP | Map Data message (intersection topology) |
| PDR | Packet Delivery Ratio |
| PVM | Pedestrian (presence) message `[check the term used in the literature]` |
| RSU | Roadside Unit |
| SPaT | Signal Phase and Timing |
| V2I | Vehicle-to-Infrastructure |
| V2V | Vehicle-to-Vehicle |
| V2X | Vehicle-to-Everything |

Optional terms: emergency corridor, signal preemption, minimum green,
all-red interval, freshness limit, deterministic fallback.

---

## 6. Chapters

### 1 INTRODUCTION

- Background and motivation:
  - Ambulances lose time behind queues and at red lights.
  - V2X can warn traffic and signals earlier: EVA reaches 200 m, against 70 m of unaided sight in the model.
  - LLMs are proposed for traffic decisions but are slow and unreliable; traffic safety needs sub-second, deterministic control.
  - A simulation allows repeatable and safe experiments, with safety measured directly.
- Aim and objective:
  - Aim: design and evaluate a V2X traffic simulation in which ambulances gain measurable priority and AI may advise, while safety stays with fixed, tested rules.
  - Objectives:
    1. Simulation of a Finnish city centre.
    2. Emergency priority: corridor, preemption, multi-ambulance arbitration.
    3. AI advisory layer behind a safety gate.
    4. Safety detectors independent of the control logic.
    5. Seeded, reproducible experiments.
- Collaboration partner: `[Solita, internship context — student fills in; nothing in the repository describes it]`
- Research questions (use this exact wording in chapters 1 and 6):
  - **RQ1:** How do simulated V2X messages change vehicle behaviour, and how does message loss affect that change?
  - **RQ2:** How much do an emergency corridor and early signal preemption reduce ambulance travel time while collisions, red-light violations and pedestrian conflicts stay at zero?
  - **RQ3:** Can a cloud-hosted LLM provide traffic advice within the 1–5 second decision window of a real-time simulation?
  - **RQ4:** Does a deterministic validation layer prevent invalid, unsafe or late AI decisions from affecting the simulation?
- Scope and delimitations:
  - In scope:
    - Hand-authored Keskustori-inspired map (16 roads, 18 junctions, 44 crossings, one lane per direction).
    - Simulated vehicles, pedestrians, signals and V2X.
    - Simulated LiDAR and prediction.
    - LLM and fallback decision layers.
    - 2D browser visualisation.
  - Out of scope:
    - Real vehicles, sensors and radios.
    - Safety certification.
    - City-scale traffic demand.
    - Multi-lane roads.
    - An LLM controlling vehicles directly.
- Thesis structure overview:
  - Ch 2: V2X, emergency priority, AI safety, LLM latency.
  - Ch 3: Research approach, scenarios, metrics, validity.
  - Ch 4: Architecture, simulation model, V2X, emergency handling, AI gate, testing.
  - Ch 5: Results per RQ.
  - Ch 6: Answers to RQs, limitations, further research.

### 2 V2X AND TRAFFIC SAFETY

- **2.1 V2X Communication and Message Types** (RQ1)
  - V2V / V2I / V2X; the message set (SAE J2735; ETSI ITS equivalents)
  - BSM, SPaT, MAP, PVM, EVA, ICA: content, rate (10 Hz; MAP 1 Hz), range
  - Channel effects: range, packet loss, latency, message age
  - Table 1 (message types)
- **2.2 Emergency Vehicle Priority and Signal Preemption** (RQ2)
  - Yielding to emergency vehicles (Finnish traffic law); emergency corridor practice
  - Signal timing: minimum green, yellow, all-red clearance (MUTCD 4D.17 is cited in the code)
  - Preemption: request → transition → green
- **2.3 Rule-Based Safety and AI Advisory Systems** (RQ4)
  - Deterministic vs learned control
  - Simplex architecture, runtime monitors, safety shields
  - Validation of AI output: schemas, bounds, fallback
- **2.4 Large Language Models and Latency Constraints** (RQ3)
  - LLMs in driving and traffic management; hallucination; structured output
  - Cloud inference latency vs real-time deadlines; staleness
- **2.5 Related Work** (optional)
  - Simulators: SUMO, Veins, CARLA; why a custom engine was used
- Sources: verify every one; no Wikipedia; standards cited as (SAE J2735, 2024)

### 3 RESEARCH METHOD

- **3.1 Research Approach**
  - Design science / constructive approach: build → test → measure → improve, repeated over 9 documented development passes (Sep–Nov 2026)
  - No user surveys or interviews
- **3.2 Test Scenarios and Metrics**
  - Scenarios:
    - Normal traffic (70 vehicles / 40 pedestrians)
    - Ambulance before and after the corridor
    - Scripted scenes: queue, moving traffic, zebra, turns
    - Multi-ambulance scenes (11 scenes, 55 ambulances)
    - V2X ideal vs 70 % message loss
    - LLM advice (OpenRouter / Nemotron)
  - Runs: 6 seeds (7, 1234, 2024, 42, 99, 5) × 620 s, 2 ambulances per run = 12 dispatches
  - Metrics:
    - Collisions, red-light violations, pedestrian under-yields
    - Ambulance dispatch → arrival, ambulance stopped time
    - Yield share per encounter
    - LLM latency, fresh / stale / rejected decisions
  - Table 2 (scenarios), Table 3 (metrics and how each is measured)
- **3.3 Validity and Reliability**
  - Fixed random seeds, so every run is reproducible
  - Before/after comparisons against archived engine versions (`attic/`)
  - Safety detectors independent of the control logic (`src/safety/`)
  - Automated test suite and browser acceptance checks
  - Threats: one map, simulated sensors and radio, small LLM sample

### 4 SYSTEM DESIGN AND IMPLEMENTATION

- **4.1 Requirements and Architecture**
  - Functional and safety requirements; principle "AI may only advise"
  - Components: map → engine → V2X → perception → AI layer → server → browser
  - Figure 1 (architecture); source: `docs/THESIS_BLUEPRINT.md` §C1
- **4.2 Simulation Model**
  - Map `data/maps/keskustori.json`; loader `src/road_network.py`
  - Vehicles: lane position + lateral offset, speed factors, smooth turns, indicators
  - Pedestrians: sidewalks, kerb waiting, crossings; vehicle yielding
  - Signals: `src/intersection_manager.py` (7 s minimum green, 4 s yellow, 2.5 s all-red)
  - Fixed 60 Hz time step; `src/simulation_engine.py`
  - Figure 2 (map screenshot)
- **4.3 V2X Messaging**
  - `src/v2x_bus.py` (messages), `src/v2x_channel.py` (range, loss, latency), `src/v2x_events.py` (causal log)
  - EVA is range- and loss-gated; ICA is range-gated; SPaT and PVM are credited but not radio-dependent; preemption is engine-side (not radio-gated)
  - Figure 3 (message sequence)
- **4.4 Emergency Vehicle Handling**
  - **4.4.1 Corridor Formation**: cars ahead (120 m) and oncoming (80 m) signal, then pull aside to the kerb; ambulance offset up to 2.6 m; return to lane afterwards
  - **4.4.2 Signal Preemption**: request when the ETA is ≤ 13.5 s (max 200 m); state machine REQUEST → VALIDATE → TRANSITION → ACTIVE → RECOVERY; Figure 4
  - **4.4.3 Multi-Ambulance Arbitration**: `src/emergency_arbiter.py`; frozen ranking, one served approach at a time, box reservation
  - Figure 5 (corridor screenshot)
- **4.5 AI Advisory Layer and Safety Gate**
  - Pipeline: perception (simulated LiDAR) → prediction → context → LLM or deterministic fallback → schema check → safety check → freshness check (1 / 2 / 5 s) → executor → ledger
  - AI may only slow a vehicle, request priority for an ambulance, or choose among legal turns
  - Any failure (late, malformed, unsafe, stale) → the deterministic fallback decides
  - Providers: OpenRouter (Nemotron), OpenAI and Anthropic (implemented, not live-tested)
  - Figure 6 (safety gate); files `src/ai/`, `src/safety/ai_validator.py`
- **4.6 Testing**
  - pytest suite (56+ files); latest complete run 859 passed, 0 failed (2026-11-09) **[re-run after the 11-10 changes]**
  - Browser acceptance in headless Chromium: 45 / 45 (2026-11-03)
  - Measurement tools in `tools/`; evidence in `artifacts/`

### 5 RESULTS

- **5.1 Safety Results** (RQ2)
  - 6 seeds × 620 s: 0 vehicle collisions, 0 pedestrian collisions, 0 red-light violations, 0 pedestrian under-yields, 0 gridlocks **[re-run]**
  - Table 4 (safety per run); source `final_2026_10_22/six_seed/summary.txt`
- **5.2 Emergency Response Time** (RQ2)
  - 12 dispatches: arrival mean 25.44 → 19.16 s (−24.7 %), worst 36.07 → 26.50 s; stopped time 35.98 → 14.35 s **[re-run]**
  - Scripted queue scene: stop line reached at 36.98 → 18.50 s; longest stop 9.68 → 0 s
  - Multi-ambulance scenes: 52 → 55 of 55 passed; collisions 4 → 0; longest wait 165.4 → 18.5 s (`artifacts/multi_ev_2026_11_10/comparison.md`)
  - Table 5 (before/after), Table 6 (multi-ambulance)
- **5.3 Effect of V2X Message Loss** (RQ1)
  - Yield share per encounter: 0.998 (ideal) vs 0.603 (70 % loss); PDR 1.00 vs 0.30; AUC 1.0
  - Exposure doubled under loss (the ambulance is slower, so it stays in range longer); explain why the metric is per encounter
  - Figure 7 (yield share)
- **5.4 LLM Response Time** (RQ3)
  - Nemotron answered in 12.7–169 s against the 1–5 s window; all live answers were stale and rejected
  - One controlled decision passed the full chain (AI-00062, 95.4 s)
  - Small sample: 10 requests, 6 answered
  - OpenAI: not measured (no API key) — say so
  - Figure 8 (latency vs window)
- **5.5 Validation of AI Decisions** (RQ4)
  - Malformed, unsafe and late decisions rejected in tests (157 AI tests)
  - AI attached but inactive → engine identical tick-for-tick **[re-run]**
  - 3 defects found and fixed by the validation design
  - Table 7 (validation outcomes)
- **5.6 Driving Realism** (optional, secondary)
  - Heading snaps 8 447 → 2; position jumps 67 → 2; cost: 24 % fewer completed turns

### 6 DISCUSSION

- Answer RQ1 → RQ4, in order, using the exact wording from chapter 1
- Compare with theory: V2X range vs perception (2.1); preemption timing vs safety intervals (2.2); Simplex-style safety gate (2.3); LLM latency (2.4)
- Reliability, validity and ethics: seeds, independent detectors, honest negative results; no personal data
- Limitations:
  - Simulation only; hand-made map; one lane per direction
  - Simulated LiDAR and radio
  - Small LLM sample; OpenAI not tested
  - Simulation slower than real time on the development laptop
  - 2 last-resort turn releases; one 210 s transient queue
- Was the work successful? `[student's own assessment]`
- Development suggestions for Solita: `[student]`
- Further research:
  - Local or low-latency LLM
  - LLM for slower tasks (planning, scenario setup, offline analysis)
  - Real LiDAR data; multi-lane roads; partial V2X penetration
- Optional: split into 6 DISCUSSION + 7 CONCLUSIONS

---

## 7. REFERENCES

- APA 7 (TAMK version); alphabetical; every citation has a list entry
- Candidates to verify:
  - Hevner et al. (2004); Peffers et al. (2007) — method
  - SAE J2735; ETSI ITS (CAM / DENM)
  - SUMO; Veins; CARLA
  - Simplex architecture
  - LLMs for autonomous driving
  - Finnish road traffic act (yielding to emergency vehicles)

## 8. APPENDICES

- Appendix 1. Test configuration (seeds, populations, channel settings)
- Appendix 2. Full results tables (per seed and per dispatch)
- Appendix 3. Example LLM prompt and response (AI-00062)
- Appendix 4. Reproduction commands (optional)

---

## 9. Research question map

| RQ | Exact wording | Theory (ch 2) | Method (ch 3) | Implementation (ch 4) | Result (ch 5) | Answered in (ch 6) |
|---|---|---|---|---|---|---|
| RQ1 | How do simulated V2X messages change vehicle behaviour, and how does message loss affect that change? | 2.1 | 3.2 (ideal vs 70 % loss) | 4.3 | 5.3 | 6, RQ1 |
| RQ2 | How much do an emergency corridor and early signal preemption reduce ambulance travel time while collisions, red-light violations and pedestrian conflicts stay at zero? | 2.2 | 3.2 (6 seeds, scripted and multi-ambulance scenes) | 4.4 | 5.1, 5.2 | 6, RQ2 |
| RQ3 | Can a cloud-hosted LLM provide traffic advice within the 1–5 second decision window of a real-time simulation? | 2.4 | 3.2 (LLM runs) | 4.5 | 5.4 | 6, RQ3 |
| RQ4 | Does a deterministic validation layer prevent invalid, unsafe or late AI decisions from affecting the simulation? | 2.3 | 3.3 (tests) | 4.5, 4.6 | 5.5 | 6, RQ4 |

## 10. Figure and table checklist

| # | Type | Title (Title Case) | Chapter | Source / own | Done |
|---|---|---|---|---|---|
| 1 | Table | V2X Message Types | 2.1 | own, from `src/v2x_bus.py` | [ ] |
| 2 | Table | Test Scenarios | 3.2 | own | [ ] |
| 3 | Table | Evaluation Metrics | 3.2 | own | [ ] |
| 1 | Figure | System Architecture | 4.1 | own, `THESIS_BLUEPRINT.md` §C1 | [ ] |
| 2 | Figure | Keskustori Road Network | 4.2 | own screenshot | [ ] |
| 3 | Figure | V2X Message Sequence | 4.3 | own, §C2 | [ ] |
| 4 | Figure | Signal Preemption State Machine | 4.4 | own | [ ] |
| 5 | Figure | Emergency Corridor in the Simulation | 4.4 | own, `browser_2026_11_03/S2_queue_2_corridor_full.png` | [ ] |
| 6 | Figure | AI Advice Safety Gate | 4.5 | own | [ ] |
| 4 | Table | Safety Results per Run | 5.1 | own, `six_seed/summary.txt` | [ ] |
| 5 | Table | Ambulance Response Time Before and After | 5.2 | own, `PASS_2026_10_16.md` §4, §5b | [ ] |
| 6 | Table | Multi-Ambulance Scenes | 5.2 | own, `multi_ev_2026_11_10/comparison.md` | [ ] |
| 7 | Figure | Yield Share Under Message Loss | 5.3 | own, `v2x_packet_loss_encounters.json` | [ ] |
| 8 | Figure | LLM Latency Versus Decision Window | 5.4 | own, `openrouter_live_2026_10_06/` | [ ] |
| 7 | Table | AI Validation Outcomes | 5.5 | own | [ ] |

Every figure needs alt text. Table titles go above the table; figure titles go below.

## 11. Submission checklist (TAMK / Wihi)

- [ ] Official Word template; Contents updated
- [ ] Use of AI page completed
- [ ] Abstract written without AI and approved (maturity test)
- [ ] Employer statement via Wihi (Solita)
- [ ] Originality pre-check (Turnitin / Wihi)
- [ ] Seminar presentation agreed
- [ ] Published in Theseus; link in Wihi

---

## 12. Notes for the student (not part of the thesis)

Evidence status on 2026-11-11:

- Full test suite **859 passed, 0 failed** on 2026-11-09 (`full_suite_2026_11_09.txt`).
- After that run, the engine changed again: multi-ambulance arbitration (`src/emergency_arbiter.py`) and the LiDAR traffic-flow importer (`src/traffic_flow.py`). Before quoting final numbers:
  1. Run the full suite once more.
  2. Re-run the six-seed batch (`tools/realism_ab_batch.py`), so 5.1 and 5.2 match the final engine.
- Both of those changes are undocumented in `docs/`. The traffic-flow importer is not mapped to any RQ: leave it out, or mention it as future work.
- The 2026-11-10 multi-ambulance comparison found **4 collisions in the engine before arbitration**. The "0 collisions" claim therefore holds for single-ambulance runs and for the final engine, not for every earlier version. Say so in 5.2.
- The code is still not committed (some files staged, many modified). Commit and tag the version the thesis evaluates.
- The V2X on/off/fog comparison and the AI A/B are from before the realism pass. Re-run them only if you use them (RQ1 and RQ4 can be answered without them).
