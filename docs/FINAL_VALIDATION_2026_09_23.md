# Final validation — traffic compliance, emergency priority, LiDAR import

Written for: engineers and a thesis supervisor deciding what in this
simulation can now be relied on, and what cannot.

Covers the pass that ran 2026-09-21 to 2026-09-23. Companion document:
[`PASS_2026_09_22.md`](PASS_2026_09_22.md), which records the six defects
this pass found by measurement, with the traces that found them. This
document is the acceptance evidence.

**The summary in one paragraph.** Red-light compliance, pedestrian
yielding, emergency priority and LiDAR import all now do what they claim,
and each claim below is backed by a simulation trace rather than by a
passing test. Six real defects were found and fixed, three of which were
pre-existing and three of which this pass introduced and then caught. One
safety gap remains open and unmodelled (pedestrians standing in the
carriageway, section K), and performance at high density is outside the
60 Hz budget. Nothing here should be read as "the simulation is correct";
it should be read as "these specific properties were measured, on these
runs, and here are the numbers".

---

## A. Files changed

**New**

| file | lines | what it is |
|---|---|---|
| `src/lidar/import_service.py` | 624 | Import → Preview → Validate → Apply workflow; every refusal carries a stable `code` |
| `src/safety/pedestrian_conflict.py` | 712 | independent pedestrian-conflict detector (read-only) |
| `docs/PASS_2026_09_22.md` | 320 | the six defects, with the measurements that found them |
| `tools/import_lidar.py` | 353 | documented CLI: local processing or against a running server |
| `tools/trace_scenarios.py` | 265 | the RED / PEDESTRIAN / EMERGENCY / LIDAR traces quoted below |
| `tools/final_measurements.py` | 171 | every figure in this report, re-measured on the final engine |
| `tools/browser_lidar_import.py` | 122 | drives the import panel in a real browser |
| `tools/run_stress.py` | 75 | high-density soak with every invariant checked |
| `tools/bisect_stall.py` | 60 | attributes a stall to a specific fix by reverting one at a time |

**Modified**

| file | what changed |
|---|---|
| `src/simulation_engine.py` | speed-aware signal approach onset; `_enforce_signal_stop_line` swept guard; `_can_stop_safely` yellow commit; `_arc_release_blocker`; U-turn arcs and the `finally` that stops validation deleting an arc; emergency preemption withdrawal and gate backstop; ETA and yield-count on `EmergencyMission`; new metrics |
| `src/v2x_events.py` | per-type retention, so a flood of SPaT cannot evict the one EVA episode |
| `server.py` | seven `/api/lidar/*` endpoints; `signals` added to `/api/metrics` |
| `static/index.html` | TRAFFIC, EMERGENCY, V2X and LIDAR panels (+~250 lines) |
| `README.md` | "Importing a real LiDAR scan": formats, CLI, API table |

Eight test files were added (section B). There is no VCS in this working
copy, so this list is maintained by hand and by timestamp, not by a
`git diff` — treat it as a guide to where to look, not as a proof of
completeness.

---

## B. Tests added

134 new tests. Suite total **538**.

| file | tests | covers |
|---|---|---|
| `tests/test_lidar_import_workflow.py` | 31 | import/preview/validate/apply, every rejection code |
| `tests/test_signal_compliance_hard.py` | 31 | red, yellow, tunnelling, queues, preemption |
| `tests/test_lidar_import_api.py` | 23 | the seven HTTP endpoints end to end |
| `tests/test_pedestrian_conflict.py` | 21 | crossing, entering, multiple, queued, clearing |
| `tests/test_emergency_priority.py` | 14 | dispatch → warn → yield → preempt → arrive → clear |
| `tests/test_v2x_causal_chains.py` | 6 | EVA / PVM / SPaT each tied to a real state change |
| `tests/test_no_teleportation.py` | 4 | continuity of rendered motion, incl. arc release |
| `tests/test_stress_invariants.py` | 4 | invariants under load |

The 20 tests the task named are all present; the mapping is in section C.

---

## C. Tests passed / failed

**Complete suite, final engine: 537 passed, 1 skipped, 0 failed**, in
65 m 42 s (`artifacts/pytest_full_final3.txt`, run with
`-p no:cacheprovider --ignore=tests/browser_demo.py`).

**The skip, precisely.**
`test_geometry_and_lifecycle.py::test_waiting_to_turn_round_still_gets_retried`
skips with "no vehicle reached a dead end in this window". That is a
conditional skip, not a disabled test, but it is worth being exact about
what is therefore unproven. Dead-end U-turns themselves happen constantly
and do get their arcs — `_assign_uturn_arc` fires 46 times in that test's
own scenario, 95 times at 70 v / 40 p and 75 times at 120 v / 60 p. What
never occurs is a vehicle having to *wait* for a clear landing before
turning round: `awaiting_uturn` was set 0 times in every configuration
checked. So the U-turn geometry is exercised; the wait-then-retry branch
is not, by any run in this suite, and a test that skips itself when its
precondition does not arise will not tell you when that stops being true.

`browser_demo.py` is excluded because it drives a browser against a server
that must already be running; it is covered instead by the acceptance runs
below.

**The run before this one failed, and that mattered.** Three tests failed
at 25 vehicles / 25 pedestrians — one vehicle/pedestrian collision at
0.000 m and a 149.1 s stall — after every targeted suite for every phase
had already passed. They were one defect, introduced by this pass's own
fix 5, and it is written up as defect 6 in the companion document and
re-stated in section E. It is the reason this report leads with traces
rather than with a pass count.

### The 20 required tests

| # | requirement | test |
|---|---|---|
| 1 | vehicle stops at red | `test_signal_compliance_hard.py::test_a_normal_vehicle_cannot_cross_a_red_stop_line`, `::test_a_low_speed_vehicle_cannot_creep_across_a_red_line` |
| 2 | no tunnelling at high speed / low tick rate | `::test_a_vehicle_cannot_tunnel_across_a_red_line_at_a_coarse_tick`, `::test_a_high_speed_vehicle_cannot_cross_a_red_line`, `::test_enforcement_does_not_depend_on_the_ramp_alone` |
| 3 | yellow decided by stopping distance, not distance alone | `::test_a_vehicle_far_out_on_yellow_stops_rather_than_racing_the_light`, `::test_a_vehicle_committed_on_yellow_continues_and_is_counted_as_such`, `::test_green_to_yellow_at_distance_produces_a_stop_not_a_commitment` |
| 4 | crosswalk occupied → vehicle yields | `test_pedestrian_conflict.py::test_a_vehicle_stops_for_a_pedestrian_already_crossing`, `::test_a_vehicle_slows_for_a_pedestrian_entering_the_crossing`, `::test_several_pedestrians_on_one_crossing_are_all_yielded_to` |
| 5 | vehicle resumes after pedestrian clears | `::test_a_vehicle_resumes_once_the_pedestrian_has_cleared`, `::test_a_queue_resumes_in_order_after_the_crossing_clears` |
| 6 | emergency requests preemption | `test_emergency_priority.py::test_an_approaching_emergency_vehicle_requests_preemption` |
| 7 | emergency does not wait out an unnecessary red | `::test_preemption_serves_the_emergency_green_sooner_than_the_plan` |
| 8 | yellow / all-red intervals still respected | `::test_preemption_never_skips_yellow_or_all_red` |
| 9 | emergency clears quickly | `::test_dispatch_warn_yield_preempt_arrive_clear` |
| 10 | nearby vehicles yield | `::test_yield_is_full_strength_inside_the_full_range` |
| 11 | no yielding outside the corridor | `::test_far_opposing_traffic_is_not_braked`, `::test_a_vehicle_outside_the_alert_range_does_not_yield` |
| 12 | LiDAR import works | `test_lidar_import_workflow.py` (31), `test_lidar_import_api.py` (23) |
| 13 | invalid LiDAR rejected with a reason | `test_lidar_import_workflow.py::test_las_is_refused_with_the_reason_it_is_refused`, `::test_garbage_with_a_valid_extension_is_reported_as_unreadable`, `::test_a_scan_with_too_few_points_is_refused`, `::test_a_scan_in_the_wrong_units_is_refused_as_degenerate`, and one per remaining code |
| 14 | candidate map generated | `::test_a_real_file_imports_and_reports_every_promised_statistic`, `::test_preview_returns_drawable_geometry_marked_as_a_candidate` |
| 15 | candidate does not auto-replace | `::test_a_candidate_map_never_applies_itself`, `::test_apply_is_refused_with_a_stated_reason`, `::test_the_whole_workflow_leaves_the_authoritative_map_byte_identical` |
| 16 | V2X produces a measurable behaviour change | `test_v2x_causal_chains.py::test_each_chain_occurs_in_live_traffic_with_a_real_slowdown` |
| 17 | no vehicle overlap | `test_traffic_flow.py::test_no_collisions_at_any_density` |
| 18 | no pedestrian/vehicle collisions | same, reported separately as `vehicle_pedestrian_collisions` |
| 19 | no permanent deadlocks | `test_intersection_progression.py::test_no_permanent_stall_at_any_density`, `test_stress_invariants.py::test_no_permanent_deadlock_under_load` |
| 20 | no teleportation | `test_no_teleportation.py` (4) |

### Acceptance runs

| run | result | artifact |
|---|---|---|
| browser acceptance, real Chromium, live server | **22/22** | `artifacts/browser_acceptance_final2.txt` |
| LiDAR import panel, real browser | **12/12** | `artifacts/browser_lidar_import.json` |
| live server, 37,350 ticks (10.4 sim-min) at 70 v / 40 p | 0 collisions, 0 red violations, 0 server errors | `artifacts/final_server2.log` |
| stress, 120 v / 60 p, 180 s | 0 collisions, 0 violations, longest stall 29.3 s, nothing stuck | `artifacts/stress/stress_final.txt` |

### Panels

Every field the task named is on the page and fed from `/api/metrics` or
`/api/emergency`, not from a literal:

| panel | fields |
|---|---|
| TRAFFIC | signal state (`#tr-signals`, G/Y/all-red), vehicles stopped (`#tr-stopped`), red violations (`#tr-violations`), stop-line guard holds (`#tr-guard`), pedestrian conflicts (`#tr-ped-conflicts`, `#tr-ped-under`) |
| EMERGENCY | label, status, target, distance, speed, ETA (estimate, with its method on hover), vehicles yielding, signals preempted (`static/index.html:2606`) |
| V2X | message type, sender, receiver, distance, speed before, speed after, response — verified live as "4/4 cards" |
| LIDAR | file, point count, ground points, road regions, objects, road network (segments/junctions), candidate map status, preview canvas |

The ETA carries its estimation method rather than presenting a bare
number, and reads `—` when it cannot be computed (a stationary vehicle has
no ETA) instead of showing a fabricated one.

---

## D. Red-light compliance — evidence

Not "the violation counter reads 0". The counter read 0 before this pass
too, and was wrong: at `dt` = 1.0 s and 45 m/s a vehicle crossed 5.00 m
past the line. At 60 Hz it never did, which is why every prior run looked
clean. Compliance was a property of the tick rate.

**Trace** (`artifacts/traces/red_light.txt`) — one vehicle, 60 m out at
12.0 m/s, signal held RED for 25 s then GREEN. `gap` is bumper to stop
line:

```
t=  0.00s  RED    speed  12.000 m/s   gap 59.8
t=  3.00s  RED    speed   8.880 m/s   gap 24.95     <- braking has begun
t=  5.00s  RED    speed   3.698 m/s   gap 13.16
t= 10.00s  RED    speed   0.414 m/s   gap 5.69
t= 19.00s  RED    speed   0.000 m/s   gap 4.78      <- stopped, 4.78 m short
t= 25.00s  GREEN  speed   0.043 m/s   gap 4.78      <- released
t= 27.00s  GREEN  speed   5.243 m/s   gap -0.55     <- crosses on GREEN
independent detector: red-light violations = 0, stop-line guard holds = 0
```

The vehicle never reached the line on red, and crossed only after the
phase changed. Guard holds are 0, and that is the point: the
swept-geometry backstop never had to fire, because the approach logic
stopped the vehicle first.

**That the backstop is reachable** is shown separately — it fires at
`dt` = 1.0 s / 90 m/s. A backstop never demonstrated to fire is not
evidence of anything.

**Across live traffic**, 40 vehicles / 25 pedestrians, 120 s
(`artifacts/final_measurements.json`):

| | seed 1234 | seed 4242 |
|---|---|---|
| red-light violations | **0** | **0** |
| stop-line guard holds | **0** | **0** |
| stop-line crossings | 120 | 119 |
| of which on green | 113 | 114 |
| committed yellow crossings | 1 | 1 |
| valid stops | 46 | 43 |
| green releases | 44 | 40 |

The single committed-yellow crossing per seed is a genuine dilemma-zone
commit — a vehicle whose own stopping distance exceeded the gap remaining.
Before this pass there were five per run, and all five were vehicles that
could have stopped safely.

The detector in `src/safety/signal_compliance.py` reads only geometry and
signal state. It does not read any control-layer flag, so it cannot be
satisfied by the engine declaring itself compliant.

---

## E. Pedestrian yielding — evidence

**Trace** (`artifacts/traces/pedestrian.txt`) — vehicle 45 m out at
10 m/s, pedestrian pinned mid-crossing for 15 s, then released:

```
t=  0.00s  ped CROSSING  vehicle 10.000 m/s  gap 44.83  ped factor 1.0
t=  3.00s  ped CROSSING  vehicle  5.233 m/s  gap 18.11  ped factor 0.523
t=  5.00s  ped CROSSING  vehicle  1.818 m/s  gap 11.67  ped factor 0.182
t= 15.00s  ped CROSSING  vehicle  0.009 m/s  gap  8.27  ped factor 0.001
t= 16.00s  ped CROSSING  progress 0.65   (pedestrian released)
t= 19.00s  ped SIDEWALK  vehicle  1.475 m/s  gap  7.82  ped factor 1.0
t= 21.00s  ped SIDEWALK  vehicle  6.675 m/s  gap -0.37  ped factor 1.0
```

DECELERATE → STOP → wait → resume, and the yield factor returns to 1.0 the
tick the crossing clears, not on a timer.

**The discrimination requirement** — "only vehicles whose predicted path
conflicts should yield" — is what the independent detector exists to
check, because a zero collision count is equally consistent with yielding
to everything. 40 v / 25 p, 120 s:

| | seed 1234 | seed 4242 |
|---|---|---|
| distinct encounters / resolved | 15 / 15 | 24 / 24 |
| justified yields | 2,138 | 3,698 |
| **under-yields** (in conflict, did not yield, could no longer stop) | **0** | **0** |
| hard over-yields (stopped dead for a non-conflict) | **0** | 266 |
| yield precision | 0.765 | 0.637 |
| vehicle/pedestrian collisions | **0** | **0** |

266 hard over-yields on seed 4242 is a real cost, traced to 4 vehicles
over 4.4 s: the engine's "pedestrian frozen in my lane" rule and the
detector's body-path definition disagree about that case. The engine is
the more cautious of the two. It is reported rather than tuned away.

**The defect this section nearly shipped with.** At 25 v / 25 p,
vehicle_0001 stopped mid-turn correctly yielding to ped_0009, and this
pass's own turn-arc stall release then moved it 1.2 m *into* the
pedestrian — footprint gap 0.000 m — because dropping a turn arc is a
teleport and had not been checked as one. Worse, a stalled pedestrian
needs 0.5 m of clearance to inch past a stopped car, so at 0.000 m neither
could move: the car waited for the pedestrian for the remaining 140 s of
the run. Fixed by gating the release on the engine's existing teleport
landing check. The regression test asserts the invariant directly, and
fails at −0.151 m without the fix.

---

## F. Emergency priority — evidence

**Trace** (`artifacts/traces/emergency.txt`), ambulance EV-01 dispatched
into 40 vehicles / 25 pedestrians:

```
t+  0.02s  RESPONDING  dist 252.9 m  speed  7.58 m/s  yielding 0  ETA 33.4
t+  8.02s  RESPONDING  dist 167.1 m  speed 11.52 m/s  yielding 3  ETA 14.5
t+ 14.02s  RESPONDING  dist  99.9 m  speed 10.30 m/s  yielding 4  ETA  9.7
t+ 40.02s  RESPONDING  dist  34.3 m  speed  4.78 m/s  yielding 7  ETA  7.2
t+ 42.02s  AT_SCENE    dist  20.7 m  speed  8.93 m/s  yielding 8
t+ 61.75s  mission CLEARED, vehicle removed
safety: VV 0  VP 0  red violations 0  emergency exceptions 0
```

Four seeds, dispatch to cleared:

| seed | arrived | cleared | max EV stall | VV | VP | red violations |
|---|---|---|---|---|---|---|
| 1234 | 41.5 s | 61.7 s | 6.0 s | 0 | 0 | 0 |
| 4242 | 27.0 s | 38.1 s | 0.0 s | 0 | 0 | 0 |
| 777 | 36.5 s | 48.4 s | 0.0 s | 0 | 0 | 0 |
| 2026 | 23.3 s | 35.6 s | 0.0 s | 0 | 0 | 0 |

`emergency exceptions 0` is the load-bearing number: the ambulance was
given priority **without** any exemption from the red-light rule. It is
never driven into an occupied intersection — the intersection entry gate
applies to it too. What this pass changed is that an emergency vehicle now
also gets the bounded `INTERSECTION_GATE_MAX_HOLD_S` backstop on the
exit-blocked branch that every other vehicle already had.

**Honest comparison.** Pre-session, seed 1234 cleared in 50.7 s against
61.7 s now. That is *slower*, and the cause is this pass's speed-aware
yellow commit, measured by reverting that one change and nothing else
(50.7 s with the old commit rule, 60.3 s with the new one, same engine
otherwise). Vehicles that would previously have run the yellow now stop,
which puts more stationary traffic in the ambulance's way. The trade was
made knowingly: the old yellow behaviour was a genuine compliance failure,
and clearing an emergency 11 s sooner is not a reason to keep it.

---

## G. Emergency signal preemption — evidence

State machine REQUEST → VALIDATE → TRANSITION → ACTIVE → RECOVERY, from
the same trace:

```
t+  0.02s  mission RESPONDING
t+ 17.18s  preemption intersection_main: TRANSITION
t+ 31.12s  preemption intersection_main: ACTIVE
t+ 41.50s  mission AT_SCENE
t+ 46.35s  preemption intersection_main: RECOVERY
t+ 61.75s  mission CLEARED
preemption episodes 1, withdrawals 4, emergency gate releases 115
```

**Minimum yellow and all-red are not skipped.** 13.9 s elapse between
TRANSITION and ACTIVE: the conflicting phase is walked down through its
minimum green, then yellow, then all-red, before the emergency direction
gets green. `test_preemption_never_skips_yellow_or_all_red` asserts this
against the interval constants rather than against a recorded number.

**Withdrawals are a fix, not noise.** A preemption request that is holding
red over the very vehicle blocking its own ambulance's exit is withdrawn
after `EMERGENCY_PREEMPT_YIELD_BACK_S`. Without it, one run had the
ambulance stationary for 47.8 s at its own green, blocked by a car its own
preemption was holding at a red. The live server recorded four such
withdrawals, each naming the blocker:

```
tick 19267  vehicle_0070 at intersection_main  blocker vehicle_0023  held 4.02 s
  reason: preemption was holding the vehicle blocking this emergency vehicle's exit
```

---

## H. LiDAR import — evidence

**Import → Preview → Validate → Apply.** A scan cannot replace the running
map by being imported. Applying is a separate, confirmed request, and is
refused for any candidate that is not usable for simulation.

**Trace** (`artifacts/traces/lidar_import.txt`), a synthetic full-city
scan written to a real `.pcd` file:

```
1 file imported    trace_full_scan.pcd  6.0 MiB
2 cloud processed  150,403 points -> 117,517 after preprocessing
  bounding box     [-159.955, -159.916, -0.082] .. [829.803, 899.898, 0.196]
3 environment      ground 117,517 pts, 1 road region, carriageway 28,945 m2,
                   0 objects, 121 markings
4 road graph       139 nodes, 160 edges, connected=True
5 candidate map    160 road segments, 322 lanes, 26 intersections, valid=True
6 preview          160 roads drawable, is_candidate_only=True
7 apply            REFUSED [not_usable_for_simulation]
  authoritative map untouched: True
  pipeline 5.01 s, total 5.37 s
```

The refusal is the designed outcome and it states why: a point cloud
contains no signal plans, sidewalks or spawn points, so a scan-derived
candidate supplies geometry and nothing else. `data/maps/keskustori.json`
is written by no step of this workflow.

**In the browser**, 12/12 checks against the real panel: supported formats
listed before any file is chosen; point count, ground points, 269
segments / 24 junctions and candidate status all displayed; the candidate
drawn on a preview canvas (1,649 non-empty pixels) under the label
"CANDIDATE preview — the running map is unchanged"; Apply refused with
`Not applied [structurally_invalid]` shown to the user; `/api/road-network`
returning 16 roads before and after.

**Formats.** Read: `.pcd` (ascii, binary), `.ply` (ascii, binary either
endianness), `.xyz` / `.txt` / `.pts`, `.csv`. Refused with a stated
reason: `.las`, `.laz`, `.e57`, `.bin`, and PCD `binary_compressed`.
Limits 100 points to 512 MiB.

**Sixteen stable rejection codes**, each with an actionable message.
Fourteen are raised during validation and import (`not_found`,
`not_a_file`, `empty_file`, `too_large`, `no_extension`,
`unsupported_format`, `unknown_format`, `unreadable_file`,
`too_few_points`, `non_finite_coordinates`, `degenerate_extent`,
`unknown_import`, `no_storage_dir`, `no_candidate`); two more can only
come from `apply()` itself (`structurally_invalid`,
`not_usable_for_simulation`). Both of the apply-time codes were observed
in this pass's acceptance runs — `not_usable_for_simulation` on the
synthetic city scan, `structurally_invalid` on `sample_scan.pcd` in the
browser.

**Both interfaces exist**, as required:

```
python tools/import_lidar.py path/to/scan.pcd                  # local, touches nothing
python tools/import_lidar.py scan.pcd --server http://localhost:8000
POST /api/lidar/upload?filename=scan.pcd                       # raw bytes
POST /api/lidar/imports/{id}/apply                             # requires {"confirm": true}
```

---

## I. V2X causality — evidence

The requirement was that no displayed event may be decorative. Each
episode in the ledger is keyed to a real state change, and the panel shows
sender, receiver, distance, speed before, speed after, and response.

From the live browser run:

```
ICA   Vehicle vehicle_0042      -> vehicle_0007  52.0 m  YIELD  7.17 -> 6.85 m/s
SPAT  Signal intersection_mid_e -> vehicle_0020  32.8 m  SLOW   7.04 -> 3.84 m/s
                                   (browser_acceptance_final2.txt, check 18:
                                    4/4 cards carried sender + receiver +
                                    before/after speed)
PVM   vehicle_0028 yielding, reason PVM, 12.2 m from the nearest pedestrian,
      now 0.69 m/s                 (same run, check 11)
EVA   vehicle_0023 10.65 -> 0.0, vehicle_0018 10.98 -> 0.1,
      vehicle_0025 11.83 -> 0.04, vehicle_0013 11.58 -> 0.21 m/s
                                   (same run, check 17; peak 11 in range)
```

From the scenario trace on the same engine, the EVA episode in full: **1
episode, 14 vehicle responses, 14 of them with a measured slowdown** (e.g.
vehicle_0005 at 51.6 m: 4.27 → 0.00 m/s). A response with no speed change
is not recorded as one, which is why those two counts are equal rather
than the second being smaller.

**SPaT was connected to nothing before this pass** — broadcast, displayed,
and causally inert. It is now linked to the vehicle's own braking, with
the caveat stated on the wire that a signal is visible without V2X too. So
the link is *correlation with a stated confound*, not a claim that V2X
caused the stop. `test_green_produces_no_spat_response` and
`test_spat_is_only_credited_inside_spat_range` keep it honest.

**Retention was itself a defect.** A single shared 120-event window meant
the noisiest type evicted every other: with an ambulance actively
responding, the entire EVA episode was gone from the ledger and 16 of 17
browser checks failed. Retention is now per type with a floor, still
bounded in total.

---

## J. Performance impact

**The absolute tick cost is not reproducible on this machine and should
not be quoted to three significant figures.** At 70 v / 40 p:

| measurement | harness | result |
|---|---|---|
| previous session | `final_measurements.py` (300 warm-up, 1800 timed) | 14.178 ms |
| this session, 3 reps | same harness | 19.485, 19.525, **19.471** ms |
| this session, A/B harness | 600 warm-up, 3600 timed | 21.43 / 21.55 ms |

Rows 1 and 2 are the *same tool* on engines that differ only by the
arc-release gate, which row 3 shows costs nothing measurable — so the 37%
gap between them is machine state (thermal, background load), not code.
Within a session the same harness repeats to 0.06 ms. Across sessions it
does not, and the two harnesses are not comparable to each other either.

So every performance claim here is a same-process A/B:

| change | with | without | cost |
|---|---|---|---|
| arc-release landing check (fix for defect 6) | 21.43 ms | 21.55 ms | none measurable |

| density | ms/tick (this session) | sustainable |
|---|---|---|
| 70 v / 40 p | 19.5 | ~51 Hz |
| 120 v / 60 p | 45.9 | ~21.8 Hz |

At 70 vehicles the engine is near or over the 16.7 ms needed for 60 Hz
depending on machine state; at 120 vehicles it is well over.

**Why this is a throughput problem and not a safety problem.** The server
loop is fixed-timestep: it always advances the engine by `DELTA_TIME`, and
when it cannot keep up it falls behind the wall clock rather than taking a
larger step (`server.py:2202`, `server.py:2231`). A loop that compensated
by enlarging `dt` would reintroduce exactly the tunnelling defect section
D is about. Falling behind is visible in `measured_tick_rate_hz`.

The cost is mostly re-activating the three turn-clearance rules that had
been silently dead, plus the pedestrian detector — which is measurement
rather than behaviour, and could be sampled rather than run every tick.

---

## K. Known limitations

1. **Pedestrians standing in the carriageway — the largest open safety
   gap.** This map has sidewalk polylines that run through roads. A
   SIDEWALK-state pedestrian loitering in the road, away from any
   crossing, beside a *turning* vehicle falls outside both the crossing
   rule and the heading-aligned lane corridor. The engine has no rule
   aimed at it. Largest sample: 37,350 ticks (10.4 sim-min) at 70 v / 40 p
   on the live server — **172 detector under-yields** over 242 encounters,
   worst *predicted* gap 0.334 m. That is a prediction over a 3 s horizon,
   not a measured separation, and actual vehicle/pedestrian collisions were
   0 here and in every run in this report. But an earlier, smaller sample
   quoted "~14 per 180 s" and understated the rate. Fix this first.

2. **Hard over-yields on seed 4242** (266 in 120 s, from 4 vehicles over
   4.4 s). The engine's frozen-pedestrian-in-lane rule and the detector's
   body-path definition disagree. The engine is the more cautious side.

3. **Near misses rose.** Like-for-like, 120 v / 60 p, 180 s, seed 1234,
   detector on, pre-session engine against this one:

   | | pre-session | final |
   |---|---|---|
   | near misses | 21 | **27** |
   | min separation | 0.21 m | 0.19 m |
   | longest stall | 28.5 s | 29.3 s |
   | collisions | 0 | 0 |

   The likeliest reading is that vehicles now genuinely sweep through
   junctions instead of jumping across them (defect 3), so footprints that
   never existed before are measured — but that is an interpretation, not
   a measurement, and a real increase in risky proximity would look the
   same. Collisions remain 0 and the stall figure is unchanged.

4. **Arc-release repositions remain a real discontinuity.** A vehicle
   stuck mid-turn for 8 s has its arc dropped, which can move it ~12 m in
   one tick. It is bounded, counted (`emergency.turn_arc_stall_releases`),
   and now refused when the landing is occupied — and it is still a
   teleport. It is a workaround for a junction deadlock, not a model of
   anything.

5. **Performance at 120 vehicles** (~22 Hz) — section J.

6. **No scan-derived map can drive the simulation**, by design and by
   refusal. Making one usable needs signal plans, sidewalks and spawn
   points from a human or another source; the import supplies geometry.

7. **No VCS in this working copy**, so "files changed" is maintained by
   hand, and bit-identical-run checks are the only mechanical guard
   against unintended behaviour change.

8. **Single map.** Every number here is Keskustori. Nothing has been
   measured on a second network.

9. **One branch is unreached by the whole suite.** A vehicle that must
   wait for a clear landing before turning round at a dead end
   (`awaiting_uturn`) never occurs — 0 occurrences in every configuration
   checked, including 120 v / 60 p — so its retry logic is guarded only by
   a test that skips itself. The U-turn geometry around it runs constantly
   and is covered. Either construct the state directly in a test, or
   accept that the branch is unverified and say so; right now the suite
   says neither.

---

## L. Research and thesis opportunities

1. **The carriageway-pedestrian gap (K1) is the obvious next piece of
   work**, and it is more interesting than a bug fix: it is the question
   of what a vehicle owes a pedestrian who is somewhere they should not
   be. The current model answers only for pedestrians in the places the
   map says pedestrians go.

2. **Detector-versus-controller disagreement as a method.** The three
   corrections the pedestrian detector was forced through — project the
   unyielded trajectory, re-project at actual speed for failures, require
   that stopping is no longer physically possible before calling anything
   a failure — are each a case where the obvious measurement was wrong in
   a way a collision count could never reveal. The general technique (an
   independent read-only observer allowed to disagree with the controller,
   whose disagreements are investigated rather than tuned away)
   generalises well beyond this simulation.

3. **Tick-rate dependence as a class of defect.** Defect 1 was a safety
   property that held at 60 Hz and failed at 1 Hz. Swept-geometry
   enforcement fixes that instance. A systematic sweep — which invariants
   survive which timesteps — would be a genuine contribution, because the
   answer is currently unknown for most of them.

4. **The yellow/emergency trade-off (section F) is a measurable policy
   question**, not a bug: stricter yellow compliance cost 11 s of
   ambulance clearance time. A study over the dilemma-zone parameter would
   quantify that frontier.

5. **Cost of measurement.** The pedestrian detector is a significant share
   of tick time and is pure observation. Sampling strategies that preserve
   detection power at a fraction of the cost are concrete and bounded.

6. **Second map.** Everything here is one network. The LiDAR import path
   exists but cannot yet produce a drivable map (K6); closing that gap —
   fusing scan geometry with a source of signal plans — would make
   cross-network validation possible, and is the natural thesis-scale
   project.

---

## What would falsify this report

Every claim above names the artifact it rests on, and every tool that
produced one is in `tools/` and re-runnable:

```
python tools/final_measurements.py      # sections D, E, F, J
python tools/trace_scenarios.py         # the four traces
python tools/run_stress.py 120 60 180 1234
python tools/browser_acceptance.py http://localhost:8000
python tools/browser_lidar_import.py http://localhost:8000
python -m pytest -q --ignore=tests/browser_demo.py
```

The figures in sections D–F are seed-specific and will move on other
seeds. The *properties* asserted — no red-light violation, no under-yield,
no collision, no permanent stall — are the ones expected to hold, and the
tests assert those rather than the numbers.
