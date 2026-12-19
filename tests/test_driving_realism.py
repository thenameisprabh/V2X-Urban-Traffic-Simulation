"""
Driving-realism regression tests (2026-10-16 pass): emergency corridor,
pull-aside manoeuvres, gap acceptance, signal preemption timing, smooth
turns, turn speed, indicators and recovery.

Every safety assertion is measured from OUTSIDE the engine on the poses it
broadcasts (_resolve_vehicle_pose): footprint overlap is an independent
separating-axis test, lateral displacement is the distance of the drawn
position from the lane centreline, heading change is the wrapped
difference of the broadcast rotation. Red-light crossings come from the
independent SignalComplianceDetector.

Nothing here touches the AI/LLM layer: the engine is built without an AI
stack, which is exactly the point -- emergency behaviour is deterministic.
"""
import contextlib
import io
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.road_network import RoadNetwork  # noqa: E402
from src.simulation_engine import (  # noqa: E402
    INDICATOR_TURN_LEAD_M, LATERAL_MAX_YAW_DEG, SimulationEngine, Vehicle)

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"
DT = 1.0 / 60.0
EW = "lane_main_ew_1"
DIMS = {'car': (4.5, 1.9), 'truck': (8.0, 2.4), 'bus': (12.0, 2.6), 'emergency': (6.0, 2.2)}


# â”€â”€ helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def make_engine():
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        return SimulationEngine(rn)


def lane_len(e, lane_id):
    lane = e.road_network.get_lane(lane_id)
    return e.road_network.get_road_length(e.road_network.get_road(lane.road_id))


def place(e, vid, lane_id, pos_m, mps, vtype="car", free_mps=None):
    L = lane_len(e, lane_id)
    v = Vehicle(id=vid, lane_id=lane_id, position=pos_m / L, speed=mps / L, vehicle_type=vtype)
    lane = e.road_network.get_lane(lane_id)
    limit = (lane.speed_limit or 40) / 3.6
    v.base_speed = (free_mps if free_mps is not None else (mps if mps > 0 else limit)) / L
    if vtype == "emergency" and free_mps is None:
        v.base_speed = limit * 1.15 / L
    v.smoothed_speed_mps = mps
    e.vehicles.append(v)
    return v


def step(e, n=1):
    for _ in range(n):
        with contextlib.redirect_stdout(io.StringIO()):
            e.update(DT)


def corners(c, h, L, W):
    ch, sh = math.cos(h), math.sin(h)
    return [(c[0] + a * ch - b * sh, c[1] + a * sh + b * ch)
            for a, b in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2))]


def overlap(ra, rb):
    for poly in (ra, rb):
        for i in range(4):
            x1, z1 = poly[i]
            x2, z2 = poly[(i + 1) % 4]
            ax, az = -(z2 - z1), x2 - x1
            pa = [ax * x + az * z for x, z in ra]
            pb = [ax * x + az * z for x, z in rb]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def overlapping_pairs(e):
    poses = [(v.id, *e._resolve_vehicle_pose(v), DIMS.get(v.type, DIMS['car'])) for v in e.vehicles]
    out = set()
    for i in range(len(poses)):
        ia, pa, ha, (La, Wa) = poses[i]
        for j in range(i + 1, len(poses)):
            ib, pb, hb, (Lb, Wb) = poses[j]
            if abs(pa[0] - pb[0]) > 14 or abs(pa[1] - pb[1]) > 14:
                continue
            if overlap(corners(pa, ha, La, Wa), corners(pb, hb, Lb, Wb)):
                out.add(tuple(sorted((ia, ib))))
    return out


def lateral_from_centreline(e, v):
    """Independent: distance of the drawn position from the lane centreline."""
    p, _h = e._resolve_vehicle_pose(v)
    pts = e.road_network.get_lane(v.lane_id).centerline
    best = None
    for i in range(len(pts) - 1):
        (x1, z1), (x2, z2) = pts[i], pts[i + 1]
        dx, dz = x2 - x1, z2 - z1
        L2 = dx * dx + dz * dz
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - x1) * dx + (p[1] - z1) * dz) / L2))
        d = math.hypot(p[0] - (x1 + t * dx), p[1] - (z1 + t * dz))
        best = d if best is None else min(best, d)
    return best


def wrap_deg(a):
    a = (a + 180.0) % 360.0 - 180.0
    return a


def queue_scene():
    """RED for EW at t=0 (intersection_main starts NS-GREEN): 8 cars queued
    at the lane_main_ew_1 stop line, an ambulance 197 m behind at 13.9 m/s,
    oncoming traffic driving out of the junction towards it, cross traffic
    on the green NS approach."""
    e = make_engine()
    L = lane_len(e, EW)
    stop_m = dict(e.road_network.lane_stops[EW])["intersection_main"] * L
    queue = [place(e, f"q{i}", EW, stop_m - 4.85 - i * 9.6, 0.0) for i in range(8)]
    amb = place(e, "amb", EW, 150.0, 13.9, "emergency")
    for i, m in enumerate((640.0, 700.0, 770.0)):
        place(e, f"o{i}", "lane_main_ew_2", m, 11.0)
    for i, m in enumerate((250.0, 300.0)):
        place(e, f"x{i}", "lane_main_ns_1", m, 11.0)
    return e, queue, amb, stop_m


# â”€â”€ A. emergency queue at a red signal â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@pytest.fixture(scope="module")
def queue_run():
    e, queue, amb, stop_m = queue_scene()
    L = lane_len(e, EW)
    rec = {"eva_yielders": set(), "cleared": set(), "overlaps": set(), "preempt_states": set(),
           "amb_cross_group_state": None, "amb_cross_t": None, "yield_states": set(),
           "max_amb_stop": 0.0}
    stopped = 0.0
    t = 0.0
    prev_lane, prev_pos = amb.lane_id, amb.position
    while t < 45.0:
        step(e)
        t += DT
        for vid, r in e._yield_reasons.items():
            if r == "EVA":
                rec["eva_yielders"].add(vid)
        for v in queue:
            if v.turn_arc is None and lateral_from_centreline(e, v) >= 0.4:
                rec["cleared"].add(v.id)
            if v.emergency_yield:
                rec["yield_states"].add(v.id)
        rec["overlaps"] |= overlapping_pairs(e)
        rec["preempt_states"].add(e.intersection_manager.preemption_info("intersection_main")["state"])
        sp = e._vehicle_speed_mps(amb)
        stopped = stopped + DT if sp < 0.5 else 0.0
        rec["max_amb_stop"] = max(rec["max_amb_stop"], stopped)
        crossed = (prev_lane == EW and prev_pos * L <= stop_m
                   and (amb.lane_id != EW or amb.position * L > stop_m))
        if crossed and rec["amb_cross_t"] is None:
            rec["amb_cross_t"] = t
            rec["amb_cross_group_state"] = e.intersection_manager.get_signal_state("intersection_main", "EW")
        prev_lane, prev_pos = amb.lane_id, amb.position
    rec["engine"] = e
    rec["amb"] = amb
    # Recovery phase (F): the ambulance leaves the network once it is well
    # clear of the junction (what a completed mission does -- left alone it
    # drives on, turns round at the map edge and comes back, and the queue
    # then correctly yields to it again), then another 40 s.
    phases = set()
    for _ in range(int(40.0 / DT)):
        if amb in e.vehicles:
            p, _h = e._resolve_vehicle_pose(amb)
            if math.dist(p, e.road_network.get_intersection("intersection_main").position) > 80.0:
                e.vehicles.remove(amb)
        step(e)
        rec["overlaps"] |= overlapping_pairs(e) if e.tick % 6 == 0 else set()
        phases.add((e.intersection_manager.get_signal_state("intersection_main", "EW"),
                    e.intersection_manager.get_signal_state("intersection_main", "NS")))
    rec["recovery_phases"] = phases
    return rec


def test_eva_makes_the_blocking_queue_yield(queue_run):
    assert len(queue_run["eva_yielders"]) >= 6, queue_run["eva_yielders"]
    assert len(queue_run["yield_states"]) >= 6, queue_run["yield_states"]


def test_queued_vehicles_physically_clear_the_corridor(queue_run):
    # Measured from the drawn poses, not from the engine's own offset field.
    assert len(queue_run["cleared"]) >= 6, queue_run["cleared"]


def test_ambulance_makes_progress_and_is_preempted_not_stuck(queue_run):
    # Before this pass (same scene, tools/realism_metrics.py): stop line at
    # 36.98 s, longest stop 9.68 s. Bounds are generous to the new figures
    # (19.42 s / 1.28 s) but well inside the old ones.
    assert queue_run["amb_cross_t"] is not None and queue_run["amb_cross_t"] < 28.0
    assert queue_run["max_amb_stop"] < 5.0
    assert "ACTIVE" in queue_run["preempt_states"]


def test_ambulance_never_crosses_its_stop_line_on_red(queue_run):
    assert queue_run["amb_cross_group_state"] == "GREEN"
    e = queue_run["engine"]
    assert e.signal_compliance.summary()["red_light_violations"] == 0


def test_no_vehicle_overlap_or_collision_in_the_corridor(queue_run):
    e = queue_run["engine"]
    assert queue_run["overlaps"] == set()
    assert e.collision_count_vehicle_vehicle == 0
    assert e.collision_count_vehicle_pedestrian == 0


# â”€â”€ F. recovery â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_yield_state_clears_and_vehicles_return_to_lane_centre(queue_run):
    e = queue_run["engine"]
    assert [v.id for v in e.vehicles if v.emergency_yield] == []
    off = {v.id: round(abs(v.lateral_offset), 3) for v in e.vehicles if v.type != "emergency"}
    assert all(o < 0.05 for o in off.values()), off
    assert all(v.lateral_maneuver is None or v.lateral_maneuver["kind"] == "return"
               for v in e.vehicles)


def test_signal_plan_recovers_after_preemption(queue_run):
    e = queue_run["engine"]
    assert e.intersection_manager.preemption_info("intersection_main")["state"] in ("NONE", "RECOVERY")
    # Both approaches are served again after the ambulance has gone.
    assert ("GREEN", "RED") in queue_run["recovery_phases"] or ("RED", "GREEN") in queue_run["recovery_phases"]
    assert any(p[1] == "GREEN" for p in queue_run["recovery_phases"])


# â”€â”€ B. pull-aside manoeuvre (the lane-clearing manoeuvre on this map) â”€â”€â”€

@pytest.fixture(scope="module")
def pull_run():
    e = make_engine()
    car = place(e, "car", EW, 520.0, 10.0, free_mps=10.0)
    amb = place(e, "amb", EW, 430.0, 13.9, "emergency")
    rows = []
    t = 0.0
    while t < 30.0:
        step(e)
        t += DT
        m = car.lateral_maneuver
        pos, h = e._resolve_vehicle_pose(car)
        apos, ah = e._resolve_vehicle_pose(amb)
        gap = e._rect_rect_gap(pos, h, 4.5, 1.9, apos, ah, 6.0, 2.2)
        rows.append({"t": t, "lat": lateral_from_centreline(e, car), "off": car.lateral_offset,
                     "ind": car.indicator, "reason": car.indicator_reason,
                     "kind": m and m["kind"], "progress": m and m["progress"],
                     "man": dict(m) if m else None, "gap": gap, "heading": h,
                     "speed": e._vehicle_speed_mps(car), "lane": car.lane_id,
                     "arc": car.turn_arc is not None})
    # The manoeuvres under test happen on lane_main_ew_1; afterwards the car
    # drives on and may turn at the next junction, which is the turn tests'
    # business, not this one's.
    first_off_lane = next((i for i, r in enumerate(rows) if r["arc"] or r["lane"] != EW), len(rows))
    return e, rows[:first_off_lane]


def test_pull_aside_is_gradual_and_never_teleports(pull_run):
    _e, rows = pull_run
    steps = [abs(b["lat"] - a["lat"]) for a, b in zip(rows, rows[1:]) if a["lane"] == b["lane"]]
    assert max(r["lat"] for r in rows) >= 0.5         # it really moved aside
    assert max(steps) < 0.05                          # m per 1/60 s tick: no jump
    # Smooth: lateral position moves monotonically towards the kerb during
    # the pull and the yaw stays within LATERAL_MAX_YAW_DEG.
    pull = [r for r in rows if r["kind"] == "pull_aside"]
    offs = [r["off"] for r in pull]
    assert all(b >= a - 1e-9 for a, b in zip(offs, offs[1:]))


def test_pull_aside_record_has_source_target_progress_duration(pull_run):
    _e, rows = pull_run
    man = next(r["man"] for r in rows if r["kind"] == "pull_aside")
    for key in ("source_lane", "target_lane", "from", "to", "progress", "start_time",
                "duration_s", "indicator", "length_m"):
        assert key in man
    assert 2.0 <= man["duration_s"] <= 4.5
    prog = [r["progress"] for r in rows if r["kind"] == "pull_aside"]
    assert prog[0] <= 0.05 and all(b >= a for a, b in zip(prog, prog[1:]))


def test_pull_aside_indicator_leads_and_cancels(pull_run):
    _e, rows = pull_run
    first_move = next(i for i, r in enumerate(rows) if r["off"] > 1e-4)
    on = next(i for i, r in enumerate(rows) if r["ind"] == "RIGHT")
    assert (first_move - on) * DT >= 0.9               # signal, then move
    assert all(r["ind"] == "RIGHT" for r in rows[on:first_move + 1])
    done = next(i for i, r in enumerate(rows) if i > first_move and r["kind"] is None)
    assert rows[done]["ind"] is None                    # cancelled once established
    # ... and the move back once the ambulance has passed signals LEFT.
    back = [i for i, r in enumerate(rows) if r["kind"] == "return"]
    assert back and all(rows[i]["ind"] == "LEFT" for i in back)
    after = rows[back[-1] + 1]
    assert after["reason"] != "return" and abs(after["off"]) < 1e-6


def test_heading_follows_the_lateral_path(pull_run):
    _e, rows = pull_run
    lane_h = rows[0]["heading"]
    yaw = [abs(wrap_deg(math.degrees(r["heading"] - lane_h))) for r in rows]
    assert max(yaw) <= LATERAL_MAX_YAW_DEG + 0.5
    assert max(yaw) > 0.5                               # it actually steered
    dh = [abs(wrap_deg(math.degrees(b["heading"] - a["heading"]))) for a, b in zip(rows, rows[1:])]
    assert max(dh) < 2.0


def test_ambulance_passes_with_a_safe_gap(pull_run):
    _e, rows = pull_run
    assert min(r["gap"] for r in rows) >= 0.5


def test_pull_aside_refused_when_a_pedestrian_stands_in_the_strip():
    from types import SimpleNamespace
    e = make_engine()
    car = place(e, "car", EW, 520.0, 0.0, free_mps=10.0)
    amb = place(e, "amb", EW, 470.0, 13.9, "emergency")
    pos, h = e._resolve_vehicle_pose(car)
    # A pedestrian standing in the kerb-side strip just ahead of the car.
    nx, nz = -math.sin(h), math.cos(h)
    ped = SimpleNamespace(id="ped_kerb")
    spot = [pos[0] + nx * 1.4 + math.cos(h) * 1.0, pos[1] + nz * 1.4 + math.sin(h) * 1.0]
    e.pedestrians = [ped]
    orig = e._pedestrian_world_pos
    e._pedestrian_world_pos = lambda p: (spot, 0.0) if p is ped else orig(p)
    e._lane_order = {EW: sorted([car, amb], key=lambda v: v.position)}
    target, refusal, _len = e._plan_pull_aside(car, amb.id, "AHEAD_SAME_LANE")
    assert target is None and refusal.startswith("strip_occupied:ped_kerb")
    # Without the pedestrian the same pull is accepted.
    e.pedestrians = []
    target, refusal, _len = e._plan_pull_aside(car, amb.id, "AHEAD_SAME_LANE")
    assert target is not None and refusal is None


def test_no_pull_aside_inside_a_junction():
    e = make_engine()
    L = lane_len(e, EW)
    stop_m = dict(e.road_network.lane_stops[EW])["intersection_main"] * L
    car = place(e, "car", EW, stop_m + 13.0 + 2.0, 5.0)    # in the box
    amb = place(e, "amb", EW, stop_m - 40.0, 13.9, "emergency")
    e._lane_order = {EW: sorted([car, amb], key=lambda v: v.position)}
    target, refusal, _len = e._plan_pull_aside(car, amb.id, "AHEAD_SAME_LANE")
    assert target is None and refusal == "junction"


# â”€â”€ C/D/E. turns: smoothness, speed, indicators â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _turning_id(e, lane_id, ix_id, want):
    ix = e.road_network.get_intersection(ix_id)
    in_dir = e._lane_direction_vector(e.road_network.get_lane(lane_id))
    for k in range(400):
        vid = f"turner_{k}"
        out = e._select_outgoing_lane(ix, lane_id, vid)
        if out is None or out == lane_id:
            continue
        d = e._turn_direction(in_dir, e._lane_direction_vector(e.road_network.get_lane(out)))
        if d == want:
            return vid
    pytest.skip(f"no {want} movement from {lane_id} at {ix_id}")


def _run_turn(want):
    e = make_engine()
    lane = "lane_main_ns_1"          # NS is GREEN for the first 26 s
    L = lane_len(e, lane)
    stop_m = dict(e.road_network.lane_stops[lane])["intersection_main"] * L
    vid = _turning_id(e, lane, "intersection_main", want)
    v = place(e, vid, lane, stop_m - 90.0, 12.0, free_mps=12.0)
    rows = []
    for _ in range(int(20.0 / DT)):
        step(e)
        p, h = e._resolve_vehicle_pose(v)
        rows.append({"p": p, "h": h, "arc": v.turn_arc is not None, "ind": v.indicator,
                     "speed": e._vehicle_speed_mps(v), "lane": v.lane_id,
                     "s_to_line": (stop_m - v.position * L) if v.lane_id == lane else None,
                     "turn": (v.turn_arc or {}).get("turn")})
    return e, rows


@pytest.fixture(scope="module", params=["LEFT", "RIGHT"])
def turn_run(request):
    e, rows = _run_turn(request.param)
    return request.param, e, rows


def test_turn_heading_has_no_snap(turn_run):
    _want, _e, rows = turn_run
    dh = [abs(wrap_deg(math.degrees(b["h"] - a["h"]))) for a, b in zip(rows, rows[1:])]
    assert max(dh) < 3.0                       # deg per 1/60 s tick
    arc = [r for r in rows if r["arc"]]
    total = abs(wrap_deg(math.degrees(arc[-1]["h"] - arc[0]["h"])))
    assert 60.0 <= total <= 120.0              # a real corner, turned gradually
    assert len(arc) * DT >= 1.5                # over a believable time


def test_turn_pose_moves_at_commanded_speed(turn_run):
    _want, _e, rows = turn_run
    arc_idx = [i for i, r in enumerate(rows) if r["arc"]]
    ratios = []
    for i in arc_idx[1:]:
        if not rows[i - 1]["arc"]:
            continue
        d = math.dist(rows[i]["p"], rows[i - 1]["p"]) / DT
        if rows[i]["speed"] > 1.0:
            ratios.append(d / rows[i]["speed"])
    assert ratios and 0.9 <= min(ratios) and max(ratios) <= 1.1


def test_vehicle_slows_before_the_turn_and_accelerates_after(turn_run):
    _want, _e, rows = turn_run
    first_arc = next(i for i, r in enumerate(rows) if r["arc"])
    last_arc = max(i for i, r in enumerate(rows) if r["arc"])
    approach = max(r["speed"] for r in rows[:first_arc])
    entry = rows[first_arc]["speed"]
    min_turn = min(r["speed"] for r in rows[first_arc:last_arc + 1])
    exit_3s = rows[min(len(rows) - 1, last_arc + 180)]["speed"]
    assert approach >= 11.0
    assert entry <= 0.7 * approach             # braked for the corner
    assert min_turn >= 2.5                      # no needless stop on an empty green
    assert exit_3s >= rows[last_arc]["speed"] + 2.0   # accelerates out of it
    # Gradual: never more than ~TURN_APPROACH_DECEL per tick plus margin.
    decel = [(a["speed"] - b["speed"]) / DT for a, b in zip(rows[:first_arc], rows[1:first_arc + 1])]
    assert max(decel) < 3.0


def test_turn_indicator_on_before_the_junction_and_off_after(turn_run):
    want, _e, rows = turn_run
    first_arc = next(i for i, r in enumerate(rows) if r["arc"])
    last_arc = max(i for i, r in enumerate(rows) if r["arc"])
    on = next(i for i, r in enumerate(rows) if r["ind"] == want)
    assert rows[on]["s_to_line"] is not None and rows[on]["s_to_line"] >= INDICATOR_TURN_LEAD_M - 1.0
    assert all(r["ind"] == want for r in rows[on:last_arc + 1])
    assert rows[last_arc + 1]["ind"] is None         # auto-cancel
    assert rows[first_arc]["turn"] == want


# â”€â”€ turn-arc stall recovery without teleports (open item 2) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _car_on_arc(driven_m):
    """A car committed to a LEFT turn at intersection_main, `driven_m` along
    its arc, stopped there as if stuck for TURN_ARC_STALL_RELEASE_S."""
    from src import vehicle_kinematics as vk
    from src.simulation_engine import TURN_ARC_STALL_RELEASE_S
    e = make_engine()
    lane = "lane_main_ns_1"
    L = lane_len(e, lane)
    stop_m = dict(e.road_network.lane_stops[lane])["intersection_main"] * L
    vid = _turning_id(e, lane, "intersection_main", "LEFT")
    v = place(e, vid, lane, stop_m - 40.0, 10.0, free_mps=10.0)
    for _ in range(int(15.0 / DT)):
        step(e)
        if v.turn_arc is not None:
            break
    assert v.turn_arc is not None, "setup: the car never committed its turn"
    _l, _r, new_len = e._lane_and_length(v)
    v.position = vk.fraction_after_travel(v.turn_arc['start_t'], v.turn_arc, new_len, driven_m)
    v.speed = 0.0
    v.smoothed_speed_mps = 0.0
    v.stall_time = TURN_ARC_STALL_RELEASE_S + DT
    e._pose_cache = {}
    return e, v


def test_stuck_turn_arc_is_not_dropped_when_that_would_move_the_body():
    # Before 2026-10-22 this dropped the arc: a one-tick jump of the body to
    # its lane pose, 5.9-17.3 m in live traffic.
    e, v = _car_on_arc(3.0)
    arc = v.turn_arc
    before, _h = e._resolve_vehicle_pose(v)
    lane_pos, _lh = e._landing_pose(v, v.lane_id, v.position)
    assert math.dist(before, lane_pos) > 2.0, (before, lane_pos)
    e._last_pedestrian_factors = {}
    e._arc_stall_recover(v, DT)
    assert v.turn_arc is arc                          # still on its arc
    assert v.arc_stall_recovery is arc                # creep-along-the-arc engaged
    assert e.turn_arc_stall_releases == 0
    assert math.dist(e._resolve_vehicle_pose(v)[0], before) < 1e-9


def test_stuck_turn_arc_waits_for_a_pedestrian_holding_it():
    e, v = _car_on_arc(3.0)
    arc = v.turn_arc
    e._last_pedestrian_factors = {v.id: 0.0}
    e._arc_stall_recover(v, DT)
    assert v.turn_arc is arc and v.arc_stall_recovery is None
    assert e.turn_arc_stall_pedestrian_wait_ticks == 1


def test_stuck_turn_arc_near_its_end_is_still_released_within_2_m():
    from src import vehicle_kinematics as vk
    e, v = _car_on_arc(0.0)
    _l, _r, new_len = e._lane_and_length(v)
    total = (v.turn_arc['end_t'] - v.turn_arc['start_t']) * new_len / vk.arc_rate_scale(v.turn_arc, new_len)
    v.position = vk.fraction_after_travel(v.turn_arc['start_t'], v.turn_arc, new_len, total - 0.3)
    e._pose_cache = {}
    before, _h = e._resolve_vehicle_pose(v)
    e._last_pedestrian_factors = {}
    e._arc_stall_recover(v, DT)
    assert v.turn_arc is None and e.turn_arc_stall_releases == 1
    assert math.dist(e._resolve_vehicle_pose(v)[0], before) <= 2.0


def test_live_traffic_arc_stalls_recover_without_a_pose_jump():
    # Seed 1234, 70 vehicles / 40 pedestrians (the realism batch setup):
    # the old release moved vehicle_0061 6.69 m in one tick at t = 25.25 s,
    # stuck on a right-turn arc waiting for a pedestrian.
    import random
    e = make_engine()
    random.seed(1234)
    with contextlib.redirect_stdout(io.StringIO()):
        e.set_population(vehicles=70, pedestrians=40)
    prev, jumps = {}, []
    for _ in range(int(32.0 / DT)):
        step(e)
        for v in e.vehicles:
            p, _h = e._resolve_vehicle_pose(v)
            if v.id in prev and math.dist(p, prev[v.id]) > 2.0:
                jumps.append((round(e.time, 2), v.id, round(math.dist(p, prev[v.id]), 2)))
            prev[v.id] = p
    assert jumps == []
    # 2026-11-16: this used to assert turn_arc_stall_pedestrian_wait_ticks > 0
    # ("the case was reached"). With the braking and following changes of
    # that pass the traffic history of this seed is different and no arc
    # stalls behind a pedestrian inside this 32 s window (measured over 150 s:
    # first at 68.0 s on this seed, 81.2 s on seed 7, never on seed 42; no
    # pose jump on any of them). The pedestrian-hold handling itself is covered by the
    # scripted test_stuck_turn_arc_waits_for_a_pedestrian_holding_it above;
    # what this test still pins is the original regression: no body moves
    # more than 2 m in a tick in this run.
    assert e.turn_arc_last_resort_releases == 0
    assert e.collision_count_vehicle_vehicle == 0
    assert e.collision_count_vehicle_pedestrian == 0


# â”€â”€ preemption timing â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def test_preemption_requested_from_eta_not_only_inside_60_m():
    e = make_engine()
    amb = place(e, "amb", EW, 160.0, 15.0, "emergency")
    step(e, 2)
    up = e._get_upcoming_signal(amb)
    assert up is not None and up[2] > 150.0
    assert e._emergency_preempt_reasons.get("amb") == "eta"
    assert e.intersection_manager.preemption_info("intersection_main")["state"] in ("TRANSITION", "ACTIVE")


# â”€â”€ G. zebra interlock (seed 2024, docs/PASS_2026_10_16.md open item 1) â”€â”€
#
# A car stopped at the kerb just beyond crosswalk_midblock_01 on
# lane_main_ew_2, an ambulance coming up behind it. Before the 2026-10-22
# fix the crossing gate held the ambulance 25 m short of the zebra (no room
# beyond it for a car-width body), and the ambulance could not shift into
# its corridor while stopped, so it never became able to pass the car: the
# gate's 12 s backstop was the only way out (12.17 s, seed 2024).

ZEBRA_LANE = "lane_main_ew_2"
ZEBRA_CW = "crosswalk_midblock_01"


#
# 2026-11-16: the crossing gate now brings a vehicle to rest just short of
# the band with a service stop instead of stopping it dead wherever it was
# when the gate first applied (up to 20 m back). An ambulance arriving at
# speed therefore keeps rolling, builds its corridor offset on the move,
# becomes able to pass the car and is never held at all in this scene
# (longest stop 0.0 s; it was 2.0 s). The STATIONARY preparation these tests
# were written for still exists and is still needed whenever the ambulance
# does stand at the gate -- so the tests that exercise it now start the
# ambulance there, at rest (`held=True`), instead of relying on the old
# gate to stop it.

ZEBRA_HELD_CENTRE_M = 2.0 + 3.0 + 4.0   # band half depth + half length + CROSSING_GATE_STOP_GAP_M


def zebra_scene(held=False):
    e = make_engine()
    L = lane_len(e, ZEBRA_LANE)
    cw_m = dict(e.road_network.lane_crosswalks[ZEBRA_LANE])[ZEBRA_CW] * L
    parked = place(e, "parked", ZEBRA_LANE, cw_m + 6.3, 0.0, free_mps=0.0)
    parked.lateral_offset = e._kerb_pull_offset(parked, e.road_network.get_lane(ZEBRA_LANE))
    if held:
        amb = place(e, "amb", ZEBRA_LANE, cw_m - ZEBRA_HELD_CENTRE_M, 0.0, "emergency")
    else:
        amb = place(e, "amb", ZEBRA_LANE, cw_m - 80.0, 13.9, "emergency")
    return e, amb, parked, cw_m


def crossing_pedestrian(e, pid="ped_zebra"):
    from src.simulation_engine import Pedestrian
    geom = e.road_network.crosswalk_geometry[ZEBRA_CW]
    ped = Pedestrian(id=pid, sidewalk_id=geom['sidewalk_a'], position=geom['t_a'])
    ped.state = 'CROSSING'
    ped.crosswalk_id = ZEBRA_CW
    ped.cross_from = geom['a']
    ped.cross_to = geom['b']
    ped.cross_progress = 0.0
    return ped


def _run_zebra(ped_at_s=None, seconds=30.0, held=False):
    e, amb, parked, cw_m = zebra_scene(held=held)
    L = lane_len(e, ZEBRA_LANE)
    band = 2.0 + 3.0                      # CROSSING_BAND_HALF_DEPTH_M + ambulance half-length
    rows = []
    t = 0.0
    while t < seconds and amb in e.vehicles and amb.lane_id == ZEBRA_LANE:
        if ped_at_s is not None and abs(t - ped_at_s) < DT / 2:
            e.pedestrians = [crossing_pedestrian(e)]
        step(e)
        t += DT
        p, h = e._resolve_vehicle_pose(amb)
        pp, ph = e._resolve_vehicle_pose(parked)
        peds = [(q.id, q.state, q.crosswalk_id, e._pedestrian_world_pos(q)[0]) for q in e.pedestrians]
        rows.append({
            "t": t, "lane": amb.lane_id, "speed": e._vehicle_speed_mps(amb), "off": amb.lateral_offset,
            "lat": lateral_from_centreline(e, amb), "h": h, "ind": amb.indicator,
            "d_cw": cw_m - amb.position * L,
            "on_band": abs(cw_m - amb.position * L) < band,
            "gap": e._rect_rect_gap(p, h, 6.0, 2.2, pp, ph, 4.5, 1.9),
            "ped_gap": min((e._point_rect_gap(q[3], p, h, 6.0, 2.2) for q in peds), default=None),
            "ped_on_cw": any(q[1] == 'CROSSING' and q[2] == ZEBRA_CW for q in peds),
            "gate_hold": e._crossing_gate_holds.get(amb.id, 0.0),
            "overlaps": overlapping_pairs(e)})
    return e, rows


@pytest.fixture(scope="module")
def zebra_run():
    return _run_zebra()


@pytest.fixture(scope="module")
def zebra_held_run():
    return _run_zebra(held=True)


def _longest_stop(rows):
    cur = best = 0.0
    for r in rows:
        cur = cur + DT if r["speed"] < 0.5 else 0.0
        best = max(best, cur)
    return best


def test_held_ambulance_prepares_its_corridor_while_stationary(zebra_held_run):
    e, rows = zebra_held_run
    held = [r for r in rows if r["speed"] < 0.5 and r["gate_hold"] > 0.0]
    assert held, "the scene no longer reproduces the crossing-gate hold"
    # Lateral motion while stopped, towards the centre line, smooth and
    # bounded (EMERGENCY_STATIONARY_LATERAL_MPS = 0.8 m/s -> 0.0133 m/tick).
    offs = [r["off"] for r in held]
    assert offs[-1] < offs[0] - 1.0
    steps = [abs(b["lat"] - a["lat"]) for a, b in zip(rows, rows[1:])
             if a["speed"] < 0.5 and b["speed"] < 0.5]
    assert max(steps) < 0.8 * DT + 0.002
    # Signalled: the corridor indicator is on during the stationary shift.
    assert all(r["ind"] == "LEFT" for r in held if r["off"] < -0.05)
    dh = [abs(wrap_deg(math.degrees(b["h"] - a["h"]))) for a, b in zip(rows, rows[1:])]
    assert max(dh) < 2.0
    assert e.stationary_corridor_prep_ticks > 0


@pytest.mark.parametrize("which", ["zebra_run", "zebra_held_run"])
def test_crossing_gate_releases_by_passability_not_by_its_backstop(which, request):
    from src.simulation_engine import CROSSING_GATE_MAX_HOLD_S
    e, rows = request.getfixturevalue(which)
    # Before: 12.17 s held, released only by CROSSING_GATE_MAX_HOLD_S.
    assert max(r["gate_hold"] for r in rows) < CROSSING_GATE_MAX_HOLD_S / 2
    assert _longest_stop(rows) < 5.0
    assert e.emergency_crossing_passable_releases > 0
    # ... and it then really drives over the zebra and past the car.
    assert min(r["d_cw"] for r in rows if r["lane"] == ZEBRA_LANE) < -10.0


def test_ambulance_arriving_at_speed_is_no_longer_stopped_short_of_the_zebra(zebra_run):
    # 2026-11-16 (see the note above zebra_scene): it rolls up, shifts on
    # the move and passes -- never below walking pace before the crossing.
    _e, rows = zebra_run
    assert _longest_stop(rows) == 0.0
    assert all(r["gate_hold"] == 0.0 for r in rows)


@pytest.mark.parametrize("which", ["zebra_run", "zebra_held_run"])
def test_ambulance_passes_the_pulled_over_car_without_clipping(which, request):
    e, rows = request.getfixturevalue(which)
    assert min(r["gap"] for r in rows) >= 0.5          # PASS_LATERAL_CLEARANCE_M
    assert all(not r["overlaps"] for r in rows)
    assert e.collision_count_vehicle_vehicle == 0
    # Never stopped with its body on the zebra.
    assert not any(r["on_band"] and r["speed"] < 0.5 for r in rows)


def test_zebra_stays_protected_with_a_pedestrian_crossing():
    # The pedestrian steps out while the ambulance is shifting into its
    # corridor; pedestrian rules apply unchanged.
    e, rows = _run_zebra(ped_at_s=5.0, seconds=40.0)
    assert any(r["ped_on_cw"] for r in rows)
    assert e.collision_count_vehicle_pedestrian == 0
    assert e.pedestrian_conflict.summary().get("under_yields") == 0
    gaps = [r["ped_gap"] for r in rows if r["ped_gap"] is not None]
    assert gaps and min(gaps) >= 1.0
    assert not any(r["on_band"] and r["speed"] < 0.5 for r in rows)
    assert all(not r["overlaps"] for r in rows)


def test_stationary_shift_stops_while_a_pedestrian_is_in_its_strip():
    from src.simulation_engine import Pedestrian
    e, amb, _parked, _cw_m = zebra_scene(held=True)
    # Run until the stationary shift is under way.
    for _ in range(int(20.0 / DT)):
        step(e)
        if e._vehicle_speed_mps(amb) < 0.5 and amb.lateral_offset < -0.2:
            break
    assert e._vehicle_speed_mps(amb) < 0.5 and amb.lateral_offset < -0.2
    p, h = e._resolve_vehicle_pose(amb)
    nx, nz = -math.sin(h), math.cos(h)
    # A pedestrian standing still 0.8 m beyond the ambulance's left side
    # (inside the strip it would shift into), held there for the test.
    side = -(1.1 + 0.8)
    spot = [p[0] + nx * side, p[1] + nz * side]
    ped = Pedestrian(id="ped_strip", sidewalk_id="sidewalk_main_ew_b", position=0.5)
    orig = e._pedestrian_world_pos
    e._pedestrian_world_pos = lambda q: (spot, 0.0) if q is ped else orig(q)
    e._update_pedestrians = lambda *a, **k: None
    e.pedestrians = [ped]
    before = amb.lateral_offset
    step(e, 30)
    assert amb.lateral_offset == pytest.approx(before, abs=1e-9)
    assert e._vehicle_speed_mps(amb) < 0.5
    # Gone again: the shift resumes.
    e.pedestrians = []
    step(e, 30)
    assert amb.lateral_offset < before - 0.05


def test_crossing_gate_still_holds_for_a_vehicle_the_ambulance_cannot_pass():
    e, amb, parked, cw_m = zebra_scene()
    # A truck (2.4 m wide) stopped in the middle of the lane, not pulled over.
    parked.type = "truck"
    parked.lateral_offset = 0.0
    L = lane_len(e, ZEBRA_LANE)
    amb.position = (cw_m - 22.0) / L                   # inside CROSSING_ENTRY_LOOKAHEAD_M
    amb.speed = 0.0
    amb.smoothed_speed_mps = 0.0
    step(e)
    # Even shifted fully into the corridor the ambulance cannot pass it
    # with PASS_LATERAL_CLEARANCE_M, so the zebra gate keeps holding.
    amb.lateral_offset = -2.6
    amb.corridor_target = -2.6
    amb.lateral_maneuver = None
    assert not e._passable_by_emergency(amb, parked)
    # 2026-11-16: 22 m out the gate no longer stops it where it stands; it
    # is told to come to rest short of the band (a factor below 1 for a
    # stationary vehicle allowed to roll up, never 1.0 = "gate open") ...
    assert 0.0 < e._crossing_entry_factor(amb, DT) < 1.0
    # ... and AT that resting point the gate holds, exactly as before.
    amb.position = (cw_m - ZEBRA_HELD_CENTRE_M) / L
    assert e._crossing_entry_factor(amb, DT) == 0.0
    # Driven for real, it never puts its body on the zebra.
    amb.position = (cw_m - 22.0) / L
    for _ in range(int(10.0 / DT)):
        step(e)
        amb.lateral_offset = -2.6
        assert cw_m - amb.position * L >= 2.0 + 3.0 - 1e-6
    assert e._vehicle_speed_mps(amb) == 0.0


def test_emergency_behaviour_does_not_need_the_ai_layer(queue_run):
    e = queue_run["engine"]
    assert getattr(e, "ai_stack", None) is None
