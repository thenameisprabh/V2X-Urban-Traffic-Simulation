"""
Aggregated LiDAR traffic count reports (src/traffic_bins.py).

The fixture mirrors the layout of a real export (TrafficBin_15min_*.csv):
end-stamped 15-minute bins, one row per zone per bin, counting zones with
lane/direction/phase, a separate speed-only zone, turning-movement zones,
event-counter zones and zones that never report anything.
"""

import asyncio
import contextlib
import io
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server                                                      # noqa: E402
from src import traffic_bins as tb                                 # noqa: E402
from src import traffic_flow as tfm                                # noqa: E402
from src.road_network import RoadNetwork                           # noqa: E402
from src.simulation_engine import SimulationEngine                 # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"

HEADER = ("﻿Record Time,Zone Name,Lane,Direction,Phase,Volume,"
          "Time Mean Speed(km/h),TMC Thru,TMC Left,TMC Right,TMC U-Turn,"
          "Event: JK_pyynto,Event: Rekkapyyntö,Event: Speeding,"
          "Interval Duration(s)\n")


def bins_report(days=2, start=datetime(2026, 9, 11)):
    """2026-09-11 is a Friday, so two days = one weekday + one weekend day.
    Volumes: lane A1 counts 4 per bin, lane B1 counts 8 per bin, all day.
    Speed zone reports 20 km/h. Entry zone: 6 thru, 2 left, 2 right, 0 u.
    """
    lines = [HEADER]
    t = start
    end = start + timedelta(days=days)
    while t < end:
        t += timedelta(minutes=15)                # end-stamped
        stamp = t.strftime("%Y-%m-%d %H:%M:%S")
        lines.append(f"{stamp},A1,1,Southbound,Ph1,4,-,0,0,0,0,0,0,0,900\n")
        lines.append(f"{stamp},B1,1,Northbound,Ph2,8,-,0,0,0,0,0,0,0,900\n")
        lines.append(f"{stamp},Mean Speed,-,-,-,0,20,0,0,0,0,0,0,0,900\n")
        lines.append(f"{stamp},Directional Volume Entry_A,-,-,-,0,-,6,2,2,0,0,0,0,900\n")
        lines.append(f"{stamp},JK_Pyynto1,-,Northbound,-,0,-,0,0,0,0,1,0,0,900\n")
        lines.append(f"{stamp},VC_0,-,-,-,0,-,0,0,0,0,0,0,0,900\n")
    return "".join(lines).encode("utf-8")


# ── recognition ─────────────────────────────────────────────────────────

def test_kind_detection(tmp_path):
    bins = tmp_path / "bins.csv"
    bins.write_bytes(bins_report(days=1))
    flow = tmp_path / "flow.csv"
    flow.write_bytes(b"Zone Name,Entry Time,Exit Time,Object Type,Speed (km/h)\n")
    cloud = tmp_path / "cloud.csv"
    cloud.write_bytes(b"x,y,z\n1,2,3\n")
    assert tb.report_kind(bins) == "traffic_bins"
    assert tb.report_kind(flow) == "traffic_flow"
    assert tb.report_kind(cloud) is None


def test_header_only_count_report_says_so():
    with pytest.raises(tfm.TrafficFlowError) as info:
        tb.parse_bins(HEADER.encode("utf-8"), "TrafficBin_15min.csv")
    assert info.value.code == "no_rows"


def test_end_stamped_bins_are_shifted_to_their_start():
    records, info = tb.parse_bins(bins_report(days=1), "b.csv")
    assert info["timestamps_mark"] == "end"
    assert info["bin_s"] == 900
    assert info["event_columns"] == ["JK_pyynto", "Rekkapyyntö", "Speeding"]
    first = min(r["start"] for r in records)
    assert datetime.utcfromtimestamp(first) == datetime(2026, 9, 11, 0, 0)


# ── measuring ───────────────────────────────────────────────────────────

def test_summary_classifies_zones_and_profiles_demand():
    records, info = tb.parse_bins(bins_report(), "b.csv")
    s = tb.summarize_bins(records, info)
    assert s["window"]["days"] == pytest.approx(2.0)
    assert s["window"]["day_counts"] == {"weekday": 1, "weekend": 1}
    assert sorted(s["count_zones"]) == ["A1", "B1"]
    assert s["lanes_counted"] == 2
    assert s["zones"]["Mean Speed"]["kinds"] == ["speed"]
    assert s["zones"]["Directional Volume Entry_A"]["kinds"] == ["turning"]
    assert s["zones"]["JK_Pyynto1"]["kinds"] == ["events"]
    assert s["empty_zones"] == ["VC_0"]
    # (4 + 8) per 15 min = 48 veh/h, every hour, both day types.
    assert s["demand_profile"]["weekday"] == [48.0] * 24
    assert s["demand_profile"]["weekend"] == [48.0] * 24
    assert s["speed_profile"]["weekday"][9] == pytest.approx(20.0)
    assert s["turning"]["shares"] == {"straight": 0.6, "left": 0.2,
                                      "right": 0.2, "u_turn": 0.0}
    assert s["events"]["JK_pyynto"]["per_day"] == pytest.approx(96.0)


def test_partly_covered_hours_are_scaled_not_averaged_down():
    # Drop half the bins of 10:00-11:00 for lane A1 only.
    text = bins_report(days=1).decode("utf-8").splitlines(keepends=True)
    kept = [ln for ln in text
            if not (ln.startswith(("2026-09-11 10:15", "2026-09-11 10:30"))
                    and ",A1," in ln)]
    records, info = tb.parse_bins("".join(kept).encode(), "b.csv")
    s = tb.summarize_bins(records, info)
    assert s["demand_profile"]["weekday"][10] == pytest.approx(
        (2 * 4 + 4 * 8) * (2 * 3600) / (6 * 900), abs=0.05)


def test_calibration_by_hour_and_turn_weights():
    records, info = tb.parse_bins(bins_report(), "b.csv")
    s = tb.summarize_bins(records, info)
    cal = tb.derive_bins_calibration(s, network_lane_km=10.0,
                                     vehicle_capacity=195)
    row = cal["by_hour"]["weekday"][8]
    # q per lane = 48 / 2 = 24 veh/h; k = 24 / 20 = 1.2 veh/km; x 10 lane-km.
    assert row["flow_per_lane_h"] == pytest.approx(24.0)
    assert row["density_veh_per_lane_km"] == pytest.approx(1.2)
    assert row["vehicles"] == 12
    assert cal["turn_weights"] == {"straight": 0.6, "left": 0.2, "right": 0.2}
    assert cal["default"]["day_type"] in ("weekday", "weekend")
    assert any("vehicle mix is left unchanged" in n for n in cal["notes"])


# ── engine ──────────────────────────────────────────────────────────────

@pytest.fixture()
def engine():
    random.seed(9)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        return SimulationEngine(rn)


def test_turn_weight_validation(engine):
    with pytest.raises(ValueError):
        engine.set_turn_weights({"sideways": 1})
    with pytest.raises(ValueError):
        engine.set_turn_weights({"left": 0})
    assert engine.set_turn_weights({"straight": 3, "left": 1}) == {
        "straight": 0.75, "left": 0.25}
    assert engine.set_turn_weights(None) is None


def test_weighted_turn_choice_is_deterministic_and_follows_weights(engine):
    rn = engine.road_network
    pairs = [(ix, lane) for ix in rn.intersections
             for lane in (getattr(ix, "incoming_lanes", []) or [])]
    offered = {}
    for ix, lane in pairs:
        names = {n for n, _l in engine._legal_movements(ix, lane)}
        offered[(ix.id, lane)] = names
    assert any({"straight", "left"} <= names for names in offered.values())

    engine.set_turn_weights({"straight": 1.0})
    for ix, lane in pairs:
        movements = engine._legal_movements(ix, lane)
        if not movements or "straight" not in {n for n, _l in movements}:
            continue
        for vid in ("vehicle_0001", "vehicle_0002", "vehicle_0100"):
            assert engine._select_outgoing_lane(ix, lane, vid) == lane

    # Same inputs, same answer -- prediction and transition must agree.
    engine.set_turn_weights({"straight": 0.5, "left": 0.3, "right": 0.2})
    ix, lane = next(p for p in pairs if engine._legal_movements(*p))
    picks = {engine._select_outgoing_lane(ix, lane, "vehicle_0042")
             for _ in range(5)}
    assert len(picks) == 1


def test_turn_movements_are_counted_and_cleared(engine):
    with contextlib.redirect_stdout(io.StringIO()):
        engine.set_population(vehicles=30)
        for _ in range(900):
            engine.update(1 / 30)
    total = sum(engine.turn_movements.values())
    assert total > 0
    snap = engine.traffic_snapshot()
    assert snap["turn_movements"] == engine.turn_movements
    assert snap["turn_crossings"]["total"] == total
    # Four-way approaches are a subset of all crossings.
    assert sum(snap["turn_movements_four_way"].values()) <= total
    assert snap["turn_crossings"]["straight_offered"] <= total
    with contextlib.redirect_stdout(io.StringIO()):
        engine.clear()
    assert engine.turn_movements == {"straight": 0, "left": 0, "right": 0}
    assert engine.turn_crossings == {"total": 0, "straight_offered": 0}


# ── HTTP ────────────────────────────────────────────────────────────────

class FakeRequest:
    def __init__(self, payload=None, raw=None, query=None):
        self._payload = payload
        self._raw = raw
        self.query_params = dict(query or {})
        self.headers = {}

    async def json(self):
        if self._payload is None:
            raise ValueError("no body")
        return self._payload

    async def stream(self):
        if self._raw:
            yield self._raw


def body_of(response):
    return json.loads(bytes(response.body).decode("utf-8"))


def call(coro):
    with contextlib.redirect_stdout(io.StringIO()):
        return asyncio.run(coro)


@pytest.fixture()
def api(tmp_path, monkeypatch, engine):
    monkeypatch.setattr(server, "LIDAR_UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(server, "traffic_flow_service", tfm.TrafficFlowService())
    monkeypatch.setattr(server, "simulation_engine", engine)
    monkeypatch.setattr(server, "is_running", True)
    return engine


def test_lidar_upload_routes_a_count_report(api):
    resp = call(server.lidar_upload(FakeRequest(
        raw=bins_report(), query={"filename": "TrafficBin_15min_x.csv"})))
    payload = body_of(resp)
    assert resp.status_code == 200, payload
    assert payload["kind"] == "traffic_bins"
    assert payload["import_id"].startswith("tb_")
    assert payload["calibration"]["by_hour"]["weekday"][8]["vehicles"]


def test_apply_an_hour_compare_and_clear(api):
    up = body_of(call(server.traffic_flow_upload(FakeRequest(
        raw=bins_report(), query={"filename": "b.csv"}))))
    iid = up["import_id"]
    expected = up["calibration"]["by_hour"]["weekend"][14]["vehicles"]

    bad = call(server.traffic_flow_apply(iid, FakeRequest(
        payload={"confirm": True, "hour": 25})))
    assert bad.status_code == 400

    resp = call(server.traffic_flow_apply(iid, FakeRequest(
        payload={"confirm": True, "day_type": "weekend", "hour": 14})))
    applied = body_of(resp)
    assert resp.status_code == 200, applied
    assert applied["hour"] == 14 and applied["day_type"] == "weekend"
    snap = api.traffic_snapshot()
    assert snap["target_vehicles"] == expected
    assert snap["turn_weights"] == {"straight": 0.6, "left": 0.2, "right": 0.2}

    cmp_ = body_of(call(server.traffic_flow_compare(iid)))
    assert cmp_["kind"] == "traffic_bins"
    assert [t["movement"] for t in cmp_["turns"]] == ["straight", "left", "right"]
    assert cmp_["hour"]["hour"] == 14

    call(server.traffic_flow_clear())
    assert api.traffic_snapshot()["turn_weights"] is None

    no = call(server.traffic_flow_reclassify(iid, FakeRequest(
        payload={"type_map": {"x": "car"}})))
    assert body_of(no)["code"] == "not_applicable"


def test_apply_without_turns(api):
    up = body_of(call(server.traffic_flow_upload(FakeRequest(
        raw=bins_report(), query={"filename": "b.csv"}))))
    call(server.traffic_flow_apply(up["import_id"], FakeRequest(
        payload={"confirm": True, "hour": 8, "apply_turns": False})))
    assert api.traffic_snapshot()["turn_weights"] is None
