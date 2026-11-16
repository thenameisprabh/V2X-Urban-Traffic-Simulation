"""
LiDAR traffic-flow reports (src/traffic_flow.py) and their HTTP surface.

A traffic-flow report is a LiDAR unit's analytics export -- one row per
detected object -- not a point cloud. These tests pin down that:

  * it is recognised by its header and routed away from the point-cloud
    pipeline, including through the existing /api/lidar/upload;
  * a header-only export (what a filter matching nothing produces) is
    refused with a reason that says so, not "too few points";
  * real-world export quirks parse (semicolons, decimal commas, Finnish
    dates and labels, m/s speeds, BOM, duplicates);
  * the measured figures are what the rows say, and the calibration
    derived from them states its method;
  * applying it changes the running engine's vehicle mix and population,
    and nothing else.
"""

import asyncio
import contextlib
import io
import json
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import server                                                      # noqa: E402
from src import traffic_flow as tfm                                # noqa: E402
from src.road_network import RoadNetwork                           # noqa: E402
from src.simulation_engine import SimulationEngine                 # noqa: E402

MAP_PATH = PROJECT_ROOT / "data" / "maps" / "keskustori.json"

HEADER = ("Zone Name,Entry Time,Exit Time,Lane,Direction,Object Type,"
          "Object ID,Speed (km/h),Presence Time (s),Length (m),Width (m),"
          "Height (m),Lidar ID\n")


def row(zone, entry, exit_, lane, kind, oid, speed, presence,
        length=4.5, direction="E", lidar="L1"):
    return (f"{zone},{entry},{exit_},{lane},{direction},{kind},{oid},"
            f"{speed},{presence},{length},1.8,1.5,{lidar}\n")


def small_report():
    """Ten minutes, two lanes, hand-countable."""
    lines = [HEADER]
    # 6 cars at 36 km/h and 2 at 18 km/h on lanes 1/2, 1 truck, 1 bus,
    # 4 pedestrians, 1 bicycle.
    t = 0
    for i, (lane, spd) in enumerate([(1, 36), (2, 36), (1, 36), (2, 36),
                                     (1, 36), (2, 36), (1, 18), (2, 18)]):
        t = i * 60
        lines.append(row("Z1", f"2026-10-05 08:{t // 60:02d}:00",
                         f"2026-10-05 08:{t // 60:02d}:02", lane, "Car",
                         i, spd, 2.0))
    lines.append(row("Z1", "2026-10-05 08:03:30", "2026-10-05 08:03:34",
                     1, "Truck", 100, 36, 4.0, length=8))
    lines.append(row("Z1", "2026-10-05 08:04:30", "2026-10-05 08:04:36",
                     2, "Bus", 101, 36, 6.0, length=12))
    for j in range(4):
        lines.append(row("Z1", f"2026-10-05 08:0{j}:10",
                         f"2026-10-05 08:0{j}:20", 1, "Pedestrian",
                         200 + j, 4.5, 10.0, length=0.5))
    lines.append(row("Z1", "2026-10-05 08:05:10", "2026-10-05 08:05:13", 1,
                     "Bicycle", 300, 15, 3.0, length=1.8))
    # Window end: last exit at 08:10:00 so the recording is 10 min.
    lines.append(row("Z1", "2026-10-05 08:09:58", "2026-10-05 08:10:00", 1,
                     "Car", 8, 36, 2.0))
    return "".join(lines).encode()


# ── recognition ─────────────────────────────────────────────────────────

def test_the_users_header_is_recognised_as_a_traffic_flow_report():
    header = HEADER.strip().split(",")
    assert tfm.is_traffic_flow_header(header)
    mapping = tfm.map_columns(header)
    assert mapping["object_id"][0] == header.index("Object ID")
    assert mapping["speed"][1] == "km/h"
    assert mapping["lidar_id"][0] == header.index("Lidar ID")


@pytest.mark.parametrize("header", [
    "x,y,z", "x,y,z,intensity", "X,Y,Z,class,time,id",
    "lat,lon,elevation", "",
])
def test_point_cloud_headers_are_not_mistaken_for_reports(header):
    assert not tfm.is_traffic_flow_header(header.split(",") if header else [])


def test_header_only_export_is_refused_with_the_real_reason():
    with pytest.raises(tfm.TrafficFlowError) as info:
        tfm.parse_report(HEADER.encode(), "traffic_flow_detail_list.csv")
    assert info.value.code == "no_rows"
    assert "no detections" in info.value.message
    assert "Object Type" in info.value.detail["recognised_columns"].values()


@pytest.mark.parametrize("encode", [
    lambda t: t.encode("utf-8"),
    lambda t: b"\xef\xbb\xbf" + t.encode("utf-8"),
    lambda t: t.encode("utf-16"),                 # with BOM
    lambda t: t.encode("utf-16-le"),              # without BOM
    lambda t: t.replace(",", "\t").encode("utf-16"),   # Excel "Unicode text"
    lambda t: t.replace(",", ";").encode("cp1252"),
    lambda t: t.replace("\n", "\r\n").encode("utf-8"),
    lambda t: ('"' + t.strip().replace(",", '","') + '"\n').encode("utf-8"),
    lambda t: ("Traffic Flow Detail List\nExport time: 2026-11-11 12:00\n\n"
               + t).encode("utf-8"),
    lambda t: t.replace("(", "（").replace(")", "）").encode("utf-8"),
    lambda t: t.replace(" ", " ").encode("utf-8"),
])
def test_header_is_found_whatever_the_export_did_to_it(tmp_path, encode):
    path = tmp_path / "export.csv"
    path.write_bytes(encode(HEADER))
    assert tfm.sniff_file(path)
    with pytest.raises(tfm.TrafficFlowError) as info:
        tfm.parse_report(path.read_bytes(), "export.csv")
    assert info.value.code == "no_rows"


def test_title_lines_above_the_header_are_skipped():
    text = ("Traffic Flow Detail List\nSite: Keskustori\n" + HEADER +
            row("Z", "2026-10-05 08:00:00", "2026-10-05 08:00:02", 1, "Car",
                1, 30, 2))
    records, info = tfm.parse_report(text.encode(), "t.csv")
    assert len(records) == 1
    assert records[0]["line"] == 4
    assert any("title line" in n for n in info["notes"])


def test_a_non_report_csv_is_refused():
    with pytest.raises(tfm.TrafficFlowError) as info:
        tfm.parse_report(b"a,b,c\n1,2,3\n", "x.csv")
    assert info.value.code == "not_traffic_flow"


# ── classes ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("label,expected", [
    ("Car", "car"), ("Passenger car", "car"), ("VAN", "car"),
    ("Heavy vehicle", "truck"), ("Truck", "truck"), ("Bus", "bus"),
    ("Minibus", "bus"), ("Pedestrian", "pedestrian"), ("Person", "pedestrian"),
    ("Bicycle", "bicycle"), ("Cyclist", "bicycle"),
    ("Motorbike", "motorcycle"), ("Motorcycle", "motorcycle"),
    ("Ambulance", "emergency"), ("Tram", "tram"),
    ("Henkilöauto", "car"), ("Kuorma-auto", "truck"), ("Linja-auto", "bus"),
    ("Jalankulkija", "pedestrian"), ("Polkupyörä", "bicycle"),
    ("Moottoripyörä", "motorcycle"), ("Raitiovaunu", "tram"),
    ("Class 7", "unknown"),
])
def test_class_labels(label, expected):
    assert tfm.classify(label) == expected


def test_type_map_overrides_keywords():
    assert tfm.classify("Class 7", {"class 7": "truck"}) == "truck"


# ── parsing quirks ──────────────────────────────────────────────────────

def test_finnish_excel_export_parses():
    text = (
        "sep=;\n"
        "Vyöhyke;Saapumisaika;Poistumisaika;Kaista;Tyyppi;Object ID;"
        "Nopeus (m/s);Viipymäaika (s)\n"
        "A;05.10.2026 08:00:00,500;05.10.2026 08:00:02,500;1;Henkilöauto;1;10,0;2,0\n"
        "A;05.10.2026 08:00:10;05.10.2026 08:00:20;1;Jalankulkija;2;1,25;10\n"
        "A;05.10.2026 08:30:00;05.10.2026 08:30:03;2;Linja-auto;3;8,5;3\n"
    )
    raw = b"\xef\xbb\xbf" + text.encode("utf-8")
    records, info = tfm.parse_report(raw, "fi.csv")
    assert info["delimiter"] == ";"
    assert info["speed_unit"] == "m/s"
    assert [r["category"] for r in records] == ["car", "pedestrian", "bus"]
    assert records[0]["speed_kmh"] == pytest.approx(36.0)
    assert records[0]["exit"] - records[0]["entry"] == pytest.approx(2.0)
    assert records[2]["entry"] - records[0]["entry"] == pytest.approx(1799.5)


def test_epoch_milliseconds_and_missing_presence():
    text = ("Zone,Entry Time,Exit Time,Object Type,Speed\n"
            "Z,1791408000000,1791408004000,car,30\n")
    records, info = tfm.parse_report(text.encode(), "e.csv")
    assert info["time_format"]["entry"] == "epoch_ms"
    assert records[0]["presence_s"] == pytest.approx(4.0)   # exit - entry
    assert "Speed column has no unit; read as km/h." in info["notes"]


def test_bad_rows_are_skipped_and_counted_duplicates_once():
    text = HEADER + "".join([
        row("Z", "2026-10-05 08:00:00", "2026-10-05 08:00:02", 1, "Car", 1, 30, 2),
        row("Z", "2026-10-05 08:00:00", "2026-10-05 08:00:02", 1, "Car", 1, 30, 2),
        row("Z", "2026-10-05 08:00:05", "2026-10-05 08:00:01", 1, "Car", 2, 30, 2),
        row("Z", "2026-10-05 08:00:06", "2026-10-05 08:00:07", 1, "", 3, 30, 2),
        row("Z", "2026-10-05 08:00:08", "2026-10-05 08:00:09", 1, "Car", 4, 900, 2),
    ])
    records, info = tfm.parse_report(text.encode(), "d.csv")
    assert len(records) == 1
    assert info["duplicates"] == 1
    assert info["rows_skipped"] == {
        "exit time before entry time": 1,
        "missing object type": 1,
        "speed out of range (0-250 km/h)": 1,
    }


# ── measuring ───────────────────────────────────────────────────────────

def test_summary_counts_flows_and_speeds():
    records, _ = tfm.parse_report(small_report(), "s.csv")
    s = tfm.summarize(records)
    assert s["window"]["duration_s"] == pytest.approx(600.0)
    cats = s["categories"]
    assert cats["car"]["count"] == 9
    assert cats["car"]["flow_per_hour"] == pytest.approx(54.0)
    # Space-mean of 7x36 and 2x18 km/h is the harmonic mean, not 32.
    assert cats["car"]["speed_kmh"]["space_mean"] == pytest.approx(
        9 / (7 / 36 + 2 / 18), abs=0.01)
    assert cats["bicycle"]["simulated"] is False
    assert cats["pedestrian"]["simulated"] is True
    zone = s["zones"]["Z1"]
    assert zone["lanes"] == ["1", "2"]
    total_presence = 9 * 2 + 4 + 6 + 4 * 10 + 3
    assert zone["mean_occupancy"] == pytest.approx(total_presence / 600, abs=1e-3)


def test_calibration_states_its_figures_and_method():
    records, _ = tfm.parse_report(small_report(), "s.csv")
    s = tfm.summarize(records)
    cal = tfm.derive_calibration(records, s, network_lane_km=10.0,
                                 vehicle_capacity=195)
    assert cal["vehicle_mix"] == {"bus": pytest.approx(1 / 11, abs=1e-4),
                                  "car": pytest.approx(9 / 11, abs=1e-4),
                                  "truck": pytest.approx(1 / 11, abs=1e-4)}
    # q per lane = 11 veh / (1/6 h) / 2 lanes = 33 veh/h/lane.
    v_s = 11 / (9 / 36 + 2 / 18)
    k = 33 / v_s
    assert cal["density"]["veh_per_lane_km"] == pytest.approx(k, abs=1e-3)
    assert cal["vehicles"] == max(1, round(k * 10.0))
    assert "q/v" in cal["vehicles_method"]
    ped_ratio = 40 / (9 * 2 + 4 + 6)
    assert cal["pedestrians"] == round(ped_ratio * cal["vehicles"])
    assert any("bicycle" in n for n in cal["notes"])


def test_no_pedestrians_leaves_pedestrians_unchanged():
    text = HEADER + row("Z", "2026-10-05 08:00:00", "2026-10-05 08:00:02",
                        1, "Car", 1, 30, 2)
    records, _ = tfm.parse_report(text.encode(), "c.csv")
    cal = tfm.derive_calibration(records, tfm.summarize(records),
                                 network_lane_km=10.0)
    assert cal["pedestrians"] is None
    assert any("pedestrian population is left unchanged" in n
               for n in cal["notes"])


# ── engine ──────────────────────────────────────────────────────────────

@pytest.fixture()
def engine():
    random.seed(5)
    with contextlib.redirect_stdout(io.StringIO()):
        rn = RoadNetwork()
        rn.load_from_json(str(MAP_PATH))
        return SimulationEngine(rn)


def test_vehicle_mix_validation(engine):
    with pytest.raises(ValueError):
        engine.set_vehicle_mix({"tank": 1.0})
    with pytest.raises(ValueError):
        engine.set_vehicle_mix({"car": 0})
    assert engine.set_vehicle_mix({"car": 3, "bus": 1}) == {"car": 0.75,
                                                            "bus": 0.25}
    assert engine.set_vehicle_mix(None) is None


def test_spawns_and_topups_draw_from_the_mix(engine):
    engine.set_vehicle_mix({"truck": 1.0})
    with contextlib.redirect_stdout(io.StringIO()):
        engine.set_population(vehicles=12)
    assert {v.type for v in engine.vehicles} == {"truck"}
    # The maintenance top-up path (spawn_agents without a type) too.
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 3, "pedestrians": 0})
    assert {v.type for v in engine.vehicles} == {"truck"}
    # An explicit type still wins.
    with contextlib.redirect_stdout(io.StringIO()):
        engine.spawn_agents({"vehicles": 1, "vehicle_type": "car"})
    assert "car" in {v.type for v in engine.vehicles}


def test_snapshot_reports_types_and_speeds(engine):
    engine.set_vehicle_mix({"car": 1, "bus": 1})
    with contextlib.redirect_stdout(io.StringIO()):
        engine.set_population(vehicles=20)
        for _ in range(60):
            engine.update(1 / 30)
    snap = engine.traffic_snapshot()
    assert snap["vehicles"] == len(engine.vehicles)
    assert set(snap["vehicles_by_type"]) <= {"car", "bus"}
    assert snap["vehicle_mix"] == {"car": 0.5, "bus": 0.5}
    assert engine.network_lane_km() > 1.0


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
    monkeypatch.setattr(server, "is_running", True)   # do not start the loop
    return engine


def test_lidar_upload_routes_a_report_to_traffic_flow(api):
    resp = call(server.lidar_upload(FakeRequest(
        raw=small_report(), query={"filename": "report.csv"})))
    payload = body_of(resp)
    assert resp.status_code == 200, payload
    assert payload["kind"] == "traffic_flow"
    assert payload["summary"]["detections"] == 16
    assert payload["calibration"]["network_lane_km"] > 1.0


def test_lidar_upload_of_the_users_header_only_file(api):
    resp = call(server.lidar_upload(FakeRequest(
        raw=HEADER.encode(),
        query={"filename": "traffic_flow_detail_list_history_1791408043448.csv"})))
    payload = body_of(resp)
    assert resp.status_code == 400
    assert payload["kind"] == "traffic_flow"
    assert payload["code"] == "no_rows"


def test_unrecognised_table_says_what_its_first_line_is(api):
    resp = call(server.lidar_upload(FakeRequest(
        raw=b"Name,Colour,Size\nfoo,red,big\n",
        query={"filename": "other.csv"})))
    payload = body_of(resp)
    assert resp.status_code == 400
    assert payload["code"] == "not_a_point_cloud"
    assert payload["detail"]["first_line"] == "Name,Colour,Size"


def test_apply_compare_and_clear(api):
    up = body_of(call(server.traffic_flow_upload(FakeRequest(
        raw=small_report(), query={"filename": "r.csv"}))))
    iid = up["import_id"]

    refused = call(server.traffic_flow_apply(iid, FakeRequest(payload={})))
    assert refused.status_code == 400
    assert body_of(refused)["code"] == "confirmation_required"
    assert api.traffic_snapshot()["vehicle_mix"] is None

    resp = call(server.traffic_flow_apply(iid, FakeRequest(
        payload={"confirm": True, "vehicles": 22, "pedestrians": 5})))
    applied = body_of(resp)
    assert resp.status_code == 200, applied
    assert applied["applied"] is True
    snap = api.traffic_snapshot()
    assert snap["vehicles"] == 22
    assert snap["pedestrians"] == 5
    assert set(snap["vehicle_mix"]) == {"car", "truck", "bus"}

    cmp_ = body_of(call(server.traffic_flow_compare(iid)))
    assert cmp_["status"] == "ok"
    assert cmp_["simulated_vehicles"] == 22
    assert 0.0 <= cmp_["mix_distance"] <= 1.0

    call(server.traffic_flow_clear())
    assert api.traffic_snapshot()["vehicle_mix"] is None


def test_reclassify_with_a_type_map(api):
    text = HEADER + "".join(
        row("Z", f"2026-10-05 08:0{i}:00", f"2026-10-05 08:0{i}:02", 1,
            "Class 7", i, 30, 2) for i in range(3))
    up = body_of(call(server.traffic_flow_upload(FakeRequest(
        raw=text.encode(), query={"filename": "c7.csv"}))))
    assert up["calibration"]["vehicle_mix"] is None
    again = body_of(call(server.traffic_flow_reclassify(
        up["import_id"], FakeRequest(payload={"type_map": {"Class 7": "truck"}}))))
    assert again["calibration"]["vehicle_mix"] == {"truck": 1.0}


def test_unknown_import_is_404(api):
    resp = call(server.traffic_flow_compare("tf_nope"))
    assert resp.status_code == 404
