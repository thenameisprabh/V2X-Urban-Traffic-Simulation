"""
LiDAR traffic *bin* reports: per-zone counts aggregated over fixed intervals.

The same LiDAR analytics platforms that export one row per object (see
traffic_flow.py) also export aggregates -- one row per zone per interval:

    Record Time, Zone Name, Lane, Direction, Phase, Volume,
    Time Mean Speed(km/h), TMC Thru, TMC Left, TMC Right, TMC U-Turn,
    Event: <name>, ..., Interval Duration(s)

There is no object class here, so no vehicle mix. What there is, over days
or weeks, is:

    DEMAND   vehicles per hour on every counted lane, by hour of day,
             separately for weekdays and weekends
    SPEED    time-mean speed by hour of day, where a zone measures it
    TURNS    turning-movement counts (through / left / right / U-turn)
             per junction approach
    EVENTS   event counters (pedestrian requests, cyclist counts,
             speeding, stopped vehicles...) -- reported, not calibrated on,
             because a count of push-button requests is not a population

and the calibration it supports is a vehicle population for a chosen hour
(q = k * v, as for the per-object report) plus straight/left/right
weights for the simulation's turn choice.

Zones are classified by what they actually contain, not by name: a zone
that only ever reports zeros is listed as empty rather than dragging the
averages down.
"""

from datetime import datetime, timezone

from .traffic_flow import (TrafficFlowError, _decode, _normalise_header,
                           _parse_number, _r, _split_table, _TimeColumnParser,
                           sniff_file, is_traffic_flow_header)


# ── Column recognition ──────────────────────────────────────────────────

FIELD_ALIASES = {
    "time":      ("record time", "time", "timestamp", "date time", "datetime",
                  "interval start", "interval end", "start time", "end time",
                  "bin time", "period", "aika"),
    "zone":      ("zone name", "zone", "zone id", "detection zone", "area",
                  "vyohyke", "alue"),
    "lane":      ("lane", "lane id", "lane number", "kaista"),
    "direction": ("direction", "heading", "suunta"),
    "phase":     ("phase", "signal phase", "vaihe"),
    "volume":    ("volume", "count", "vehicle count", "vehicles", "flow",
                  "maara", "liikennemaara"),
    "speed":     ("time mean speed", "mean speed", "average speed",
                  "avg speed", "space mean speed", "speed", "nopeus"),
    "occupancy": ("occupancy", "occupancy rate", "kayttoaste"),
    "tmc_thru":  ("tmc thru", "tmc through", "thru", "through", "straight",
                  "tmc straight"),
    "tmc_left":  ("tmc left", "left", "left turn"),
    "tmc_right": ("tmc right", "right", "right turn"),
    "tmc_uturn": ("tmc u turn", "tmc uturn", "u turn", "uturn"),
    "interval":  ("interval duration", "interval", "bin size", "duration",
                  "interval length"),
}

TMC_FIELDS = ("tmc_thru", "tmc_left", "tmc_right", "tmc_uturn")
MOVEMENT_NAMES = {"tmc_thru": "straight", "tmc_left": "left",
                  "tmc_right": "right", "tmc_uturn": "u_turn"}


def map_columns(header):
    """{field: (index, unit)} plus [(index, event_name)] for Event: columns."""
    normalised = [_normalise_header(c) for c in header]
    candidates = []
    for field, aliases in FIELD_ALIASES.items():
        for idx, (name, unit) in enumerate(normalised):
            if name in aliases:
                candidates.append((len(name), field, idx, unit))
    candidates.sort(key=lambda c: -c[0])
    mapping, used = {}, set()
    for _len, field, idx, unit in candidates:
        if field in mapping or idx in used:
            continue
        mapping[field] = (idx, unit)
        used.add(idx)
    events = []
    for idx, cell in enumerate(header):
        name, _unit = normalised[idx]
        if idx not in used and name.startswith("event"):
            label = str(cell).split(":", 1)[-1].strip().lstrip("﻿")
            events.append((idx, label or str(cell).strip()))
    return mapping, events


def is_traffic_bins_header(header):
    """A time column and a volume column, and no per-object class column --
    with one, the file is a per-object report (traffic_flow.py)."""
    if is_traffic_flow_header(header):
        return False
    mapping, _events = map_columns(header)
    return "time" in mapping and "volume" in mapping


def report_kind(path):
    """'traffic_flow' | 'traffic_bins' | None for a file on disk."""
    if sniff_file(path):
        return "traffic_flow"
    if sniff_file(path, predicate=is_traffic_bins_header):
        return "traffic_bins"
    return None


# ── Parsing ─────────────────────────────────────────────────────────────

def parse_bins(raw_bytes, filename="bins.csv"):
    if not raw_bytes:
        raise TrafficFlowError("empty_file", f"{filename} is empty (0 bytes).")
    text = _decode(raw_bytes)
    header, rows, delimiter, title_lines = _split_table(
        text, predicate=is_traffic_bins_header)
    if not header or not is_traffic_bins_header(header):
        raise TrafficFlowError(
            "not_traffic_bins",
            f"{filename} does not look like a traffic count report: it needs "
            f"a time column and a volume column.", {"header": header})
    mapping, events = map_columns(header)
    recognised = {f: header[i] for f, (i, _u) in mapping.items()}
    data_rows = [r for r in rows if any(str(c).strip() for c in r)]
    if not data_rows:
        raise TrafficFlowError(
            "no_rows",
            f"{filename} is a traffic count report, but it contains no rows "
            f"-- only the header line. Export again with a time range that "
            f"has data.", {"recognised_columns": recognised, "rows": 0})

    notes = []
    if title_lines:
        notes.append(f"Skipped {title_lines} title line(s) above the header.")

    def cell(row, field):
        entry = mapping.get(field)
        if entry is None or entry[0] >= len(row):
            return ""
        return str(row[entry[0]]).strip()

    def num(text):
        return _parse_number(text, delimiter)

    time_parser = _TimeColumnParser([cell(r, "time") for r in data_rows[:2000]])
    if time_parser.kind is None:
        raise TrafficFlowError(
            "unreadable_time",
            f"Could not read the time format of {recognised['time']!r} "
            f"(e.g. {cell(data_rows[0], 'time')!r}).",
            {"recognised_columns": recognised})

    speed_unit = (mapping.get("speed") or (None, None))[1]
    speed_factor = 3.6 if speed_unit and speed_unit.replace(" ", "").lower() in ("m/s", "mps") else 1.0

    parsed, skipped = [], {}
    for row in data_rows:
        ts = time_parser.parse(cell(row, "time"))
        if ts is None:
            skipped["unreadable time"] = skipped.get("unreadable time", 0) + 1
            continue
        interval = num(cell(row, "interval"))
        speed = num(cell(row, "speed"))
        rec = {
            "t": ts,
            "interval": interval if interval and interval > 0 else None,
            "zone": cell(row, "zone") or "(all)",
            "lane": _dash_none(cell(row, "lane")),
            "direction": _dash_none(cell(row, "direction")),
            "phase": _dash_none(cell(row, "phase")),
            "volume": num(cell(row, "volume")),
            "speed": speed * speed_factor if speed is not None else None,
            "occupancy": num(cell(row, "occupancy")),
            "tmc": {f: (num(cell(row, f)) or 0.0) for f in TMC_FIELDS
                    if f in mapping},
            "events": {},
        }
        for idx, label in events:
            value = _parse_number(row[idx], delimiter) if idx < len(row) else None
            if value:
                rec["events"][label] = value
        parsed.append(rec)

    if not parsed:
        raise TrafficFlowError("no_valid_rows",
                               f"{filename}: none of the rows could be read.",
                               {"skipped": skipped})

    # Interval: per-row column, else the most common gap between timestamps.
    if all(r["interval"] for r in parsed):
        default_interval = _mode([r["interval"] for r in parsed])
    else:
        stamps = sorted({r["t"] for r in parsed})
        gaps = [b - a for a, b in zip(stamps, stamps[1:]) if b > a]
        default_interval = _mode(gaps) if gaps else 900.0
        notes.append(f"No interval column; bins assumed to be "
                     f"{default_interval:.0f} s from the timestamp spacing.")
    for r in parsed:
        r["interval"] = r["interval"] or default_interval

    # Does the timestamp mark the start or the end of its bin? A header
    # that says so decides; otherwise a first bin stamped exactly one
    # interval after midnight (00:15 for 15-min bins) is end-stamped.
    time_header = recognised["time"].lower()
    first = min(r["t"] for r in parsed)
    if "end" in time_header:
        end_stamped = True
    elif "start" in time_header or "begin" in time_header:
        end_stamped = False
    else:
        tod = _time_of_day(first, time_parser.kind)
        end_stamped = tod is not None and abs(tod - default_interval) < 1.0
    for r in parsed:
        r["start"] = r["t"] - r["interval"] if end_stamped else r["t"]
    notes.append("Timestamps read as the END of each bin." if end_stamped
                 else "Timestamps read as the START of each bin.")

    info = {
        "filename": filename,
        "delimiter": {"\t": "tab"}.get(delimiter, delimiter),
        "recognised_columns": recognised,
        "event_columns": [label for _i, label in events],
        "time_format": time_parser.describe(),
        "bin_s": default_interval,
        "timestamps_mark": "end" if end_stamped else "start",
        "rows_total": len(data_rows),
        "rows_used": len(parsed),
        "rows_skipped": skipped,
        "notes": notes,
        "absolute_time": time_parser.kind not in ("time_only", "seconds"),
    }
    return parsed, info


def _dash_none(text):
    return None if text in ("", "-", "--", "n/a", "N/A") else text


def _mode(values):
    counts = {}
    for v in values:
        counts[round(v, 3)] = counts.get(round(v, 3), 0) + 1
    return max(counts, key=lambda k: counts[k])


def _time_of_day(ts, kind):
    if kind in ("time_only", "seconds"):
        return ts % 86400
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.hour * 3600 + dt.minute * 60 + dt.second


def _dt(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc)


# ── Measuring ───────────────────────────────────────────────────────────

DAY_TYPES = ("weekday", "weekend")


def summarize_bins(records, info):
    absolute = info["absolute_time"]
    start = min(r["start"] for r in records)
    end = max(r["start"] + r["interval"] for r in records)
    days = (end - start) / 86400.0

    # Classify zones by content.
    zones = {}
    for r in records:
        z = zones.setdefault(r["zone"], {
            "rows": 0, "volume": 0.0, "speed_bins": 0, "speed_sum": 0.0,
            "tmc": {MOVEMENT_NAMES[f]: 0.0 for f in TMC_FIELDS},
            "events": {}, "lanes": set(), "directions": set(),
            "phases": set(), "occupancy_sum": 0.0, "occupancy_bins": 0})
        z["rows"] += 1
        z["volume"] += r["volume"] or 0.0
        if r["speed"] is not None:
            z["speed_bins"] += 1
            z["speed_sum"] += r["speed"]
        if r["occupancy"] is not None:
            z["occupancy_bins"] += 1
            z["occupancy_sum"] += r["occupancy"]
        for f, v in r["tmc"].items():
            z["tmc"][MOVEMENT_NAMES[f]] += v
        for k, v in r["events"].items():
            z["events"][k] = z["events"].get(k, 0.0) + v
        for key, field in (("lanes", "lane"), ("directions", "direction"),
                           ("phases", "phase")):
            if r[field] is not None:
                z[key].add(r[field])

    hours_total = (end - start) / 3600.0
    zone_out = {}
    for name, z in zones.items():
        tmc_total = sum(z["tmc"].values())
        kinds = []
        if z["volume"] > 0:
            kinds.append("count")
        if z["speed_bins"]:
            kinds.append("speed")
        if tmc_total > 0:
            kinds.append("turning")
        if z["events"]:
            kinds.append("events")
        zone_out[name] = {
            "kinds": kinds or ["empty"],
            "lanes": sorted(z["lanes"]),
            "directions": sorted(z["directions"]),
            "phases": sorted(z["phases"]),
            "volume": _r(z["volume"], 0),
            "flow_per_hour": _r(z["volume"] / hours_total, 1) if hours_total else None,
            "mean_speed_kmh": _r(z["speed_sum"] / z["speed_bins"]) if z["speed_bins"] else None,
            "mean_occupancy": _r(z["occupancy_sum"] / z["occupancy_bins"], 3) if z["occupancy_bins"] else None,
            "turning": ({k: _r(v, 0) for k, v in z["tmc"].items()}
                        if tmc_total > 0 else None),
            "events": {k: _r(v, 0) for k, v in sorted(z["events"].items())},
        }
    count_zones = [n for n, z in zone_out.items() if "count" in z["kinds"]]
    lanes_counted = sum(max(1, len(zone_out[n]["lanes"])) for n in count_zones)

    # Hour-of-day profiles: per (date, hour) totals first, then the mean
    # over the dates of each day type, so a partly-covered day does not
    # count as a quiet one.
    def day_key(ts):
        if not absolute:
            return ("all", int((ts % 86400) // 3600))
        d = _dt(ts)
        return (d.date().isoformat(), d.hour)

    def day_type(date_key):
        if date_key == "all":
            return "weekday"
        return "weekend" if datetime.fromisoformat(date_key).weekday() >= 5 else "weekday"

    vol_cells, speed_cells, covered = {}, {}, {}
    count_set = set(count_zones)
    for r in records:
        key = day_key(r["start"])
        covered[key] = covered.get(key, 0.0) + (r["interval"] if r["zone"] in count_set else 0)
        if r["zone"] in count_set:
            vol_cells[key] = vol_cells.get(key, 0.0) + (r["volume"] or 0.0)
        if r["speed"] is not None:
            weight = r["volume"] if r["volume"] else 1.0
            s = speed_cells.setdefault(key, [0.0, 0.0])
            s[0] += r["speed"] * weight
            s[1] += weight

    def profile(cells, reducer):
        out: dict[str, list[float | None]] = {dt_: [None] * 24 for dt_ in DAY_TYPES}
        buckets = {dt_: [[] for _ in range(24)] for dt_ in DAY_TYPES}
        for (date_key, hour), value in cells.items():
            v = reducer(date_key, hour, value)
            if v is not None:
                buckets[day_type(date_key)][hour].append(v)
        days_seen = {dt_: set() for dt_ in DAY_TYPES}
        for (date_key, _h) in cells:
            days_seen[day_type(date_key)].add(date_key)
        for dt_ in DAY_TYPES:
            for h in range(24):
                vals = buckets[dt_][h]
                out[dt_][h] = _r(sum(vals) / len(vals), 1) if vals else None
        return out, {k: len(v) for k, v in days_seen.items()}

    def flow_reducer(date_key, hour, total):
        # Scale a partly-covered hour up to a full hour of counting.
        cov = covered.get((date_key, hour), 0.0)
        full = 3600.0 * len(count_zones)
        if cov <= 0 or not count_zones:
            return None
        return total * full / cov

    demand, day_counts = profile(vol_cells, flow_reducer)
    speed_prof, _ = profile(speed_cells,
                            lambda d, h, s: s[0] / s[1] if s[1] else None)

    peaks = {}
    for dt_ in DAY_TYPES:
        vals = [(v, h) for h, v in enumerate(demand[dt_]) if v is not None]
        if vals:
            v, h = max(vals)
            peaks[dt_] = {"hour": h, "vehicles_per_hour": v}

    # Turning movements, network-wide and per approach.
    turning_total = {m: 0.0 for m in MOVEMENT_NAMES.values()}
    approaches = {}
    for name, z in zone_out.items():
        if z["turning"]:
            approaches[name] = z["turning"]
            for m, v in z["turning"].items():
                turning_total[m] += v
    t_sum = sum(turning_total.values())
    turning = None
    if t_sum > 0:
        turning = {
            "counts": {m: _r(v, 0) for m, v in turning_total.items()},
            "shares": {m: _r(v / t_sum, 4) for m, v in turning_total.items()},
            "approaches": {
                name: {"counts": counts,
                       "shares": {m: _r(v / sum(counts.values()), 4)
                                  for m, v in counts.items()}}
                for name, counts in approaches.items()},
        }

    events = {}
    for name, z in zone_out.items():
        for k, v in z["events"].items():
            e = events.setdefault(k, {"total": 0.0, "zones": {}})
            e["total"] += v
            e["zones"][name] = v
    for e in events.values():
        e["per_day"] = _r(e["total"] / days, 1) if days > 0 else None
        e["total"] = _r(e["total"], 0)

    total_volume = sum(zone_out[n]["volume"] for n in count_zones)
    return {
        "window": {
            "start": start, "end": end,
            "start_label": _label(start, absolute),
            "end_label": _label(end, absolute),
            "duration_s": _r(end - start, 0),
            "days": _r(days, 2),
            "day_counts": day_counts,
            "bin_s": info["bin_s"],
        },
        "zones": zone_out,
        "count_zones": count_zones,
        "lanes_counted": lanes_counted,
        "empty_zones": sorted(n for n, z in zone_out.items() if z["kinds"] == ["empty"]),
        "total_volume": _r(total_volume, 0),
        "demand_profile": demand,          # vehicles/h summed over count zones
        "speed_profile": speed_prof,       # km/h
        "peaks": peaks,
        "turning": turning,
        "events": events,
    }


def _label(ts, absolute):
    if not absolute:
        h, rem = divmod(int(ts % 86400), 3600)
        return f"{h:02d}:{rem // 60:02d}"
    return _dt(ts).strftime("%Y-%m-%d %H:%M")


# ── Calibrating ─────────────────────────────────────────────────────────

def derive_bins_calibration(summary, network_lane_km=None, vehicle_capacity=None):
    """
    A vehicle target for every (day type, hour), and turn weights. The UI
    picks the hour; the server applies the matching row.
    """
    notes = []
    lanes = summary["lanes_counted"]
    demand = summary["demand_profile"]
    speeds = summary["speed_profile"]
    all_speeds = [v for dt_ in DAY_TYPES for v in speeds[dt_] if v]
    fallback_speed = (sum(all_speeds) / len(all_speeds)) if all_speeds else None

    by_hour = {dt_: [] for dt_ in DAY_TYPES}
    for dt_ in DAY_TYPES:
        for h in range(24):
            q_total = demand[dt_][h]
            v = speeds[dt_][h] or fallback_speed
            row = {"hour": h, "vehicles_per_hour": q_total,
                   "speed_kmh": _r(v) if v else None,
                   "flow_per_lane_h": None, "density_veh_per_lane_km": None,
                   "vehicles": None}
            if q_total is not None and lanes and v:
                q_lane = q_total / lanes
                k = q_lane / v
                row["flow_per_lane_h"] = _r(q_lane, 1)
                row["density_veh_per_lane_km"] = _r(k, 3)
                if network_lane_km:
                    row["vehicles"] = max(1, int(round(k * network_lane_km)))
            by_hour[dt_].append(row)

    if not summary["count_zones"]:
        notes.append("No zone reports a non-zero volume, so no vehicle "
                     "population can be derived.")
    if not all_speeds:
        notes.append("No zone reports speeds, so density (and with it the "
                     "vehicle population) cannot be derived.")
    elif not any(z["mean_speed_kmh"] and "count" in z["kinds"]
                 for z in summary["zones"].values()):
        notes.append("Speeds come from a separate speed zone, not the "
                     "counting zones; they are applied to all counted lanes.")
    notes.append("Population uses q = k x v: the mean flow per counted lane "
                 f"({lanes} lanes) over the hour's time-mean speed, applied "
                 "to the whole network's lane length. Time-mean speed is a "
                 "little higher than the space-mean speed the relation "
                 "wants, so this slightly understates density.")
    if vehicle_capacity:
        over = [r["vehicles"] for dt_ in DAY_TYPES for r in by_hour[dt_]
                if r["vehicles"] and r["vehicles"] > vehicle_capacity]
        if over:
            notes.append(f"Some hours exceed the network capacity of "
                         f"{vehicle_capacity}; the simulation clamps them.")

    turn_weights = None
    turning = summary["turning"]
    if turning:
        s = turning["shares"]
        base = {m: s.get(m, 0.0) for m in ("straight", "left", "right")}
        total = sum(base.values())
        if total > 0:
            turn_weights = {m: _r(v / total, 4) for m, v in base.items()}
            notes.append("Turning ratios act per approach, wherever a driver "
                         "has a choice; where the map forces a turn "
                         "(T-junctions, road ends) the map decides. Compare "
                         "against 'Sim 4-way', not the network-wide total.")
        if s.get("u_turn"):
            notes.append(f"U-turns ({s['u_turn'] * 100:.1f}% of measured "
                         f"movements) are left out: the simulation never "
                         f"U-turns at a junction.")
    else:
        notes.append("No turning-movement counts, so turn choice stays "
                     "uniform.")

    notes.append("No object classes in an aggregated report, so the "
                 "vehicle mix is left unchanged. Event counters (e.g. "
                 "pedestrian requests, cyclist counts) are shown but not "
                 "used: a request count is not a population.")

    default = None
    peak = summary["peaks"].get("weekday") or summary["peaks"].get("weekend")
    if peak:
        dt_ = "weekday" if summary["peaks"].get("weekday") else "weekend"
        default = {"day_type": dt_, "hour": peak["hour"]}

    return {
        "by_hour": by_hour,
        "default": default,
        "turn_weights": turn_weights,
        "turn_weights_method": ("network-wide share of through / left / "
                                "right turning-movement counts"),
        "network_lane_km": _r(network_lane_km, 3) if network_lane_km else None,
        "vehicle_capacity": vehicle_capacity,
        "notes": notes,
    }


def compare_bins(summary, calibration, snapshot, day_type=None, hour=None):
    """Measured turning shares and hour figures vs. the running simulation."""
    moves = ("straight", "left", "right")
    made = snapshot.get("turn_movements") or {}
    four = snapshot.get("turn_movements_four_way") or {}
    made_total = sum(made.get(m, 0) for m in moves)
    four_total = sum(four.get(m, 0) for m in moves)
    crossings = snapshot.get("turn_crossings") or {}
    measured = (calibration or {}).get("turn_weights") or {}
    turns = []
    for m in moves:
        turns.append({
            "movement": m,
            "measured_share": measured.get(m),
            # Like-for-like: approaches that offer all three movements, as
            # the measured junction's approaches do.
            "simulated_share_four_way": (_r(four.get(m, 0) / four_total, 4)
                                         if four_total else None),
            "simulated_share": (_r(made.get(m, 0) / made_total, 4)
                                if made_total else None),
        })
    straight_ceiling = (_r(crossings.get("straight_offered", 0) / crossings["total"], 4)
                        if crossings.get("total") else None)
    row = None
    if day_type in DAY_TYPES and hour is not None and calibration:
        row = calibration["by_hour"][day_type][int(hour) % 24]
    speeds = []
    for t in snapshot.get("vehicles_by_type", {}).values():
        if t.get("speed_kmh", {}).get("n"):
            speeds.append((t["speed_kmh"]["mean"], t["speed_kmh"]["n"]))
    sim_mean = (sum(m * n for m, n in speeds) / sum(n for _m, n in speeds)
                if speeds else None)
    return {
        "turns": turns,
        "turns_observed_in_sim": made_total,
        "turns_observed_four_way": four_total,
        "straight_offered_share": straight_ceiling,
        "turn_weights_active": snapshot.get("turn_weights"),
        "hour": row,
        "simulated_vehicles": snapshot.get("vehicles"),
        "simulated_mean_speed_kmh": _r(sim_mean) if sim_mean is not None else None,
        "note": ("'Sim 4-way' counts crossings at approaches offering "
                 "straight, left and right -- comparable to the measured "
                 "junction. 'Sim all' counts every crossing; on this map "
                 "many approaches force a turn (T-junctions, road ends), so "
                 "its straight share cannot exceed the share of crossings "
                 "where straight is offered at all. Counts run since the "
                 "simulation was last cleared."),
    }


# ── Import record ───────────────────────────────────────────────────────

class TrafficBinsImport:
    kind = "traffic_bins"

    def __init__(self, import_id, filename, source_path, info, summary,
                 calibration):
        self.import_id = import_id
        self.filename = filename
        self.source_path = source_path
        self.created = datetime.now(tz=timezone.utc).timestamp()
        self.info = info
        self.summary = summary
        self.calibration = calibration
        self.applied: dict | None = None
        self.type_map: dict = {}

    @property
    def detections(self):
        return self.summary.get("total_volume")

    def to_dict(self):
        return {
            "kind": self.kind,
            "import_id": self.import_id,
            "filename": self.filename,
            "created": self.created,
            "parse": self.info,
            "summary": self.summary,
            "calibration": self.calibration,
            "applied": self.applied,
        }


def build_bins_import(import_id, raw, filename, source_path=None,
                      network_lane_km=None, vehicle_capacity=None):
    records, info = parse_bins(raw, filename)
    summary = summarize_bins(records, info)
    calibration = derive_bins_calibration(summary, network_lane_km,
                                          vehicle_capacity)
    return TrafficBinsImport(import_id, filename, source_path, info, summary,
                             calibration)
