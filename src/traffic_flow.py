"""
LiDAR traffic-flow reports: import, measure, calibrate, compare.

A LiDAR unit installed at a junction usually ships with analytics software
that does the perception itself and exports *one row per detected object*:

    Zone Name, Entry Time, Exit Time, Lane, Direction, Object Type,
    Object ID, Speed (km/h), Presence Time (s), Length (m), Width (m),
    Height (m), Lidar ID

That is not a point cloud, so `src.lidar` (which reconstructs geometry from
x, y, z points) cannot use it. What it *is* is ground truth about traffic:
how much of it there is, what it is made of, and how fast it moves. This
module turns it into three things:

    MEASURE    per-class / per-zone counts, flows (veh/h), speed
               distributions, zone occupancy, and a time profile
    CALIBRATE  a vehicle-type mix and population target for the running
               simulation, each with the assumption it rests on
    COMPARE    measured vs. simulated traffic mix and speeds

What it deliberately does not do: place objects on the map. A row says
"zone X, lane 2", never where zone X is, so there is no honest way to put
a detected car at a coordinate. Calibration works on aggregates only.

Pure standard library -- no numpy -- so it works even where the point-cloud
stack cannot be imported.
"""

import csv
import io
import math
import os
import re
import time
import unicodedata
import uuid
from datetime import datetime, timezone


# ── Errors ──────────────────────────────────────────────────────────────

class TrafficFlowError(ValueError):
    """A report that cannot be used, with a reason a user can act on.
    Same shape as `src.lidar.ImportValidationError` so the API layer and UI
    handle both identically."""

    def __init__(self, code, message, detail=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = dict(detail or {})

    def to_dict(self):
        return {"status": "error", "code": self.code,
                "message": self.message, "detail": self.detail}


# A day of detections at a busy junction is a few hundred thousand rows,
# ~30 MiB. The cap is about not exhausting memory (the whole report is
# parsed in memory), not about plausibility.
MAX_REPORT_BYTES = 256 * 1024 * 1024


def safe_filename(name):
    """Client-supplied filename -> something safe to write; keeps the
    extension."""
    base = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:64].strip("._-") or "upload"
    ext = re.sub(r"[^A-Za-z0-9]", "", ext)[:8].lower()
    return f"{stem}.{ext}" if ext else stem


# ── Column recognition ──────────────────────────────────────────────────

# Canonical field -> header spellings seen in vendor exports (compared after
# normalisation: lower-case, units in brackets removed, punctuation -> space).
FIELD_ALIASES = {
    "zone":        ("zone name", "zone", "zone id", "detection zone",
                    "area", "region", "vyohyke", "alue"),
    "entry_time":  ("entry time", "enter time", "start time", "entry",
                    "time in", "first seen", "in time", "timestamp", "time",
                    "date time", "datetime", "saapumisaika"),
    "exit_time":   ("exit time", "leave time", "end time", "exit",
                    "time out", "last seen", "out time", "poistumisaika"),
    "lane":        ("lane", "lane id", "lane name", "lane number", "kaista"),
    "direction":   ("direction", "heading", "dir", "suunta"),
    "object_type": ("object type", "object class", "class", "type",
                    "category", "classification", "object category",
                    "vehicle class", "vehicle type", "luokka", "tyyppi"),
    "object_id":   ("object id", "track id", "tracking id", "id",
                    "object", "track"),
    "speed":       ("speed", "velocity", "avg speed", "average speed",
                    "mean speed", "nopeus"),
    "presence":    ("presence time", "dwell time", "presence", "duration",
                    "time in zone", "occupancy time", "viipymaaika"),
    "length":      ("length", "object length", "pituus"),
    "width":       ("width", "object width", "leveys"),
    "height":      ("height", "object height", "korkeus"),
    "lidar_id":    ("lidar id", "sensor id", "lidar", "sensor", "device id",
                    "device", "sensor name"),
}

# A header is a traffic-flow report when it names the object class and at
# least two of these -- enough to rule out an x,y,z point-cloud CSV, whose
# header (if any) names coordinates.
_SIGNATURE_FIELDS = ("entry_time", "exit_time", "zone", "speed",
                     "presence", "lane", "object_id")

# Unit -> multiplier into the canonical unit (km/h, metres, seconds).
_SPEED_UNITS = {"km/h": 1.0, "kmh": 1.0, "kph": 1.0, "km h": 1.0,
                "m/s": 3.6, "mps": 3.6, "m s": 3.6, "mph": 1.609344}
_LENGTH_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "ft": 0.3048}
_DURATION_UNITS = {"s": 1.0, "sec": 1.0, "ms": 0.001, "min": 60.0}


def _fold(text):
    """Compatibility + accent folding: full-width '（' -> '(', 'ä' -> 'a',
    zero-width and non-breaking spaces -> plain space."""
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[​‌‍⁠﻿]", "", text)


def _normalise_header(cell):
    """'Speed (km/h)' -> ('speed', 'km/h'). Accent-folds Finnish ä/ö."""
    text = _fold(cell).strip().lower()
    unit = None
    match = re.search(r"[\(\[]([^\)\]]*)[\)\]]", text)
    if match:
        unit = match.group(1).strip()
        text = text[:match.start()] + text[match.end():]
    text = text.replace("ä", "a").replace("ö", "o").replace("å", "a")
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return text, unit


def map_columns(header):
    """
    Header cells -> {field: (column_index, unit)}. Each column is used for
    at most one field, and the longest matching alias wins, so 'Object ID'
    becomes object_id rather than being half-claimed by 'object'.
    """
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
    return mapping


def is_traffic_flow_header(header):
    names = {_normalise_header(c)[0] for c in header}
    if {"x", "y", "z"} <= names:
        return False        # a (possibly labelled) point cloud, not a report
    mapping = map_columns(header)
    if "object_type" not in mapping:
        return False
    return sum(1 for f in _SIGNATURE_FIELDS if f in mapping) >= 2


# ── Reading ─────────────────────────────────────────────────────────────

def _decode(raw):
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace")
    # UTF-16 without a BOM: every other byte of ASCII text is NUL.
    head = raw[:400]
    if len(head) >= 4:
        if head[1::2].count(0) > 0.4 * len(head[1::2]):
            return raw.decode("utf-16-le", errors="replace")
        if head[0::2].count(0) > 0.4 * len(head[0::2]):
            return raw.decode("utf-16-be", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")   # Excel on Windows


def _guess_delimiter(line):
    counts = {d: line.count(d) for d in (",", ";", "\t", "|")}
    delimiter = max(counts, key=lambda d: counts[d])
    return delimiter if counts[delimiter] else ","


# Vendor exports often put a title, an export timestamp or a filter summary
# above the real header. Look this far down for it.
HEADER_SEARCH_LINES = 25


def _locate_header(lines, forced=None, predicate=None):
    """(index, delimiter) of the first line that `predicate` (default: a
    traffic-flow header) accepts, or (None, None)."""
    predicate = predicate or is_traffic_flow_header
    for i, line in enumerate(lines[:HEADER_SEARCH_LINES]):
        if not line.strip():
            continue
        delimiter = forced or _guess_delimiter(line)
        cells = next(csv.reader([line], delimiter=delimiter), [])
        if predicate(cells):
            return i, delimiter
    return None, None


def _split_table(text, predicate=None):
    """Text -> (header, rows, delimiter, skipped_title_lines). Handles
    Excel's 'sep=;' line, title lines above the header, and sniffs
    , ; tab | from the header line."""
    lines = text.splitlines()
    forced = None
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].strip().lower().startswith("sep="):
        forced = lines[0].strip()[4:5] or None
        lines.pop(0)
    if not lines:
        return [], [], ",", 0
    index, delimiter = _locate_header(lines, forced, predicate)
    if index is None or delimiter is None:
        index = 0
        delimiter = forced or _guess_delimiter(lines[0])
    reader = csv.reader(io.StringIO("\n".join(lines[index:])),
                        delimiter=delimiter)
    table = [row for row in reader]
    header = table[0] if table else []
    rows = table[1:]
    return header, rows, delimiter, index


def first_line(path, max_bytes=4096):
    """The first non-blank line of a text file, decoded the way a report
    would be -- for error messages that need to show what the file says."""
    try:
        with open(path, "rb") as handle:
            text = _decode(handle.read(max_bytes))
    except OSError:
        return ""
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:300]
    return ""


def sniff_file(path, max_bytes=65536, predicate=None):
    """True when `path` is a traffic-flow report (or whatever `predicate`
    recognises) rather than a point cloud. Reads only the head of the
    file."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(max_bytes)
    except OSError:
        return False
    lines = _decode(head).splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    forced = None
    if lines and lines[0].strip().lower().startswith("sep="):
        forced = lines[0].strip()[4:5] or None
        lines.pop(0)
    # Drop the last line: the read may have cut it in half.
    if len(head) == max_bytes and len(lines) > 1:
        lines = lines[:-1]
    return _locate_header(lines, forced, predicate)[0] is not None


# ── Value parsing ───────────────────────────────────────────────────────

_NUM_RE = re.compile(r"^[+-]?(\d+([.,]\d*)?|[.,]\d+)([eE][+-]?\d+)?$")


def _parse_number(text, delimiter):
    s = str(text or "").strip().replace(" ", "").replace(" ", "")
    if not s or s.lower() in ("nan", "null", "none", "n/a", "-", "--"):
        return None
    if "," in s and delimiter != ",":
        s = s.replace(".", "").replace(",", ".") if "." in s else s.replace(",", ".")
    if not _NUM_RE.match(s):
        return None
    try:
        value = float(s)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


# Fractional seconds are split off before matching (see _try), because
# exports routinely print "08:00:00.500" and "08:00:10" in the same column.
_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M",
    "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M",
    "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M",
    "%d-%m-%Y %H:%M:%S", "%Y%m%d %H%M%S",
)
_TIME_ONLY_FORMATS = ("%H:%M:%S", "%H:%M")
_FRACTION_RE = re.compile(r"^(.*\d{1,2}:\d{2}:\d{2})\.(\d{1,9})$")


def _clean_time_text(text):
    s = str(text or "").strip()
    # "08:15:23,123" (Finnish/Excel decimal comma) -> "08:15:23.123"
    s = re.sub(r"(\d{1,2}:\d{2}:\d{2}),(\d+)", r"\1.\2", s)
    return s


def _to_timestamp(dt):
    if dt.tzinfo is None:
        # Naive local time: only differences are ever used, so read it as
        # UTC to keep arithmetic free of DST jumps.
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class _TimeColumnParser:
    """
    Decides ONE format for a whole column, then applies it. Per-value
    guessing would read 03/04 as 3 April on one row and 4 March on the
    next; a column-level decision cannot.
    """

    def __init__(self, samples):
        samples = [_clean_time_text(s) for s in samples if str(s or "").strip()]
        self.kind = None          # 'epoch_s' | 'epoch_ms' | 'iso' | 'fmt' | 'time_only'
        self.fmt = None
        self.ambiguous = False
        if not samples:
            return
        numbers = [_parse_number(s, ";") for s in samples]
        if all(n is not None for n in numbers):
            biggest = max(abs(n) for n in numbers if n is not None)
            if biggest > 1e11:
                self.kind = "epoch_ms"
            elif biggest > 1e8:
                self.kind = "epoch_s"
            else:
                self.kind = "seconds"    # relative seconds from recording start
            return
        if all(self._iso(s) is not None for s in samples):
            self.kind = "iso"
            return
        matches = [f for f in _DATE_FORMATS
                   if all(self._try(f, s) is not None for s in samples)]
        if matches:
            self.kind, self.fmt = "fmt", matches[0]
            if any(f.startswith("%d/%m") for f in matches) and \
               any(f.startswith("%m/%d") for f in matches):
                self.ambiguous = True       # chose day-first (European)
            return
        matches = [f for f in _TIME_ONLY_FORMATS
                   if all(self._try(f, s) is not None for s in samples)]
        if matches:
            self.kind, self.fmt = "time_only", matches[0]

    @staticmethod
    def _iso(s):
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None

    @staticmethod
    def _try(fmt, s):
        fraction = 0.0
        match = _FRACTION_RE.match(s)
        if match:
            s, fraction = match.group(1), float("0." + match.group(2))
        try:
            dt = datetime.strptime(s, fmt)
        except ValueError:
            return None
        return dt.replace(microsecond=int(round(fraction * 1e6)) % 1000000)

    def parse(self, text):
        s = _clean_time_text(text)
        if not s or self.kind is None:
            return None
        if self.kind in ("epoch_ms", "epoch_s", "seconds"):
            value = _parse_number(s, ";")
            if value is None:
                return None
            return value / 1000.0 if self.kind == "epoch_ms" else value
        if self.kind == "iso":
            dt = self._iso(s)
        elif self.kind == "time_only":
            dt = self._try(self.fmt, s)
            if dt is None:
                return None
            return dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6
        else:
            dt = self._try(self.fmt, s)
        return _to_timestamp(dt) if dt is not None else None

    def describe(self):
        if self.kind == "fmt":
            return self.fmt
        return self.kind


# ── Object classes ──────────────────────────────────────────────────────

# Category -> keywords. Checked in this order, so "motorbike" is a
# motorcycle before "bike" can make it a bicycle, "heavy vehicle" a truck
# before "vehicle" makes it a car, and "linja-auto" a bus before "auto"
# makes it a car. Long keywords match as substrings (Finnish compounds:
# "henkilöauto", "kuorma-auto"); short ones only as whole words.
CATEGORY_KEYWORDS = (
    ("emergency",  ("ambulance", "police", "fire truck", "firetruck",
                    "fire engine", "emergency", "ambulanssi", "poliisi",
                    "paloauto")),
    ("tram",       ("tram", "streetcar", "light rail", "raitiovaunu",
                    "ratikka")),
    ("motorcycle", ("motorcycle", "motorbike", "moped", "motor cycle",
                    "moottoripyora", "mopo", "skootteri")),
    ("bicycle",    ("bicycle", "bike", "cyclist", "cycle", "polkupyora",
                    "pyorailija", "pyora")),
    ("pedestrian", ("pedestrian", "person", "people", "human", "walker",
                    "ped", "jalankulkija", "ihminen")),
    ("bus",        ("bus", "coach", "minibus", "linja", "bussi")),
    ("truck",      ("truck", "lorry", "hgv", "heavy", "trailer", "semi",
                    "large vehicle", "articulated", "kuorma", "rekka")),
    ("car",        ("car", "vehicle", "auto", "van", "suv", "taxi",
                    "passenger", "light", "sedan", "pickup", "small vehicle",
                    "henkiloauto", "pakettiauto", "taksi")),
)

# What the running simulation can actually spawn as background traffic.
SIM_VEHICLE_CATEGORIES = ("car", "truck", "bus")
NOT_SIMULATED = {
    "bicycle":    "the simulation has no cyclist agents",
    "motorcycle": "the simulation has no motorcycle agents",
    "tram":       "the simulation has no tram/rail agents",
    "emergency":  "emergency vehicles are dispatched with missions from "
                  "the Emergency panel, not spawned as background traffic",
    "unknown":    "the class label was not recognised (pass a type_map "
                  "to assign it)",
}


def classify(raw_label, type_map=None):
    raw = str(raw_label or "").strip()
    if type_map:
        for key, value in type_map.items():
            if str(key).strip().lower() == raw.lower():
                return str(value).strip().lower()
    folded = _fold(raw).lower()
    tokens = set(re.findall(r"[a-z]+", folded))
    spaced = " ".join(re.findall(r"[a-z]+", folded))
    for category, keywords in CATEGORY_KEYWORDS:
        for kw in keywords:
            if len(kw) <= 4 and " " not in kw:
                if kw in tokens or (kw + "s") in tokens:
                    return category
            elif kw in spaced:
                return category
    return "unknown"


# ── Statistics helpers ──────────────────────────────────────────────────

def _percentile(sorted_values, p):
    if not sorted_values:
        return None
    k = (len(sorted_values) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return sorted_values[int(k)]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def _r(value, digits=2):
    return None if value is None else round(float(value), digits)


def speed_stats(speeds_kmh):
    values = sorted(v for v in speeds_kmh if v is not None and v >= 0)
    if not values:
        return {"n": 0}
    moving = [v for v in values if v >= MOVING_SPEED_KMH]
    return {
        "n":    len(values),
        "mean": _r(sum(values) / len(values)),
        "p15":  _r(_percentile(values, 0.15)),
        "p50":  _r(_percentile(values, 0.50)),
        "p85":  _r(_percentile(values, 0.85)),
        "max":  _r(values[-1]),
        # Space-mean speed (harmonic mean of spot speeds of moving
        # objects) is the speed that belongs in q = k * v; the arithmetic
        # mean over-weights fast vehicles.
        "space_mean": _r(len(moving) / sum(1.0 / v for v in moving))
                      if moving else None,
        "stopped_share": _r((len(values) - len(moving)) / len(values), 3),
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return _r(sum(values) / len(values)) if values else None


# Below this a spot speed is "stopped" -- queued at a signal, waiting to
# cross -- and excluded from the space-mean speed.
MOVING_SPEED_KMH = 2.0

# Flows from a window shorter than this are reported but flagged: a minute
# of counts says little about an hourly rate.
MIN_RELIABLE_WINDOW_S = 600.0


# ── Parsing a report ────────────────────────────────────────────────────

def parse_report(raw_bytes, filename="report.csv", type_map=None):
    """
    Bytes -> (records, info). Raises TrafficFlowError for a file that is not
    a traffic-flow report or has nothing in it; individual bad rows are
    skipped and counted, never fatal.
    """
    if not raw_bytes:
        raise TrafficFlowError("empty_file", f"{filename} is empty (0 bytes).")
    text = _decode(raw_bytes)
    header, rows, delimiter, title_lines = _split_table(text)
    if not header:
        raise TrafficFlowError("empty_file", f"{filename} has no header line.")

    mapping = map_columns(header)
    if not is_traffic_flow_header(header):
        raise TrafficFlowError(
            "not_traffic_flow",
            f"{filename} does not look like a LiDAR traffic-flow report: "
            f"it needs an object-type column plus at least two of entry "
            f"time, exit time, zone, lane, speed, presence time or object "
            f"ID.",
            {"header": header, "recognised": sorted(mapping)})

    recognised = {f: header[i] for f, (i, _u) in mapping.items()}
    ignored = [h for i, h in enumerate(header)
               if i not in {idx for idx, _u in mapping.values()}]
    data_rows = [r for r in rows if any(str(c).strip() for c in r)]
    if not data_rows:
        raise TrafficFlowError(
            "no_rows",
            f"{filename} is a LiDAR traffic-flow report, but it contains no "
            f"detections -- only the header line. The export filter (time "
            f"range, zone or lane selection) matched nothing. Export again "
            f"with a time window in which the sensor saw traffic.",
            {"recognised_columns": recognised, "rows": 0})

    notes = []
    if title_lines:
        notes.append(f"Skipped {title_lines} title line(s) above the header.")

    def unit_factor(field, table, default_unit):
        unit = mapping.get(field, (None, None))[1]
        if unit is None:
            return table[default_unit], default_unit, False
        key = unit.strip().lower().replace(" ", "")
        for name, factor in table.items():
            if key == name.replace(" ", ""):
                return factor, name, True
        notes.append(f"Unrecognised unit '{unit}' on {recognised[field]!r}; "
                     f"read as {default_unit}.")
        return table[default_unit], default_unit, False

    speed_f, speed_unit, speed_stated = unit_factor("speed", _SPEED_UNITS, "km/h")
    length_f, _lu, _ = unit_factor("length", _LENGTH_UNITS, "m")
    width_f, _wu, _ = unit_factor("width", _LENGTH_UNITS, "m")
    height_f, _hu, _ = unit_factor("height", _LENGTH_UNITS, "m")
    presence_f, _pu, _ = unit_factor("presence", _DURATION_UNITS, "s")
    if "speed" in mapping and not speed_stated:
        notes.append("Speed column has no unit; read as km/h.")

    def cell(row, field):
        entry = mapping.get(field)
        if entry is None or entry[0] >= len(row):
            return ""
        return str(row[entry[0]]).strip()

    def column_parser(field):
        if field not in mapping:
            return None
        samples = [cell(r, field) for r in data_rows[:2000]]
        parser = _TimeColumnParser(samples)
        if parser.kind is None and any(samples):
            notes.append(f"Could not read the time format of "
                         f"{recognised[field]!r} (e.g. {next(s for s in samples if s)!r}); "
                         f"flow rates are unavailable.")
            return None
        if parser.ambiguous:
            notes.append(f"{recognised[field]!r} could be day/month or "
                         f"month/day; read as day/month (European).")
        return parser

    entry_p = column_parser("entry_time")
    exit_p = column_parser("exit_time")

    records, skipped = [], {}
    examples = []
    seen = set()
    duplicates = 0

    def skip(reason, line):
        skipped[reason] = skipped.get(reason, 0) + 1
        if len(examples) < 8:
            examples.append({"line": line, "reason": reason})

    for offset, row in enumerate(rows):
        line = offset + 2 + title_lines
        if not any(str(c).strip() for c in row):
            continue
        raw_type = cell(row, "object_type")
        if not raw_type:
            skip("missing object type", line)
            continue
        entry = entry_p.parse(cell(row, "entry_time")) if entry_p else None
        exit_ = exit_p.parse(cell(row, "exit_time")) if exit_p else None
        if entry_p and cell(row, "entry_time") and entry is None:
            skip("unreadable entry time", line)
            continue
        if exit_ is not None and entry is not None and exit_ < entry:
            if entry_p is not None and entry_p.kind == "time_only" \
                    and entry - exit_ > 43200:
                exit_ += 86400.0                 # passed midnight
            else:
                skip("exit time before entry time", line)
                continue
        speed = _parse_number(cell(row, "speed"), delimiter)
        speed = speed * speed_f if speed is not None else None
        if speed is not None and (speed < 0 or speed > 250):
            skip("speed out of range (0-250 km/h)", line)
            continue
        presence = _parse_number(cell(row, "presence"), delimiter)
        presence = presence * presence_f if presence is not None else None
        if presence is None and entry is not None and exit_ is not None:
            presence = exit_ - entry
        if presence is not None and presence < 0:
            skip("negative presence time", line)
            continue

        def dim(field, factor):
            v = _parse_number(cell(row, field), delimiter)
            return v * factor if v is not None and v > 0 else None

        record = {
            "line":      line,
            "zone":      cell(row, "zone") or "(all)",
            "lane":      cell(row, "lane") or None,
            "direction": cell(row, "direction") or None,
            "raw_type":  raw_type,
            "category":  classify(raw_type, type_map),
            "object_id": cell(row, "object_id") or None,
            "lidar_id":  cell(row, "lidar_id") or None,
            "entry":     entry,
            "exit":      exit_,
            "speed_kmh": speed,
            "presence_s": presence,
            "length_m":  dim("length", length_f),
            "width_m":   dim("width", width_f),
            "height_m":  dim("height", height_f),
        }
        # Overlapping exports repeat rows; the same object entering the same
        # zone at the same moment is one detection.
        if record["object_id"] is not None:
            key = (record["lidar_id"], record["object_id"], record["zone"],
                   record["lane"], entry)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
        records.append(record)

    if duplicates:
        notes.append(f"{duplicates} duplicate rows (same sensor, object, "
                     f"zone and entry time) were counted once.")
    if not records:
        raise TrafficFlowError(
            "no_valid_rows",
            f"{filename} has {len(data_rows)} rows but none could be read.",
            {"skipped": skipped, "examples": examples,
             "recognised_columns": recognised})

    info = {
        "filename": filename,
        "delimiter": {"\t": "tab"}.get(delimiter, delimiter),
        "recognised_columns": recognised,
        "ignored_columns": ignored,
        "time_format": {"entry": entry_p.describe() if entry_p else None,
                        "exit": exit_p.describe() if exit_p else None},
        "speed_unit": speed_unit if "speed" in mapping else None,
        "rows_total": len(data_rows),
        "rows_used": len(records),
        "rows_skipped": skipped,
        "skipped_examples": examples,
        "duplicates": duplicates,
        "notes": notes,
    }
    return records, info


# ── Measuring ───────────────────────────────────────────────────────────

def _bin_size(duration_s):
    for size in (60, 300, 900, 3600, 21600, 86400):
        if duration_s / size <= 96:
            return size
    return 86400


def summarize(records):
    """Aggregate measurements. Everything here is what the file says, no
    modelling."""
    entries = [r["entry"] for r in records if r["entry"] is not None]
    ends = [r["exit"] if r["exit"] is not None else r["entry"]
            for r in records if r["entry"] is not None]
    window = None
    if entries:
        start, end = min(entries), max(ends)
        duration = max(0.0, end - start)
        window = {
            "start": start, "end": end, "duration_s": _r(duration, 1),
            "start_label": _label(start), "end_label": _label(end),
            "reliable_for_rates": duration >= MIN_RELIABLE_WINDOW_S,
        }
    hours = (window["duration_s"] / 3600.0
             if window and window["duration_s"] > 0 else None)

    def group_stats(group):
        out = {
            "count": len(group),
            "flow_per_hour": _r(len(group) / hours, 1) if hours else None,
            "speed_kmh": speed_stats([r["speed_kmh"] for r in group]),
            "presence_s": {
                "mean": _mean([r["presence_s"] for r in group]),
                "total": _r(sum(r["presence_s"] for r in group
                                if r["presence_s"] is not None), 1),
            },
            "size_m": {"length": _mean([r["length_m"] for r in group]),
                       "width":  _mean([r["width_m"] for r in group]),
                       "height": _mean([r["height_m"] for r in group])},
        }
        return out

    total = len(records)
    categories = {}
    for cat in sorted({r["category"] for r in records}):
        group = [r for r in records if r["category"] == cat]
        stats = group_stats(group)
        stats["share"] = _r(len(group) / total, 4)
        stats["raw_labels"] = sorted({r["raw_type"] for r in group})[:12]
        stats["simulated"] = (cat in SIM_VEHICLE_CATEGORIES
                              or cat == "pedestrian")
        if not stats["simulated"]:
            stats["not_simulated_reason"] = NOT_SIMULATED.get(cat)
        categories[cat] = stats

    zones = {}
    for zone in sorted({r["zone"] for r in records}):
        group = [r for r in records if r["zone"] == zone]
        z = group_stats(group)
        z["by_category"] = {}
        for r in group:
            z["by_category"][r["category"]] = z["by_category"].get(r["category"], 0) + 1
        lanes = sorted({r["lane"] for r in group if r["lane"] is not None})
        z["lanes"] = lanes
        z["directions"] = sorted({r["direction"] for r in group
                                  if r["direction"] is not None})
        # Little's law: mean number of objects simultaneously in the zone.
        z["mean_occupancy"] = (_r(z["presence_s"]["total"] / window["duration_s"], 3)
                               if window and window["duration_s"] > 0 else None)
        z["by_lane"] = {}
        for lane in lanes:
            lg = [r for r in group if r["lane"] == lane]
            z["by_lane"][lane] = {
                "count": len(lg),
                "flow_per_hour": _r(len(lg) / hours, 1) if hours else None,
                "speed_kmh_mean": _mean([r["speed_kmh"] for r in lg]),
            }
        zones[zone] = z

    series = None
    if window and window["duration_s"] > 0:
        size = _bin_size(window["duration_s"])
        start = math.floor(window["start"] / size) * size
        n_bins = int(math.floor((window["end"] - start) / size)) + 1
        bins = [{"t": start + i * size, "label": _label(start + i * size),
                 "vehicles": 0, "pedestrians": 0, "other": 0}
                for i in range(n_bins)]
        for r in records:
            if r["entry"] is None:
                continue
            b = bins[min(n_bins - 1, int((r["entry"] - start) // size))]
            if r["category"] in SIM_VEHICLE_CATEGORIES:
                b["vehicles"] += 1
            elif r["category"] == "pedestrian":
                b["pedestrians"] += 1
            else:
                b["other"] += 1
        peak = max(bins, key=lambda b: b["vehicles"])
        series = {"bin_s": size, "bins": bins,
                  "peak": {"label": peak["label"],
                           "vehicles_per_hour": _r(peak["vehicles"] * 3600.0 / size, 1)}}

    sensors = sorted({r["lidar_id"] for r in records if r["lidar_id"]})
    return {"detections": total, "window": window, "categories": categories,
            "zones": zones, "time_series": series, "sensors": sensors}


def _label(ts):
    if ts is None:
        return None
    if ts < 1e8:          # time-of-day or relative seconds
        h, rem = divmod(int(ts), 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h < 48 else f"+{int(ts)} s"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ── Calibrating ─────────────────────────────────────────────────────────

# Hard ceiling on a derived pedestrian target, so a crosswalk-only export
# with a huge pedestrian:vehicle ratio cannot flood the map.
MAX_PEDESTRIAN_TARGET = 300


def derive_calibration(records, summary, network_lane_km=None,
                       vehicle_capacity=None):
    """
    What the simulation should look like if this site is representative.
    Every number comes with the method that produced it, and anything that
    cannot be derived honestly is None with the reason.
    """
    notes = []
    cats = summary["categories"]
    window = summary["window"]

    # 1. Vehicle mix: traffic composition by count, over simulatable classes.
    sim_counts = {c: cats[c]["count"] for c in SIM_VEHICLE_CATEGORIES if c in cats}
    total_sim = sum(sim_counts.values())
    vehicle_mix = ({c: _r(n / total_sim, 4) for c, n in sim_counts.items()}
                   if total_sim else None)
    excluded = {c: cats[c]["count"] for c in cats
                if c not in SIM_VEHICLE_CATEGORIES and c != "pedestrian"}
    if excluded:
        notes.append("Not in the simulated mix: " + ", ".join(
            f"{n} {c} ({NOT_SIMULATED.get(c, 'not simulated')})"
            for c, n in sorted(excluded.items())))
    if not vehicle_mix:
        notes.append("No car/truck/bus detections, so the vehicle mix and "
                     "vehicle population are left unchanged.")

    # 2. Vehicle population via the fundamental relation q = k * v, per
    # zone and per lane, then k applied to the whole network's lane length.
    vehicles = None
    density = None
    vehicles_method = None
    if not vehicle_mix:
        pass
    elif not window or not window["duration_s"]:
        notes.append("No usable entry times, so flow and density cannot be "
                     "measured; vehicle population left unchanged.")
    elif not network_lane_km:
        notes.append("Network lane length unknown; vehicle population left "
                     "unchanged.")
    else:
        hours = window["duration_s"] / 3600.0
        weighted, weight = 0.0, 0
        per_zone = {}
        for zone, z in summary["zones"].items():
            vrecs = [r for r in records if r["zone"] == zone
                     and r["category"] in SIM_VEHICLE_CATEGORIES]
            if not vrecs:
                continue
            v_s = speed_stats([r["speed_kmh"] for r in vrecs]).get("space_mean")
            if not v_s:
                continue
            n_lanes = max(1, len({r["lane"] for r in vrecs if r["lane"]}))
            q_lane = len(vrecs) / hours / n_lanes          # veh/h/lane
            k = q_lane / v_s                               # veh/km/lane
            per_zone[zone] = {"flow_per_lane_h": _r(q_lane, 1),
                              "space_mean_kmh": v_s, "lanes": n_lanes,
                              "density_veh_per_lane_km": _r(k, 3)}
            weighted += k * len(vrecs)
            weight += len(vrecs)
        if weight:
            k_net = weighted / weight
            density = {"veh_per_lane_km": _r(k_net, 3), "per_zone": per_zone}
            vehicles = max(1, int(round(k_net * network_lane_km)))
            vehicles_method = (
                f"density k = q/v = {k_net:.2f} veh/km/lane (flow per lane "
                f"over space-mean speed, count-weighted across zones) x "
                f"{network_lane_km:.2f} lane-km of network")
            notes.append("Population assumes the measured zones are "
                         "representative of the whole network; a busy "
                         "junction approach will overstate quiet side "
                         "streets. Override it if you know better.")
            if vehicle_capacity and vehicles > vehicle_capacity:
                notes.append(f"Derived {vehicles} vehicles exceeds the "
                             f"network capacity of {vehicle_capacity}; the "
                             f"simulation will clamp it.")
            if not window["reliable_for_rates"]:
                notes.append(f"The recording covers only "
                             f"{window['duration_s']:.0f} s; flow-based "
                             f"figures are indicative.")
        else:
            notes.append("No vehicle speeds in the file, so density cannot "
                         "be derived; vehicle population left unchanged.")

    # 3. Pedestrians: the ratio of simultaneous presence (Little's law),
    # because a pedestrian takes far longer to cross a zone than a car.
    pedestrians = None
    pedestrians_method = None
    if "pedestrian" not in cats:
        notes.append("No pedestrian detections in the file (the zones may "
                     "not cover sidewalks), so the pedestrian population is "
                     "left unchanged.")
    elif vehicles is None:
        notes.append("Pedestrian target is derived relative to the vehicle "
                     "target, which is not available.")
    else:
        ped_time = cats["pedestrian"]["presence_s"]["total"] or 0.0
        veh_time = sum(cats[c]["presence_s"]["total"] or 0.0
                       for c in SIM_VEHICLE_CATEGORIES if c in cats)
        if ped_time > 0 and veh_time > 0:
            ratio = ped_time / veh_time
            pedestrians = min(MAX_PEDESTRIAN_TARGET,
                              int(round(ratio * vehicles)))
            pedestrians_method = (
                f"pedestrian:vehicle presence ratio {ratio:.2f} (sum of "
                f"presence times, i.e. mean simultaneous count by Little's "
                f"law) x vehicle target")
        else:
            notes.append("No presence times, so the pedestrian ratio cannot "
                         "be derived; pedestrian population left unchanged.")

    return {
        "vehicle_mix": vehicle_mix,
        "vehicle_mix_method": "share of car/truck/bus detections by count",
        "vehicles": vehicles,
        "vehicles_method": vehicles_method,
        "density": density,
        "pedestrians": pedestrians,
        "pedestrians_method": pedestrians_method,
        "network_lane_km": _r(network_lane_km, 3) if network_lane_km else None,
        "vehicle_capacity": vehicle_capacity,
        "notes": notes,
    }


# ── Comparing ───────────────────────────────────────────────────────────

def compare(summary, snapshot):
    """
    Measured vs. simulated. `snapshot` is SimulationEngine.traffic_snapshot().
    Speeds are instantaneous simulated speeds against measured zone spot
    speeds -- similar quantities, not identical ones, and labelled so.
    """
    cats = summary["categories"]
    sim_types = snapshot.get("vehicles_by_type", {})
    meas_total = sum(cats[c]["count"] for c in SIM_VEHICLE_CATEGORIES if c in cats)
    sim_total = sum(sim_types.get(c, {}).get("count", 0)
                    for c in SIM_VEHICLE_CATEGORIES)
    rows = []
    for c in SIM_VEHICLE_CATEGORIES:
        m = cats.get(c)
        s = sim_types.get(c, {})
        m_share = (m["count"] / meas_total) if (m and meas_total) else 0.0
        s_share = (s.get("count", 0) / sim_total) if sim_total else 0.0
        rows.append({
            "category": c,
            "measured_share": _r(m_share, 4),
            "simulated_share": _r(s_share, 4),
            "share_diff": _r(s_share - m_share, 4),
            "measured_speed_kmh": (m or {}).get("speed_kmh", {"n": 0}),
            "simulated_speed_kmh": s.get("speed_kmh", {"n": 0}),
        })
    measured_ped = cats.get("pedestrian", {}).get("count", 0)
    mix_error = (_r(0.5 * sum(abs(r["share_diff"]) for r in rows), 4)
                 if meas_total and sim_total else None)
    return {
        "vehicle_mix": rows,
        # Total variation distance: 0 = identical mix, 1 = disjoint.
        "mix_distance": mix_error,
        "simulated_vehicles": sim_total,
        "simulated_pedestrians": snapshot.get("pedestrians", 0),
        "measured_pedestrian_detections": measured_ped,
        "simulation_mix_active": snapshot.get("vehicle_mix"),
        "speed_note": ("Measured speeds are spot speeds inside the LiDAR "
                       "zones; simulated speeds are instantaneous speeds "
                       "across the whole network. Compare shapes, not "
                       "decimals."),
    }


# ── Import store ────────────────────────────────────────────────────────

class TrafficFlowImport:
    kind = "traffic_flow"

    @property
    def detections(self):
        return self.summary["detections"]

    def __init__(self, filename, source_path, records, info, summary):
        self.import_id = "tf_" + uuid.uuid4().hex[:12]
        self.filename = filename
        self.source_path = source_path
        self.created = time.time()
        self.records = records
        self.info = info
        self.summary = summary
        self.calibration: dict | None = None
        self.applied: dict | None = None
        self.type_map: dict = {}

    def to_dict(self):
        return {
            "kind": "traffic_flow",
            "import_id": self.import_id,
            "filename": self.filename,
            "created": self.created,
            "parse": self.info,
            "summary": self.summary,
            "calibration": self.calibration,
            "applied": self.applied,
        }


class TrafficFlowService:
    """In-memory store of imported reports, newest last, bounded."""

    def __init__(self, max_records=20):
        self.max_records = max_records
        self._records = {}

    def import_bytes(self, raw, filename, source_path=None, type_map=None,
                     network_lane_km=None, vehicle_capacity=None):
        """Per-object reports and aggregated bin reports both land here;
        the header decides which parser runs."""
        from .traffic_bins import build_bins_import, is_traffic_bins_header
        header, _rows, _d, _t = _split_table(
            "\n".join(_decode(raw[:65536]).splitlines()[:HEADER_SEARCH_LINES + 2]),
            predicate=is_traffic_bins_header)
        if header and is_traffic_bins_header(header):
            rec = build_bins_import(
                "tb_" + uuid.uuid4().hex[:12], raw, filename,
                source_path=source_path, network_lane_km=network_lane_km,
                vehicle_capacity=vehicle_capacity)
            self._records[rec.import_id] = rec
            while len(self._records) > self.max_records:
                self._records.pop(next(iter(self._records)))
            return rec
        records, info = parse_report(raw, filename=filename, type_map=type_map)
        summary = summarize(records)
        rec = TrafficFlowImport(filename, source_path, records, info, summary)
        rec.calibration = derive_calibration(
            records, summary, network_lane_km=network_lane_km,
            vehicle_capacity=vehicle_capacity)
        rec.type_map = dict(type_map or {})
        self._records[rec.import_id] = rec
        while len(self._records) > self.max_records:
            self._records.pop(next(iter(self._records)))
        return rec

    def import_file(self, path, filename=None, **kwargs):
        with open(path, "rb") as handle:
            raw = handle.read()
        return self.import_bytes(raw, filename or os.path.basename(path),
                                 source_path=str(path), **kwargs)

    def get(self, import_id):
        return self._records.get(import_id)

    def require(self, import_id):
        rec = self.get(import_id)
        if rec is None:
            raise TrafficFlowError("unknown_import",
                                   f"No traffic-flow import {import_id!r}.",
                                   {"import_id": import_id})
        return rec

    def records(self):
        return list(reversed(list(self._records.values())))
