"""
Point-cloud file readers.

Written directly against the file-format specifications using numpy alone.
Nothing here depends on open3d, laspy, plyfile or PDAL — none of which is
installed in this environment, and all of which would make the ingestion
step unreproducible for anyone reading the thesis without the same wheels
available. The formats supported are the ones whose specs are small enough
to implement correctly and verify:

    .pcd   PCL point cloud, `ascii` and `binary` data modes
    .ply   Stanford polygon, `ascii` and `binary_little_endian` (and big)
    .xyz   whitespace-separated text, 3+ columns
    .csv   comma-separated text with or without a header

Compressed `binary_compressed` PCD and LAS/LAZ are **not** supported, and
raise a clear error rather than guessing. LAS in particular carries a
scaled-integer coordinate encoding and 11 point-record formats; a partial
implementation that silently mis-scales coordinates would be worse than no
implementation, because the downstream metrics would look fine.
"""

import os
import re
import struct

import numpy as np

from .point_cloud import PointCloud


class PointCloudFormatError(ValueError):
    """Raised when a file cannot be read as a point cloud."""


# ── PCD ─────────────────────────────────────────────────────────────────

_PCD_TYPE_MAP = {
    ("I", 1): "i1", ("I", 2): "i2", ("I", 4): "i4", ("I", 8): "i8",
    ("U", 1): "u1", ("U", 2): "u2", ("U", 4): "u4", ("U", 8): "u8",
    ("F", 4): "f4", ("F", 8): "f8",
}


def _parse_pcd_header(handle):
    """Read a PCD header, returning (fields, size, type, count, points, data)."""
    header = {}
    while True:
        raw = handle.readline()
        if not raw:
            raise PointCloudFormatError("PCD file ended inside its header")
        line = raw.decode("ascii", errors="replace").strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition(" ")
        key = key.upper()
        header[key] = value.strip()
        if key == "DATA":
            break
    return header


def read_pcd(path):
    """Read a PCL .pcd file (ascii or binary data mode)."""
    with open(path, "rb") as handle:
        header = _parse_pcd_header(handle)

        fields = header.get("FIELDS", "").split()
        if not fields:
            raise PointCloudFormatError(f"{path}: PCD header has no FIELDS")
        sizes = [int(v) for v in header.get("SIZE", "").split()]
        types = [v.upper() for v in header.get("TYPE", "").split()]
        counts = [int(v) for v in header.get("COUNT", "").split()] or [1] * len(fields)
        if not (len(fields) == len(sizes) == len(types)):
            raise PointCloudFormatError(
                f"{path}: PCD FIELDS/SIZE/TYPE lengths disagree")
        if any(c != 1 for c in counts):
            raise PointCloudFormatError(
                f"{path}: PCD per-field COUNT > 1 is not supported")

        points = int(header.get("POINTS") or
                     (int(header.get("WIDTH", 0)) * int(header.get("HEIGHT", 1))))
        data_mode = header.get("DATA", "ascii").lower()

        for axis in ("x", "y", "z"):
            if axis not in fields:
                raise PointCloudFormatError(
                    f"{path}: PCD has no '{axis}' field (fields: {fields})")

        if data_mode == "ascii":
            rows = []
            for raw in handle:
                line = raw.decode("ascii", errors="replace").strip()
                if not line or line.startswith("#"):
                    continue
                rows.append([float(v) for v in line.split()])
                if len(rows) >= points > 0:
                    break
            table = np.asarray(rows, dtype=np.float64)
        elif data_mode == "binary":
            dtype = np.dtype([
                (name, _pcd_np_type(path, t, s))
                for name, t, s in zip(fields, types, sizes)])
            buffer = handle.read(dtype.itemsize * points)
            if len(buffer) < dtype.itemsize * points:
                raise PointCloudFormatError(
                    f"{path}: PCD binary block is short "
                    f"({len(buffer)} of {dtype.itemsize * points} bytes)")
            structured = np.frombuffer(buffer, dtype=dtype, count=points)
            table = np.column_stack([structured[name].astype(np.float64)
                                     for name in fields])
        elif data_mode == "binary_compressed":
            raise PointCloudFormatError(
                f"{path}: PCD 'binary_compressed' (LZF) is not supported. "
                "Re-save as 'binary' or 'ascii'.")
        else:
            raise PointCloudFormatError(
                f"{path}: unknown PCD DATA mode {data_mode!r}")

    if table.size == 0:
        return PointCloud(np.zeros((0, 3)), source=str(path),
                          meta={"format": "pcd", "fields": fields})

    idx = {name: i for i, name in enumerate(fields)}
    xyz = table[:, [idx["x"], idx["y"], idx["z"]]]
    intensity = table[:, idx["intensity"]] if "intensity" in idx else None
    return PointCloud(xyz, intensity=intensity, source=str(path),
                      meta={"format": "pcd", "fields": fields,
                            "data_mode": data_mode})


def _pcd_np_type(path, type_char, size):
    key = (type_char, size)
    if key not in _PCD_TYPE_MAP:
        raise PointCloudFormatError(
            f"{path}: unsupported PCD field type {type_char}{size}")
    return _PCD_TYPE_MAP[key]


# ── PLY ─────────────────────────────────────────────────────────────────

_PLY_TYPE_MAP = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply(path):
    """Read a Stanford .ply file (ascii or binary, little or big endian)."""
    with open(path, "rb") as handle:
        magic = handle.readline().strip()
        if magic != b"ply":
            raise PointCloudFormatError(f"{path}: not a PLY file")

        fmt = None
        elements = []          # [(name, count, [(prop_name, type), ...])]
        while True:
            raw = handle.readline()
            if not raw:
                raise PointCloudFormatError(f"{path}: PLY header never ended")
            line = raw.decode("ascii", errors="replace").strip()
            if line.startswith("comment") or not line:
                continue
            if line.startswith("format"):
                fmt = line.split()[1]
            elif line.startswith("element"):
                _, name, count = line.split()[:3]
                elements.append((name, int(count), []))
            elif line.startswith("property"):
                parts = line.split()
                if parts[1] == "list":
                    # Face lists etc. Vertex elements never use them; a list
                    # property on the vertex element would make the record
                    # size variable, which this reader does not handle.
                    elements[-1][2].append((parts[-1], "list"))
                else:
                    elements[-1][2].append((parts[2], parts[1]))
            elif line == "end_header":
                break

        vertex = next((e for e in elements if e[0] == "vertex"), None)
        if vertex is None:
            raise PointCloudFormatError(f"{path}: PLY has no 'vertex' element")
        name, count, props = vertex
        prop_names = [p[0] for p in props]
        for axis in ("x", "y", "z"):
            if axis not in prop_names:
                raise PointCloudFormatError(
                    f"{path}: PLY vertex element has no '{axis}' property")
        if any(t == "list" for _n, t in props):
            raise PointCloudFormatError(
                f"{path}: PLY list properties on the vertex element are "
                "not supported")

        if fmt == "ascii":
            rows = []
            while len(rows) < count:
                raw = handle.readline()
                if not raw:
                    break
                line = raw.decode("ascii", errors="replace").strip()
                if not line:
                    continue
                rows.append([float(v) for v in line.split()[:len(props)]])
            table = np.asarray(rows, dtype=np.float64)
        elif fmt in ("binary_little_endian", "binary_big_endian"):
            prefix = "<" if fmt.endswith("little_endian") else ">"
            dtype = np.dtype([(n, prefix + _ply_np_type(path, t))
                              for n, t in props])
            buffer = handle.read(dtype.itemsize * count)
            if len(buffer) < dtype.itemsize * count:
                raise PointCloudFormatError(
                    f"{path}: PLY binary block is short "
                    f"({len(buffer)} of {dtype.itemsize * count} bytes)")
            structured = np.frombuffer(buffer, dtype=dtype, count=count)
            table = np.column_stack([structured[n].astype(np.float64)
                                     for n, _t in props])
        else:
            raise PointCloudFormatError(f"{path}: unknown PLY format {fmt!r}")

    if table.size == 0:
        return PointCloud(np.zeros((0, 3)), source=str(path),
                          meta={"format": "ply"})
    idx = {n: i for i, n in enumerate(prop_names)}
    xyz = table[:, [idx["x"], idx["y"], idx["z"]]]
    intensity = None
    for candidate in ("intensity", "scalar_intensity", "reflectance"):
        if candidate in idx:
            intensity = table[:, idx[candidate]]
            break
    return PointCloud(xyz, intensity=intensity, source=str(path),
                      meta={"format": "ply", "ply_format": fmt,
                            "properties": prop_names})


def _ply_np_type(path, name):
    if name not in _PLY_TYPE_MAP:
        raise PointCloudFormatError(f"{path}: unsupported PLY type {name!r}")
    return _PLY_TYPE_MAP[name]


# ── plain text ──────────────────────────────────────────────────────────

_NUMBER_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def read_text(path, delimiter=None):
    """
    Read a whitespace- or comma-separated text point cloud. The first three
    numeric columns are x, y, z; a fourth, if present, is intensity. A
    non-numeric first line is treated as a header and skipped.
    """
    rows = []
    intensity_col = None
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            parts = line.split(delimiter) if delimiter else line.split()
            parts = [p.strip() for p in parts if p.strip()]
            if len(parts) < 3:
                continue
            if not all(_NUMBER_RE.match(p) for p in parts[:3]):
                if lineno == 0 or not rows:
                    continue          # header line
                raise PointCloudFormatError(
                    f"{path}:{lineno + 1}: non-numeric coordinate {parts[:3]}")
            values = [float(p) for p in parts[:4]
                      if _NUMBER_RE.match(p)]
            rows.append(values[:4])
            if len(values) >= 4:
                intensity_col = 3
    if not rows:
        return PointCloud(np.zeros((0, 3)), source=str(path),
                          meta={"format": "text"})
    width = 4 if intensity_col is not None else 3
    table = np.asarray([r + [0.0] * (width - len(r)) for r in rows],
                       dtype=np.float64)
    xyz = table[:, :3]
    intensity = table[:, 3] if width == 4 else None
    return PointCloud(xyz, intensity=intensity, source=str(path),
                      meta={"format": "text"})


# ── dispatch ────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = (".pcd", ".ply", ".xyz", ".txt", ".csv", ".pts")

UNSUPPORTED_EXTENSIONS = {
    ".las": "LAS requires its scaled-integer coordinate decoding and 11 "
            "point-record formats; a partial reader would silently "
            "mis-scale coordinates. Convert to .ply or .pcd first.",
    ".laz": "LAZ is compressed LAS. Convert to .ply or .pcd first.",
    ".e57": "E57 is an XML+binary container; convert to .ply or .pcd first.",
    ".bin": "Raw .bin layouts (e.g. KITTI float32 xyzi) are dataset-specific; "
            "use load_kitti_bin() explicitly if that is the layout.",
}


def load_point_cloud(path):
    """
    Read any supported point-cloud file, chosen by extension.

    Raises PointCloudFormatError with an actionable message for formats
    that are recognised but deliberately unsupported, rather than guessing
    at their layout.
    """
    path = str(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in UNSUPPORTED_EXTENSIONS:
        raise PointCloudFormatError(
            f"{path}: {ext} is not supported. {UNSUPPORTED_EXTENSIONS[ext]}")
    if ext == ".pcd":
        return read_pcd(path)
    if ext == ".ply":
        return read_ply(path)
    if ext == ".csv":
        return read_text(path, delimiter=",")
    if ext in (".xyz", ".txt", ".pts"):
        return read_text(path)
    raise PointCloudFormatError(
        f"{path}: unknown extension {ext!r}; supported: "
        f"{', '.join(SUPPORTED_EXTENSIONS)}")


def load_kitti_bin(path, fields=4):
    """
    Read a KITTI-style raw binary scan: little-endian float32, `fields`
    values per point (x, y, z, reflectance). Explicit rather than
    extension-dispatched, because .bin carries no self-description and
    guessing its layout is exactly the kind of silent error this module
    avoids.
    """
    raw = np.fromfile(path, dtype="<f4")
    if raw.size % fields != 0:
        raise PointCloudFormatError(
            f"{path}: {raw.size} float32 values is not a multiple of "
            f"{fields} — wrong field count for this file?")
    table = raw.reshape(-1, fields).astype(np.float64)
    intensity = table[:, 3] if fields >= 4 else None
    return PointCloud(table[:, :3], intensity=intensity, source=str(path),
                      meta={"format": "kitti_bin", "fields": fields})


# ── writing (for fixtures and round-trip tests) ─────────────────────────

def write_pcd(cloud, path, binary=False):
    """Write a PCD file. Used by the synthetic generator and the tests."""
    fields = ["x", "y", "z"]
    columns = [cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.xyz[:, 2]]
    if cloud.intensity is not None:
        fields.append("intensity")
        columns.append(cloud.intensity)
    n = len(cloud)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        f"FIELDS {' '.join(fields)}\n"
        f"SIZE {' '.join(['4'] * len(fields))}\n"
        f"TYPE {' '.join(['F'] * len(fields))}\n"
        f"COUNT {' '.join(['1'] * len(fields))}\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        f"DATA {'binary' if binary else 'ascii'}\n")
    table = np.column_stack(columns).astype(np.float32)
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        if binary:
            handle.write(table.tobytes(order="C"))
        else:
            for row in table:
                handle.write((" ".join(f"{v:.6f}" for v in row) + "\n")
                             .encode("ascii"))
    return path


def write_ply(cloud, path, binary=False):
    """Write a PLY file. Used by the synthetic generator and the tests."""
    n = len(cloud)
    props = [("x", "float"), ("y", "float"), ("z", "float")]
    columns = [cloud.xyz[:, 0], cloud.xyz[:, 1], cloud.xyz[:, 2]]
    if cloud.intensity is not None:
        props.append(("intensity", "float"))
        columns.append(cloud.intensity)
    fmt = "binary_little_endian 1.0" if binary else "ascii 1.0"
    header = ["ply", f"format {fmt}", f"element vertex {n}"]
    header += [f"property {t} {name}" for name, t in props]
    header.append("end_header")
    table = np.column_stack(columns).astype(np.float32)
    with open(path, "wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        if binary:
            handle.write(table.astype("<f4").tobytes(order="C"))
        else:
            for row in table:
                handle.write((" ".join(f"{v:.6f}" for v in row) + "\n")
                             .encode("ascii"))
    return path
