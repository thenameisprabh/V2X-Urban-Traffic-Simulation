#!/usr/bin/env python
"""
Import a real LiDAR scan from the command line.

    python tools/import_lidar.py path/to/data.pcd

Runs the same workflow the API runs -- validate, load, pipeline, candidate
map, structural validation -- and prints the measured statistics. It does
not touch the simulation or its map. Promoting a candidate is a separate,
explicit step (`--apply`, which goes through the server and is refused for
the same stated reasons the API refuses it).

SUPPORTED FORMATS
    .pcd   PCL point cloud, ascii and binary data modes
    .ply   Stanford polygon, ascii and binary (either endianness)
    .xyz   whitespace-separated text, 3+ columns
    .txt   same as .xyz
    .pts   same as .xyz
    .csv   comma-separated, with or without a header

    Refused, with a reason rather than a guess: .las, .laz, .e57, .bin,
    and PCD's binary_compressed mode. Convert to .ply or .pcd first --
    `pdal translate in.las out.ply` or CloudCompare both do this.

EXAMPLES

    # Process locally and print statistics
    python tools/import_lidar.py scans/site.pcd

    # Write the candidate map out for inspection
    python tools/import_lidar.py scans/site.pcd --out candidate.json

    # Tune the pipeline (any PipelineConfig setting)
    python tools/import_lidar.py scans/site.pcd --set voxel_size=0.10 \\
                                                --set ground_method=ransac

    # Upload to a running server instead, then preview the candidate
    python tools/import_lidar.py scans/site.pcd --server http://localhost:8000
    python tools/import_lidar.py --server http://localhost:8000 \\
                                 --preview <import_id>

    # Generate a sample scan from the authoritative map, to try the
    # workflow without a real file to hand
    python tools/import_lidar.py --make-sample sample.pcd

Exit status is 0 when the scan was processed, 2 when the file was rejected
by validation, and 1 for anything else.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _fmt(value):
    if value is None:
        return "—"          # never 0: a figure not measured is not a zero
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def print_stats(stats, validation=None, notes=()):
    """The statistics the workflow is required to report, one per line."""
    box = stats.get("bounding_box", {})
    size = box.get("size_m") or []
    rows = [
        ("FILE", None),
        ("  name",                stats.get("file", {}).get("name")),
        ("  size",                f"{stats.get('file', {}).get('size_bytes', 0) / 1024:,.1f} KiB"),
        ("POINT CLOUD", None),
        ("  points",              stats.get("point_count")),
        ("  after preprocessing", stats.get("points_after_preprocessing")),
        ("  bounding box min",    box.get("min")),
        ("  bounding box max",    box.get("max")),
        ("  extent (m)",          [round(v, 1) for v in size] if size else None),
        ("  intensity channel",   stats.get("has_intensity")),
        ("GROUND", None),
        ("  ground points",       stats.get("ground_points")),
        ("  non-ground points",   stats.get("non_ground_points")),
        ("  ground fraction",     stats.get("ground_fraction")),
        ("ROAD SURFACE", None),
        ("  road regions",        stats.get("road_regions")),
        ("  carriageway area m2", stats.get("carriageway_area_m2")),
        ("  footway area m2",     stats.get("footway_area_m2")),
        ("  markings",            stats.get("markings")),
        ("OBJECTS", None),
        ("  detected",            stats.get("objects")),
        ("  by class",            stats.get("objects_by_class") or None),
        ("ROAD GRAPH", None),
        ("  nodes",               stats.get("graph_nodes")),
        ("  edges",               stats.get("graph_edges")),
        ("  connected",           stats.get("graph_connected")),
        ("CANDIDATE MAP", None),
        ("  road segments",       stats.get("road_segments")),
        ("  lanes",               stats.get("lanes")),
        ("  intersections",       stats.get("intersections")),
        ("  structurally valid",  stats.get("structurally_valid")),
        ("  usable for simulation", stats.get("usable_for_simulation")),
        ("TIMING", None),
        ("  pipeline s",          stats.get("pipeline_elapsed_s")),
        ("  total s",             stats.get("total_elapsed_s")),
    ]
    for label, value in rows:
        if value is None and not label.startswith("  "):
            print(f"\n{label}")
        else:
            print(f"{label:<26} {_fmt(value)}")

    if validation:
        problems = validation.get("problems") or []
        warnings = validation.get("warnings") or []
        print("\nVALIDATION")
        print(f"{'  valid':<26} {_fmt(validation.get('valid'))}")
        print(f"{'  components':<26} {_fmt(validation.get('components'))}")
        for problem in problems:
            print(f"  PROBLEM  {problem}")
        for warning in warnings:
            print(f"  warning  {warning}")
        if not validation.get("usable_for_simulation"):
            print(f"  NOT USABLE FOR SIMULATION: "
                  f"{validation.get('usable_reason')}")

    if notes:
        print("\nWHAT THIS SCAN COULD NOT DETERMINE")
        for note in notes:
            print(f"  - {note}")


def parse_overrides(pairs):
    """`--set key=value` into a typed PipelineConfig override dict."""
    from src.lidar import PipelineConfig
    config = {}
    for pair in pairs or ():
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, _, raw = pair.partition("=")
        key = key.strip()
        if key not in PipelineConfig.__slots__:
            raise SystemExit(
                f"unknown pipeline setting {key!r}.\nKnown settings: "
                f"{', '.join(sorted(PipelineConfig.__slots__))}")
        raw = raw.strip()
        if raw.lower() in ("true", "false"):
            config[key] = raw.lower() == "true"
        else:
            try:
                config[key] = float(raw) if "." in raw else int(raw)
            except ValueError:
                config[key] = raw
    return config


def make_sample(path, seed=7, density=1.5):
    """
    Write a sample .pcd generated from the authoritative map, so the import
    workflow can be exercised without a real scan to hand.

    It is SYNTHETIC and says so in its own metadata: no occlusion, no range
    falloff, no scan pattern. Detection figures from it are an upper bound,
    never a measurement of real-world performance.
    """
    from src.lidar import write_pcd
    from src.lidar.synthetic import generate_from_map
    from src.road_network import RoadNetwork

    network = RoadNetwork()
    network.load_from_json("data/maps/keskustori.json")
    cloud, _truth = generate_from_map(network, seed=seed,
                                      ground_density=density)
    write_pcd(cloud, path)
    print(f"Wrote {path}: {len(cloud):,} points, "
          f"{os.path.getsize(path) / (1024 * 1024):.1f} MiB")
    print("SYNTHETIC scan generated from the authoritative map — an upper "
          "bound on detection performance, not a real-world measurement.")
    return path


def post(url, payload=None, raw=None, content_type="application/json"):
    """One HTTP call, with the server's own error body preserved."""
    data = raw if raw is not None else json.dumps(payload or {}).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        body = error.read().decode()
        try:
            return error.code, json.loads(body)
        except ValueError:
            return error.code, {"message": body}


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        body = error.read().decode()
        try:
            return error.code, json.loads(body)
        except ValueError:
            return error.code, {"message": body}


def run_local(args):
    from src.lidar import ImportValidationError, LidarImportService

    service = LidarImportService(storage_dir=os.path.dirname(
        os.path.abspath(args.out)) if args.out else None)
    try:
        record = service.import_file(args.path,
                                     config=parse_overrides(args.set))
    except ImportValidationError as error:
        print(f"REJECTED [{error.code}] {error.message}", file=sys.stderr)
        if error.detail:
            print(json.dumps(error.detail, indent=2), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(record.to_dict(include_candidate=args.out is None),
                         indent=2))
    else:
        print(f"Imported {record.filename}  (import_id {record.import_id})\n")
        print_stats(record.stats, record.candidate_validation, record.notes)

    if args.out:
        written = service.write_candidate(record.import_id, args.out)
        print(f"\nCandidate map written to {written}")
        print("This is a CANDIDATE. data/maps/keskustori.json is unchanged.")
    return 0


def run_server(args):
    base = args.server.rstrip("/")

    if args.preview:
        status, body = get(f"{base}/api/lidar/imports/{args.preview}/preview")
        print(json.dumps(body, indent=2) if args.json else
              _preview_text(body))
        return 0 if status == 200 else 1

    if args.apply:
        status, body = post(f"{base}/api/lidar/imports/{args.apply}/apply",
                            {"confirm": True})
        print(json.dumps(body, indent=2))
        if body.get("applied"):
            return 0
        print(f"\nNOT APPLIED: {body.get('message')}", file=sys.stderr)
        return 2

    with open(args.path, "rb") as handle:
        raw = handle.read()
    name = os.path.basename(args.path)
    query = "&".join([f"filename={name}"] +
                     [f"{k}={v}" for k, v in
                      parse_overrides(args.set).items()])
    status, body = post(f"{base}/api/lidar/upload?{query}", raw=raw,
                        content_type="application/octet-stream")
    if status != 200:
        print(f"REJECTED [{body.get('code')}] {body.get('message')}",
              file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(body, indent=2))
    else:
        print(f"Imported {body['filename']}  "
              f"(import_id {body['import_id']})\n")
        print_stats(body["stats"], body.get("validation"),
                    body.get("notes", []))
        print(f"\n{body['next_step']}")
    return 0


def _preview_text(body):
    if not body.get("available", True):
        return f"No candidate to preview: {body.get('reason')}"
    lines = [f"Candidate preview: {body.get('name')}",
             f"  roads          {len(body.get('roads', []))}",
             f"  intersections  {len(body.get('intersections', []))}",
             f"  bounds         {body.get('bounds')}",
             f"  candidate only {body.get('is_candidate_only')}"]
    for missing in body.get("not_derived") or []:
        lines.append(f"  not derived    {missing}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="import_lidar",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?",
                        help="point-cloud file to import")
    parser.add_argument("--server", metavar="URL",
                        help="upload to a running server instead of "
                             "processing locally")
    parser.add_argument("--preview", metavar="IMPORT_ID",
                        help="fetch a candidate preview (needs --server)")
    parser.add_argument("--apply", metavar="IMPORT_ID",
                        help="request promotion of a candidate "
                             "(needs --server; refused unless every gate "
                             "passes)")
    parser.add_argument("--out", metavar="PATH",
                        help="write the candidate map to this file")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="pipeline setting override; repeatable")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable output")
    parser.add_argument("--make-sample", metavar="PATH",
                        help="generate a synthetic sample scan and exit")
    parser.add_argument("--formats", action="store_true",
                        help="list supported formats and exit")
    args = parser.parse_args(argv)

    if args.formats:
        from src.lidar import supported_formats
        formats = supported_formats()
        print("Supported: " + ", ".join(formats["supported"]))
        print("\nRefused, with reason:")
        for ext, reason in formats["unsupported"].items():
            print(f"  {ext:<6} {reason}")
        print()
        for note in formats["notes"]:
            print(f"  - {note}")
        return 0

    if args.make_sample:
        make_sample(args.make_sample)
        return 0

    if args.server and (args.preview or args.apply):
        return run_server(args)

    if not args.path:
        parser.error("a point-cloud file is required "
                     "(or --make-sample / --formats / --preview / --apply)")

    return run_server(args) if args.server else run_local(args)


if __name__ == "__main__":
    sys.exit(main())
