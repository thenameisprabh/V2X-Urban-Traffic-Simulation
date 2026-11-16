"""
The user-facing LiDAR import workflow.

The pipeline in this package could already turn a point cloud into a
candidate map, but only from Python. There was no way for someone holding a
scan file to get it in, and no way to look at what came out before deciding
what to do with it. This module is that missing layer, and it is deliberately
a *workflow* rather than a single call:

    IMPORT   -> validate the file, run the pipeline, build a candidate map
    PREVIEW  -> look at the reconstructed geometry without applying anything
    VALIDATE -> structural checks, reported in full including the failures
    APPLY    -> an explicit, separately-requested promotion step

The separation is the point. `apply()` is the only method that can change
what the simulation runs on, it must be called with the record's own
`import_id`, and it refuses every candidate that is not structurally usable
— which, for a scan-derived map, is currently all of them, because a point
cloud contains no signal plans, sidewalks or spawn points. That refusal is
the honest outcome, not a placeholder: see `validate_candidate_map`'s
`usable_reason`.

Nothing here writes `data/maps/keskustori.json`. `write_candidate_map`
already raises if asked to, and `apply()` never asks.
"""

import math
import os
import re
import time
import uuid

from .loaders import (SUPPORTED_EXTENSIONS, UNSUPPORTED_EXTENSIONS,
                      PointCloudFormatError, load_point_cloud)
from .map_builder import (build_candidate_map, validate_candidate_map,
                          write_candidate_map)
from .pipeline import PipelineConfig, run_pipeline


# ── Limits ──────────────────────────────────────────────────────────────
# A scan below MIN_POINTS cannot produce a ground plane, let alone a road
# graph. Rejecting it with that reason beats running the pipeline and
# returning an environment of zeroes that looks like a processing failure.
MIN_POINTS = 100

# 512 MiB. An upload larger than this is refused before it is written to
# disk rather than after, because the failure mode otherwise is a filled
# disk on the machine running the demo. The pipeline itself has no such
# limit: a local file imported by path is only size-checked against
# MAX_FILE_BYTES to give the caller an early, clear message.
MAX_FILE_BYTES = 512 * 1024 * 1024

# Degenerate-extent guard: a cloud whose points all lie within a 1 m cube
# is a sensor artefact or a unit-scale error (millimetres read as metres),
# not a street scan.
MIN_EXTENT_M = 1.0


class ImportValidationError(ValueError):
    """
    A file that cannot be imported, with a reason a user can act on.

    `code` is stable and machine-readable; `message` is the sentence shown
    to a person; `detail` carries whatever context the check had. Every
    rejection path in this module raises this rather than a bare ValueError,
    so the API layer never has to guess at a status code or invent wording.
    """

    def __init__(self, code, message, detail=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = dict(detail or {})

    def to_dict(self):
        return {"status": "error", "code": self.code,
                "message": self.message, "detail": self.detail}


def supported_formats():
    """What can be imported, and what is refused with its stated reason."""
    return {
        "supported": list(SUPPORTED_EXTENSIONS),
        "unsupported": dict(UNSUPPORTED_EXTENSIONS),
        "notes": [
            "KITTI-style .bin scans are readable but never dispatched by "
            "extension, because .bin carries no self-description; use "
            "load_kitti_bin() explicitly with the correct field count.",
            "PCD binary_compressed is not supported; re-save as ascii or "
            "binary.",
            f"Minimum {MIN_POINTS} points; maximum "
            f"{MAX_FILE_BYTES // (1024 * 1024)} MiB per file.",
        ],
    }


def safe_upload_name(name):
    """
    Reduce a client-supplied filename to something safe to write.

    Keeps the extension, because the loader dispatches on it, and strips
    everything else down to a conservative character set. A name that
    reduces to nothing gets a generated one rather than being rejected —
    the filename is not the data.
    """
    base = os.path.basename(str(name or "")).strip()
    base = base.replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", stem)[:64].strip("._-")
    ext = re.sub(r"[^A-Za-z0-9]", "", ext)[:8].lower()
    if not stem:
        stem = "upload"
    return f"{stem}.{ext}" if ext else stem


def validate_file(path, size_bytes=None):
    """
    Check a file *before* spending a pipeline run on it.

    Raises ImportValidationError with an actionable message for: a missing
    path, a directory, an empty file, an oversized file, a recognised but
    deliberately unsupported format (with the reason that format is
    refused), and an unknown extension (listing what is supported).

    Returns a dict describing the accepted file. Passing this does not
    guarantee the contents parse — that is what `load_point_cloud` decides,
    and `import_file` reports its failure separately.
    """
    path = str(path)
    name = os.path.basename(path)

    if not os.path.exists(path):
        raise ImportValidationError(
            "not_found", f"No such file: {name}", {"path": path})
    if os.path.isdir(path):
        raise ImportValidationError(
            "not_a_file",
            f"{name} is a directory, not a point-cloud file.", {"path": path})

    size = int(size_bytes if size_bytes is not None else os.path.getsize(path))
    if size == 0:
        raise ImportValidationError(
            "empty_file", f"{name} is empty (0 bytes).", {"path": path})
    if size > MAX_FILE_BYTES:
        raise ImportValidationError(
            "too_large",
            f"{name} is {size / (1024 * 1024):.1f} MiB; the limit is "
            f"{MAX_FILE_BYTES // (1024 * 1024)} MiB.",
            {"size_bytes": size, "limit_bytes": MAX_FILE_BYTES})

    ext = os.path.splitext(name)[1].lower()
    if not ext:
        raise ImportValidationError(
            "no_extension",
            f"{name} has no file extension, and the reader dispatches on "
            f"it. Supported: {', '.join(SUPPORTED_EXTENSIONS)}.",
            {"supported": list(SUPPORTED_EXTENSIONS)})
    if ext in UNSUPPORTED_EXTENSIONS:
        raise ImportValidationError(
            "unsupported_format",
            f"{ext} files are not supported. {UNSUPPORTED_EXTENSIONS[ext]}",
            {"extension": ext, "supported": list(SUPPORTED_EXTENSIONS),
             "reason": UNSUPPORTED_EXTENSIONS[ext]})
    if ext not in SUPPORTED_EXTENSIONS:
        raise ImportValidationError(
            "unknown_format",
            f"{ext} is not a point-cloud format this project reads. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}.",
            {"extension": ext, "supported": list(SUPPORTED_EXTENSIONS)})

    return {"name": name, "path": path, "extension": ext, "size_bytes": size}


def validate_cloud(cloud):
    """
    Check a *loaded* cloud is a plausible scan before running the pipeline.

    Catches the three failures that otherwise surface as an environment full
    of zeroes: too few points, non-finite coordinates, and an extent so
    small the file is almost certainly in the wrong units.
    """
    count = len(cloud)
    if count < MIN_POINTS:
        raise ImportValidationError(
            "too_few_points",
            f"Scan contains {count} points; at least {MIN_POINTS} are "
            f"needed to segment a ground plane.",
            {"points": count, "minimum": MIN_POINTS})

    import numpy as np
    finite = np.isfinite(cloud.xyz).all(axis=1)
    finite_count = int(finite.sum())
    if finite_count < MIN_POINTS:
        raise ImportValidationError(
            "non_finite_coordinates",
            f"Only {finite_count} of {count} points have finite "
            f"coordinates; the file is corrupt or mis-parsed.",
            {"points": count, "finite": finite_count})

    lo = cloud.xyz[finite].min(axis=0)
    hi = cloud.xyz[finite].max(axis=0)
    extent = [float(hi[i] - lo[i]) for i in range(3)]
    if max(extent[0], extent[1]) < MIN_EXTENT_M:
        raise ImportValidationError(
            "degenerate_extent",
            f"Scan spans only {extent[0]:.3f} x {extent[1]:.3f} m in the "
            f"ground plane. That is not a street scan — check the file's "
            f"units (millimetres read as metres give exactly this).",
            {"extent_m": [round(v, 4) for v in extent],
             "minimum_m": MIN_EXTENT_M})

    return {
        "points": count,
        "finite_points": finite_count,
        "bounding_box": {
            "min": [round(float(v), 3) for v in lo],
            "max": [round(float(v), 3) for v in hi],
            "size_m": [round(v, 3) for v in extent],
        },
        "has_intensity": cloud.intensity is not None,
    }


class ImportRecord:
    """
    One import, from the file that produced it through to its fate.

    `status` moves IMPORTED -> PREVIEWED -> APPLIED / REJECTED and is never
    set by the pipeline itself: the pipeline reports, a human decides. The
    candidate map lives on the record, not on disk, until someone asks for
    it; `applied` stays False until `apply()` succeeds, and there is no code
    path that sets it any other way.
    """

    __slots__ = ("import_id", "filename", "source_path", "created_at",
                 "status", "stats", "candidate", "candidate_validation",
                 "build_report", "environment", "pipeline_report", "notes",
                 "applied", "applied_at", "candidate_path", "error")

    def __init__(self, import_id, filename, source_path):
        self.import_id = import_id
        self.filename = filename
        self.source_path = source_path
        self.created_at = time.time()
        self.status = "PENDING"
        self.stats = {}
        self.candidate: dict | None = None
        self.candidate_validation: dict | None = None
        self.build_report: dict | None = None
        self.environment: dict | None = None
        self.pipeline_report: dict | None = None
        self.notes = []
        self.applied = False
        self.applied_at = None
        self.candidate_path = None
        self.error = None

    def to_dict(self, include_candidate=False):
        data = {
            "import_id":   self.import_id,
            "filename":    self.filename,
            "created_at":  round(self.created_at, 3),
            "status":      self.status,
            "stats":       self.stats,
            "validation":  self.candidate_validation,
            "build":       self.build_report,
            "notes":       list(self.notes),
            "applied":     self.applied,
            "applied_at":  (round(self.applied_at, 3)
                            if self.applied_at else None),
            "candidate_path": self.candidate_path,
            "error":       self.error,
            "authoritative_map_untouched": True,
        }
        if include_candidate:
            data["candidate_map"] = self.candidate
        return data


class LidarImportService:
    """
    Holds imports for this process and is the only thing that can promote
    one.

    Records are kept in memory, newest first, bounded by `max_records`. A
    restart loses them, which is correct for a preview store: an import that
    mattered was either applied or written out with `write_candidate`.
    """

    def __init__(self, storage_dir=None, max_records=20):
        self.storage_dir = storage_dir
        self.max_records = int(max_records)
        self._records = {}
        self._order = []

    # ── IMPORT ──────────────────────────────────────────────────────────

    def import_file(self, path, config=None, original_name=None):
        """
        Validate, load, run the full pipeline, and build a candidate map.

        Returns an ImportRecord. Raises ImportValidationError for a file
        this workflow refuses — the caller turns that into a 400. Anything
        else (a genuine pipeline fault) propagates, because silently
        recording it as a bad file would misattribute the failure.
        """
        file_info = validate_file(path)
        record = ImportRecord(
            import_id=uuid.uuid4().hex[:12],
            filename=original_name or file_info["name"],
            source_path=file_info["path"])

        started = time.perf_counter()
        try:
            cloud = load_point_cloud(file_info["path"])
        except PointCloudFormatError as error:
            raise ImportValidationError(
                "unreadable_file",
                f"{record.filename} could not be read as a point cloud: "
                f"{error}",
                {"extension": file_info["extension"]}) from error
        except (ValueError, OSError) as error:
            raise ImportValidationError(
                "unreadable_file",
                f"{record.filename} could not be read as a point cloud: "
                f"{error}",
                {"extension": file_info["extension"]}) from error

        cloud_info = validate_cloud(cloud)

        config = config if isinstance(config, PipelineConfig) else \
            PipelineConfig(**(config or {}))
        result = run_pipeline(cloud, config)
        candidate, build_report = build_candidate_map(result.environment)
        validation = (validate_candidate_map(candidate) if candidate
                      else {"valid": False, "connected": False,
                            "usable_for_simulation": False,
                            "problems": ["no candidate map was produced: "
                                         "the scan yielded no road corridor"],
                            "usable_reason": "no candidate produced"})

        environment = result.environment.summary()
        record.environment = environment
        record.pipeline_report = result.report
        record.candidate = candidate
        record.build_report = build_report
        record.candidate_validation = validation
        record.notes = list(environment.get("notes", []))
        record.stats = self._stats(file_info, cloud_info, result, environment,
                                   candidate, build_report, validation,
                                   round(time.perf_counter() - started, 4))
        record.status = "IMPORTED"

        self._store(record)
        return record

    @staticmethod
    def _stats(file_info, cloud_info, result, environment, candidate,
               build_report, validation, elapsed_s):
        """
        Every figure the workflow is asked to report, each measured by the
        stage that produced it. Nothing here is derived from an assumption:
        a value the pipeline did not compute is None, never 0.
        """
        report = result.report
        graph = environment.get("road_graph") or {}
        cell_area = (environment.get("cell_size_m") or 0.0) ** 2
        ground_points = report.get("points_ground")

        return {
            "file": {
                "name":       file_info["name"],
                "extension":  file_info["extension"],
                "size_bytes": file_info["size_bytes"],
            },
            # ── point cloud ──
            "point_count":        report.get("points_in"),
            "points_after_preprocessing": report.get("points_processed"),
            "bounding_box":       cloud_info["bounding_box"],
            "has_intensity":      cloud_info["has_intensity"],
            # ── ground ──
            "ground_points":      ground_points,
            "non_ground_points":  report.get("points_non_ground"),
            "ground_fraction":    (round(ground_points / report["points_processed"], 4)
                                   if ground_points and report.get("points_processed")
                                   else None),
            # ── road surface ──
            "road_regions":       environment.get("corridors"),
            "carriageway_area_m2": environment.get("carriageway_area_m2"),
            "footway_area_m2":    environment.get("footway_area_m2"),
            "surface_cells":      environment.get("surface_cells"),
            "cell_area_m2":       round(cell_area, 4) if cell_area else None,
            "markings":           environment.get("markings"),
            # ── objects ──
            "objects":            environment.get("objects"),
            "objects_by_class":   environment.get("objects_by_class"),
            "dynamic_objects":    environment.get("dynamic_objects"),
            "static_objects":     environment.get("static_objects"),
            # ── road graph / map ──
            "graph_nodes":        graph.get("nodes"),
            "graph_edges":        graph.get("edges"),
            "graph_connected":    graph.get("connected"),
            "road_segments":      (build_report or {}).get("roads"),
            "lanes":              (build_report or {}).get("lanes"),
            "intersections":      (build_report or {}).get("intersections"),
            "candidate_built":    candidate is not None,
            "structurally_valid": validation.get("valid"),
            "usable_for_simulation": validation.get("usable_for_simulation"),
            "usable_reason":      validation.get("usable_reason"),
            # ── timing ──
            "pipeline_elapsed_s": report.get("elapsed_s"),
            "total_elapsed_s":    elapsed_s,
        }

    # ── PREVIEW ─────────────────────────────────────────────────────────

    def preview(self, import_id, max_points=400):
        """
        The reconstructed geometry, in a form a client can draw, without
        touching the simulation.

        Polylines are decimated to `max_points` per road so a preview of a
        large candidate stays a preview. The decimation is reported, because
        a drawn centreline with silently dropped vertices is a different
        shape from the one that would be applied.
        """
        record = self.require(import_id)
        if record.candidate is None:
            return {"import_id": import_id, "available": False,
                    "reason": (record.candidate_validation or {})
                    .get("usable_reason", "no candidate map was produced")}

        candidate = record.candidate
        roads = []
        decimated = 0
        for road in candidate.get("roads", []):
            geometry = road.get("geometry", [])
            step = max(1, math.ceil(len(geometry) / max_points))
            if step > 1:
                decimated += 1
                drawn = geometry[::step]
                if drawn[-1] != geometry[-1]:
                    drawn = drawn + [geometry[-1]]
            else:
                drawn = geometry
            roads.append({
                "id":        road.get("id"),
                "geometry":  drawn,
                "lanes":     len(road.get("lanes", [])),
                "width_m":   road.get("measured", {}).get("carriageway_width_m"),
                "points_drawn": len(drawn),
                "points_total": len(geometry),
            })

        record.status = "PREVIEWED" if not record.applied else record.status
        return {
            "import_id":     import_id,
            "available":     True,
            # The builder records the candidate's identity under metadata
            # (`city` / `description`), not a top-level "name", so read it
            # from where it actually is rather than showing None.
            "name":          (candidate.get("name")
                              or candidate.get("metadata", {}).get("city")
                              or record.filename),
            "bounds":        candidate.get("metadata", {}).get("bounds"),
            "roads":         roads,
            "intersections": [
                {"id": i.get("id"), "position": i.get("position"),
                 "arms": len(i.get("connections", []) or i.get("roads", []) or [])}
                for i in candidate.get("intersections", [])
            ],
            "decimated_roads": decimated,
            "not_derived":   candidate.get("metadata", {}).get("not_derived"),
            "validation":    record.candidate_validation,
            "stats":         record.stats,
            # Stated on every preview response, not only on apply: a client
            # rendering this is looking at a proposal, and the wire format
            # says so.
            "is_candidate_only": True,
            "authoritative_map_untouched": True,
        }

    # ── APPLY ───────────────────────────────────────────────────────────

    def apply(self, import_id, apply_callback=None, force=False):
        """
        Promote a candidate to the running simulation — the only method here
        that can change what the simulation runs on.

        Refuses unless the candidate is structurally valid AND
        `usable_for_simulation`. A scan-derived candidate currently fails the
        second test by construction (no signal plans, sidewalks or spawn
        points exist in a point cloud), and that refusal carries
        `usable_reason` so the caller sees *why* rather than a bare no.

        `force=True` bypasses the usability gate but never the structural
        one, and marks the record `forced`. It exists for the case where the
        missing layers have been supplied by hand and the caller is
        deliberately accepting responsibility; it is not the default, and
        nothing in this codebase calls it.

        `apply_callback(candidate)` performs the actual swap. Without one,
        this validates and reports what *would* happen and changes nothing —
        so a caller cannot accidentally apply by forgetting an argument.
        """
        record = self.require(import_id)
        validation = record.candidate_validation or {}

        if record.candidate is None:
            return self._refusal(record, "no_candidate",
                                 "This import produced no candidate map, so "
                                 "there is nothing to apply.", validation)
        if not validation.get("valid"):
            return self._refusal(
                record, "structurally_invalid",
                "The candidate map failed structural validation and will "
                "not be applied.", validation)
        if not validation.get("usable_for_simulation") and not force:
            return self._refusal(
                record, "not_usable_for_simulation",
                validation.get("usable_reason",
                               "The candidate is not usable for simulation."),
                validation)

        if apply_callback is None:
            return {
                "status":  "ok",
                "applied": False,
                "dry_run": True,
                "import_id": import_id,
                "message": ("Candidate passed every gate. No apply callback "
                            "was supplied, so nothing was changed."),
                "validation": validation,
                "authoritative_map_untouched": True,
            }

        apply_result = apply_callback(record.candidate)
        record.applied = True
        record.applied_at = time.time()
        record.status = "APPLIED"
        if force and not validation.get("usable_for_simulation"):
            record.notes.append(
                "APPLIED WITH force=True over usable_for_simulation=False: "
                + validation.get("usable_reason", ""))
        return {
            "status":    "ok",
            "applied":   True,
            "forced":    bool(force),
            "import_id": import_id,
            "result":    apply_result,
            "validation": validation,
            # Applying a candidate replaces what the *running engine* uses.
            # It does not rewrite data/maps/keskustori.json, which is still
            # on disk exactly as it was and is what the next restart loads.
            "authoritative_map_untouched": True,
        }

    @staticmethod
    def _refusal(record, code, message, validation):
        record.status = "REJECTED"
        return {
            "status":   "refused",
            "applied":  False,
            "code":     code,
            "message":  message,
            "import_id": record.import_id,
            "validation": validation,
            "authoritative_map_untouched": True,
        }

    # ── persistence / lookup ────────────────────────────────────────────

    def write_candidate(self, import_id, path=None):
        """
        Write a candidate map to disk, beside the others, never over the
        authoritative one (`write_candidate_map` raises if asked).
        """
        record = self.require(import_id)
        if record.candidate is None:
            raise ImportValidationError(
                "no_candidate",
                "This import produced no candidate map to write.",
                {"import_id": import_id})
        if path is None:
            if not self.storage_dir:
                raise ImportValidationError(
                    "no_storage_dir",
                    "No storage directory is configured for candidate maps.",
                    {"import_id": import_id})
            os.makedirs(self.storage_dir, exist_ok=True)
            path = os.path.join(self.storage_dir,
                                f"candidate_{record.import_id}.json")
        written = write_candidate_map(record.candidate, path)
        record.candidate_path = written
        return written

    def require(self, import_id):
        record = self._records.get(import_id)
        if record is None:
            raise ImportValidationError(
                "unknown_import",
                f"No import with id {import_id}. It may have expired: the "
                f"store keeps the {self.max_records} most recent.",
                {"import_id": import_id,
                 "known": list(reversed(self._order))})
        return record

    def get(self, import_id):
        return self._records.get(import_id)

    def records(self):
        """Newest first."""
        return [self._records[i] for i in reversed(self._order)]

    def latest(self):
        return self._records[self._order[-1]] if self._order else None

    def _store(self, record):
        self._records[record.import_id] = record
        self._order.append(record.import_id)
        while len(self._order) > self.max_records:
            self._records.pop(self._order.pop(0), None)
