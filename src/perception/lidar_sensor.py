"""
SIMULATED LiDAR: a tick-driven ray-cast sensor over simulation ground truth.

What this is
------------
A sensor that produces a *point cloud* each sweep by casting rays from a
mount pose against the simulation's own geometry:

  * vehicles        oriented boxes (engine footprint x an assumed height)
  * pedestrians     vertical cylinders (engine radius x an assumed height)
  * buildings       vertical prisms from static/data/static/buildings.json
  * the road        a flat ground plane at height 0

Each ray returns the nearest surface it meets (so occlusion is real: a
pedestrian behind a bus returns no points), with Gaussian range noise,
random dropout, weather-reduced reach and a modelled intensity.

What this is NOT
----------------
A physical LiDAR model. There is no beam divergence, no multi-return, no
motion distortion within a sweep (every ray of a sweep is cast at the same
simulation instant), no retro-reflection, no rain/fog back-scatter points.
Object heights are assumptions (the engine has 2D footprints only), and the
intensity channel is a stated model, not a measurement. It is labelled
"simulated LiDAR" everywhere it is reported.

What IS real is everything downstream: src/perception/detector.py sees only
the points this module emits. The ground-truth labels it also returns
(`LidarScan.truth`) exist so detection quality can be MEASURED; they are
never passed to the detector.

Frames
------
The simulation map is a planar (x, z) ground frame (z = northing). The
point cloud uses the LiDAR convention (x, y, z) with z UP, so a map point
(x, z_map) at height h becomes the cloud point (x, z_map, h). The detector
converts back once, at its output.

Determinism
-----------
Noise and dropout come from a numpy Generator owned by the sensor and
seeded from (seed, sensor_id). The engine uses Python's `random` module;
this module never touches it, so turning perception on cannot change what
the simulation does (asserted by tests/test_perception_lidar.py).
"""

import json
import math
import os
import time
import zlib
from pathlib import Path

import numpy as np

from src.lidar.point_cloud import PointCloud

# Engine geometry is imported, not copied, so a footprint change in the
# engine is automatically a footprint change for the sensor.
from src.simulation_engine import (DEFAULT_VEHICLE_DIMENSIONS_M,
                                   PEDESTRIAN_RADIUS_M, VEHICLE_DIMENSIONS_M)


# ── sensor-model assumptions (stated, not measured) ─────────────────────
# Heights, metres. The engine models footprints only; a LiDAR needs a
# height to decide whether a beam passes over an object or hits it.
VEHICLE_HEIGHTS_M = {
    "car":       1.50,
    "truck":     3.20,
    "bus":       3.10,
    "emergency": 2.50,   # box-body ambulance
}
DEFAULT_VEHICLE_HEIGHT_M = VEHICLE_HEIGHTS_M["car"]
PEDESTRIAN_HEIGHT_M = 1.75

# Surface reflectivity used by the intensity model (0..1). A stated model;
# the detector deliberately does not use intensity (see detector.py).
REFLECTIVITY = {
    "vehicle":    0.55,
    "pedestrian": 0.30,
    "building":   0.25,
    "ground":     0.12,
}

# Extra dropout under weather: (1 - WeatherModel.perception_confidence) x
# this gain is added to the configured base dropout. An assumption, named.
WEATHER_DROPOUT_GAIN = 0.5

DEFAULT_BUILDINGS_PATH = (Path(__file__).resolve().parents[2]
                          / "static" / "data" / "static" / "buildings.json")

# Keskustori Square RSU: the corner block south-east of the junction at
# (200, 200), outside both sidewalks (ns_b spans x 205.5-207.5, ew_b spans
# z 192.5-194.5) and clear of every building footprint.
KESKUSTORI_RSU_POSITION = (208.5, 191.5)


def _reject_unknown(kwargs, allowed, what):
    unknown = sorted(set(kwargs) - set(allowed))
    if unknown:
        raise TypeError(f"unknown {what} setting(s): {', '.join(unknown)}. "
                        f"Known settings: {', '.join(sorted(allowed))}")


class LidarConfig:
    """
    Every knob the simulated sensor has. Carried into every scan report so
    a reported number always travels with the settings that produced it.

    Defaults describe a 32-channel roadside unit on a signal pole: 60 m
    reach, 0.5 degree azimuth step, channels from -30 to +2 degrees.
    """

    __slots__ = ("range_m", "min_range_m", "azimuth_resolution_deg",
                 "channels", "elevation_min_deg", "elevation_max_deg",
                 "mount_height_m", "range_noise_sigma_m",
                 "dropout_probability", "intensity_noise_sigma", "rate_hz")

    def __init__(self, **kwargs):
        _reject_unknown(kwargs, self.__slots__, "LiDAR sensor")
        self.range_m = float(kwargs.get("range_m", 60.0))
        self.min_range_m = float(kwargs.get("min_range_m", 0.5))
        self.azimuth_resolution_deg = float(
            kwargs.get("azimuth_resolution_deg", 0.5))
        self.channels = int(kwargs.get("channels", 32))
        self.elevation_min_deg = float(kwargs.get("elevation_min_deg", -30.0))
        self.elevation_max_deg = float(kwargs.get("elevation_max_deg", 2.0))
        self.mount_height_m = float(kwargs.get("mount_height_m", 4.5))
        self.range_noise_sigma_m = float(kwargs.get("range_noise_sigma_m", 0.03))
        self.dropout_probability = float(kwargs.get("dropout_probability", 0.01))
        self.intensity_noise_sigma = float(
            kwargs.get("intensity_noise_sigma", 0.02))
        self.rate_hz = float(kwargs.get("rate_hz", 10.0))
        if self.range_m <= self.min_range_m:
            raise ValueError("range_m must exceed min_range_m")
        if not 0.0 < self.azimuth_resolution_deg <= 10.0:
            raise ValueError("azimuth_resolution_deg must be in (0, 10]")
        if self.channels < 1:
            raise ValueError("channels must be >= 1")
        if not 0.0 <= self.dropout_probability < 1.0:
            raise ValueError("dropout_probability must be in [0, 1)")
        if self.range_noise_sigma_m < 0:
            raise ValueError("range_noise_sigma_m must be >= 0")
        if self.rate_hz <= 0:
            raise ValueError("rate_hz must be > 0")

    @classmethod
    def vehicle_roof(cls, **overrides):
        """A roof-mounted unit: lower mount, flatter channel fan."""
        base = dict(mount_height_m=1.9, elevation_min_deg=-25.0,
                    elevation_max_deg=3.0, range_m=60.0)
        base.update(overrides)
        return cls(**base)

    def azimuths(self):
        n = int(round(360.0 / self.azimuth_resolution_deg))
        return np.arange(n, dtype=np.float64) * (2.0 * math.pi / n)

    def elevations(self):
        if self.channels == 1:
            return np.array([math.radians(self.elevation_min_deg)])
        return np.radians(np.linspace(self.elevation_min_deg,
                                      self.elevation_max_deg, self.channels))

    def to_dict(self):
        return {name: getattr(self, name) for name in self.__slots__}


# ── static scenery ──────────────────────────────────────────────────────
_BUILDING_CACHE = {}


def load_building_segments(path=DEFAULT_BUILDINGS_PATH):
    """
    Building facades as wall segments: (segments (S, 4) [ax, az, bx, bz],
    heights (S,), building ids (S,)).

    buildings.json is renderer scenery, not part of the authoritative road
    map, and is used here only as something a beam can hit. The cache key
    is the full file identity (path, size, mtime), so an edited file is
    re-read rather than served stale.
    """
    path = Path(path)
    try:
        st = os.stat(path)
    except OSError:
        empty = (np.zeros((0, 4)), np.zeros(0), np.array([], dtype=object))
        return empty
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _BUILDING_CACHE.get(key)
    if cached is not None:
        return cached
    data = json.loads(path.read_text(encoding="utf-8"))
    segs, heights, ids = [], [], []
    for b in data.get("buildings", []):
        fp = b.get("footprint") or []
        h = float(b.get("heightM", 10.0))
        for i in range(len(fp)):
            a = fp[i]
            c = fp[(i + 1) % len(fp)]
            if a == c:
                continue
            segs.append((a[0], a[1], c[0], c[1]))
            heights.append(h)
            ids.append(b.get("id"))
    result = (np.asarray(segs, dtype=np.float64).reshape(-1, 4),
              np.asarray(heights, dtype=np.float64),
              np.asarray(ids, dtype=object))
    _BUILDING_CACHE.clear()
    _BUILDING_CACHE[key] = result
    return result


# ── ground truth the sensor sees ────────────────────────────────────────
class SceneSnapshot:
    """
    The world at one instant, as geometry. Built read-only from the engine.

    This is the sensor's ground truth, NOT perception output: the detector
    never receives it. It also carries each object's true state so the
    evaluator can score detections against it.
    """

    __slots__ = ("tick", "time", "box_ids", "box_types", "box_centres",
                 "box_headings", "box_half_len", "box_half_wid",
                 "box_heights", "box_speeds", "box_on_arc", "ped_ids",
                 "ped_centres",
                 "ped_radius", "ped_heights", "ped_headings", "ped_states",
                 "wall_segments", "wall_heights", "wall_ids")

    def __init__(self, tick=0, time_s=0.0, vehicles=(), pedestrians=(),
                 buildings=None):
        """
        vehicles: iterable of dicts {id, type, x, z, heading, length,
            width, height, speed_mps}
        pedestrians: iterable of dicts {id, x, z, heading, radius, height,
            state}
        buildings: (segments, heights, ids) from load_building_segments,
            or None for none.
        """
        self.tick = tick
        self.time = float(time_s)
        vehicles = list(vehicles)
        pedestrians = list(pedestrians)
        self.box_ids = np.array([v["id"] for v in vehicles], dtype=object)
        self.box_types = np.array([v.get("type", "car") for v in vehicles],
                                  dtype=object)
        self.box_centres = np.array([(v["x"], v["z"]) for v in vehicles],
                                    dtype=np.float64).reshape(-1, 2)
        self.box_headings = np.array([v["heading"] for v in vehicles],
                                     dtype=np.float64)
        self.box_half_len = np.array([v["length"] / 2.0 for v in vehicles],
                                     dtype=np.float64)
        self.box_half_wid = np.array([v["width"] / 2.0 for v in vehicles],
                                     dtype=np.float64)
        self.box_heights = np.array([v["height"] for v in vehicles],
                                    dtype=np.float64)
        self.box_speeds = np.array([v.get("speed_mps", 0.0) for v in vehicles],
                                   dtype=np.float64)
        self.box_on_arc = np.array([bool(v.get("on_turn_arc", False))
                                    for v in vehicles], dtype=bool)
        self.ped_ids = np.array([p["id"] for p in pedestrians], dtype=object)
        self.ped_centres = np.array([(p["x"], p["z"]) for p in pedestrians],
                                    dtype=np.float64).reshape(-1, 2)
        self.ped_radius = np.array([p.get("radius", PEDESTRIAN_RADIUS_M)
                                    for p in pedestrians], dtype=np.float64)
        self.ped_heights = np.array([p.get("height", PEDESTRIAN_HEIGHT_M)
                                     for p in pedestrians], dtype=np.float64)
        self.ped_headings = np.array([p.get("heading", 0.0)
                                      for p in pedestrians], dtype=np.float64)
        self.ped_states = np.array([p.get("state") for p in pedestrians],
                                   dtype=object)
        if buildings is None:
            buildings = (np.zeros((0, 4)), np.zeros(0),
                         np.array([], dtype=object))
        self.wall_segments, self.wall_heights, self.wall_ids = buildings

    @classmethod
    def from_engine(cls, engine, buildings=None):
        """
        Read vehicle and pedestrian poses through the engine's own pose
        resolvers -- the single source of truth the renderer and V2X use.
        Both are memoised on their full inputs and consume no randomness,
        so calling them does not change the simulation.
        """
        if buildings is None:
            buildings = load_building_segments()
        vehicles = []
        for v in engine.vehicles:
            try:
                pos, heading = engine._resolve_vehicle_pose(v)
            except Exception:
                continue
            if pos is None:
                continue
            vtype = getattr(v, "type", "car")
            length, width = VEHICLE_DIMENSIONS_M.get(
                vtype, DEFAULT_VEHICLE_DIMENSIONS_M)
            try:
                speed = float(engine._vehicle_speed_mps(v))
            except Exception:
                speed = 0.0
            vehicles.append({
                "id": v.id, "type": vtype, "x": float(pos[0]),
                "z": float(pos[1]), "heading": float(heading),
                "length": length, "width": width,
                "height": VEHICLE_HEIGHTS_M.get(vtype, DEFAULT_VEHICLE_HEIGHT_M),
                "speed_mps": speed,
                "on_turn_arc": getattr(v, "turn_arc", None) is not None,
            })
        pedestrians = []
        for p in engine.pedestrians:
            try:
                pos, heading = engine._pedestrian_world_pos(p)
            except Exception:
                continue
            if pos is None:
                continue
            pedestrians.append({
                "id": p.id, "x": float(pos[0]), "z": float(pos[1]),
                "heading": float(heading), "radius": PEDESTRIAN_RADIUS_M,
                "height": PEDESTRIAN_HEIGHT_M,
                "state": getattr(p, "state", None),
            })
        return cls(tick=engine.tick, time_s=engine.time, vehicles=vehicles,
                   pedestrians=pedestrians, buildings=buildings)

    def truth_objects(self):
        """id -> {kind, type, x, z, heading, speed_mps, ...} for evaluation."""
        out = {}
        for i, oid in enumerate(self.box_ids):
            out[oid] = {
                "kind": "vehicle", "type": self.box_types[i],
                "x": float(self.box_centres[i, 0]),
                "z": float(self.box_centres[i, 1]),
                "heading": float(self.box_headings[i]),
                "speed_mps": float(self.box_speeds[i]),
                "on_turn_arc": bool(self.box_on_arc[i]),
                "length": float(self.box_half_len[i] * 2),
                "width": float(self.box_half_wid[i] * 2),
            }
        for i, oid in enumerate(self.ped_ids):
            out[oid] = {
                "kind": "pedestrian", "type": "pedestrian",
                "x": float(self.ped_centres[i, 0]),
                "z": float(self.ped_centres[i, 1]),
                "heading": float(self.ped_headings[i]),
                "state": self.ped_states[i],
            }
        return out


# ── a sweep ─────────────────────────────────────────────────────────────
class LidarScan:
    """
    One sweep's output.

    `cloud` is the measurement -- the only thing perception may use.
    `truth` is evaluation-only ground truth: for every point, which object
    (or "" for ground) the unperturbed ray hit, plus the true state of
    every object in the snapshot.
    """

    __slots__ = ("sensor_id", "tick", "time", "origin", "heading",
                 "mount_height_m", "cloud", "truth", "stats", "config")

    def __init__(self, sensor_id, tick, time_s, origin, heading,
                 mount_height_m, cloud, truth, stats, config):
        self.sensor_id = sensor_id
        self.tick = tick
        self.time = time_s
        self.origin = origin
        self.heading = heading
        self.mount_height_m = mount_height_m
        self.cloud = cloud
        self.truth = truth
        self.stats = stats
        self.config = config

    def summary(self):
        return {
            "sensor_id": self.sensor_id,
            "sensor_kind": "simulated_lidar",
            "tick": self.tick,
            "time": round(self.time, 3),
            "origin": [round(self.origin[0], 3), round(self.origin[1], 3)],
            "mount_height_m": self.mount_height_m,
            **self.stats,
        }


class SimulatedLidar:
    """
    A single simulated LiDAR unit.

    Fixed mounts pass `position`; vehicle mounts pass `vehicle_id` and the
    pose is read from the snapshot each sweep (the host vehicle is excluded
    from its own sweep).
    """

    def __init__(self, sensor_id, config=None, position=None, vehicle_id=None,
                 seed=0):
        if (position is None) == (vehicle_id is None):
            raise ValueError("give exactly one of position or vehicle_id")
        self.sensor_id = sensor_id
        self.config = config or (LidarConfig() if position is not None
                                 else LidarConfig.vehicle_roof())
        self.position = (None if position is None
                         else (float(position[0]), float(position[1])))
        self.vehicle_id = vehicle_id
        self.seed = int(seed)
        # Own generator, seeded from (seed, sensor id): never the global
        # `random` stream the engine draws from.
        self._rng = np.random.default_rng(
            [self.seed, zlib.crc32(str(sensor_id).encode("utf-8"))])
        self._azimuths = self.config.azimuths()
        self._elevations = self.config.elevations()
        self.sweeps = 0

    @property
    def elevation_step_rad(self):
        e = self._elevations
        return float(e[1] - e[0]) if e.shape[0] > 1 else math.radians(1.0)

    @property
    def azimuth_step_rad(self):
        return math.radians(self.config.azimuth_resolution_deg)

    @property
    def mount_kind(self):
        return "fixed" if self.position is not None else "vehicle"

    def describe(self):
        return {
            "sensor_id": self.sensor_id,
            "sensor_kind": "simulated_lidar",
            "fidelity": ("simulated LiDAR: rays cast against simulation "
                         "ground truth; perception downstream is real"),
            "mount": self.mount_kind,
            "position": list(self.position) if self.position else None,
            "vehicle_id": self.vehicle_id,
            "seed": self.seed,
            "config": self.config.to_dict(),
        }

    def _pose(self, snapshot):
        if self.position is not None:
            return self.position, 0.0, None
        idx = np.nonzero(snapshot.box_ids == self.vehicle_id)[0]
        if idx.size == 0:
            return None, None, None
        i = int(idx[0])
        return ((float(snapshot.box_centres[i, 0]),
                 float(snapshot.box_centres[i, 1])),
                float(snapshot.box_headings[i]), i)

    def scan(self, snapshot, weather=None):
        """
        Cast one sweep against `snapshot`. Returns a LidarScan, or None if a
        vehicle-mounted sensor's host is not in the scene.

        `weather` is an optional src.conditions.weather.WeatherModel: reach
        is scaled by perception_range_factor and dropout rises with
        (1 - perception_confidence).
        """
        t0 = time.perf_counter()
        origin, heading, host_idx = self._pose(snapshot)
        if origin is None:
            return None
        cfg = self.config
        ox, oz = origin
        H = cfg.mount_height_m

        range_factor = 1.0
        dropout = cfg.dropout_probability
        if weather is not None:
            range_factor = float(weather.perception_range_factor)
            dropout = min(0.95, dropout + WEATHER_DROPOUT_GAIN
                          * (1.0 - float(weather.perception_confidence or 0.0)))
        reach = cfg.range_m * range_factor

        az = self._azimuths
        if self.position is None:
            az = az + (heading or 0.0)              # vehicle-relative fan
        dx = np.cos(az)                            # (A,)
        dz = np.sin(az)
        A = az.shape[0]

        # Candidate surfaces: (A, K) entry/exit ranges and per-candidate
        # height, kind and id. Culled to what could possibly be in reach.
        t_in, t_out, heights, roof_ok, kinds, ids = [], [], [], [], [], []

        # vehicles: oriented boxes, slab test in each box's frame
        keep = np.ones(snapshot.box_ids.shape[0], dtype=bool)
        if host_idx is not None:
            keep[host_idx] = False
        if keep.any():
            c = snapshot.box_centres
            radius = np.hypot(snapshot.box_half_len, snapshot.box_half_wid)
            dist = np.hypot(c[:, 0] - ox, c[:, 1] - oz)
            keep &= dist - radius <= reach
        bidx = np.nonzero(keep)[0]
        if bidx.size:
            c = snapshot.box_centres[bidx]
            h = snapshot.box_headings[bidx]
            ch, sh = np.cos(h), np.sin(h)
            rx, rz = ox - c[:, 0], oz - c[:, 1]
            px = rx * ch + rz * sh                 # origin in box frame (K,)
            pz = -rx * sh + rz * ch
            dlx = dx[:, None] * ch[None, :] + dz[:, None] * sh[None, :]
            dlz = -dx[:, None] * sh[None, :] + dz[:, None] * ch[None, :]
            hl = snapshot.box_half_len[bidx][None, :]
            hw = snapshot.box_half_wid[bidx][None, :]
            ein, eout = _slab(px[None, :], dlx, hl)
            fin, fout = _slab(pz[None, :], dlz, hw)
            enter = np.maximum(ein, fin)
            exit_ = np.minimum(eout, fout)
            hit = (enter <= exit_) & (exit_ > 0) & (enter > 0)
            t_in.append(np.where(hit, enter, np.inf))
            t_out.append(np.where(hit, exit_, np.inf))
            heights.append(snapshot.box_heights[bidx])
            roof_ok.append(np.ones(bidx.size, dtype=bool))
            kinds.append(np.full(bidx.size, "vehicle", dtype=object))
            ids.append(snapshot.box_ids[bidx])

        # pedestrians: vertical cylinders
        if snapshot.ped_ids.size:
            c = snapshot.ped_centres
            r = snapshot.ped_radius
            dist = np.hypot(c[:, 0] - ox, c[:, 1] - oz)
            pidx = np.nonzero(dist - r <= reach)[0]
            if pidx.size:
                c = c[pidx]
                r = r[pidx]
                ocx, ocz = ox - c[:, 0], oz - c[:, 1]         # (K,)
                b = dx[:, None] * ocx[None, :] + dz[:, None] * ocz[None, :]
                cc = (ocx * ocx + ocz * ocz - r * r)[None, :]
                disc = b * b - cc
                ok = disc >= 0
                sq = np.sqrt(np.where(ok, disc, 0.0))
                enter = -b - sq
                exit_ = -b + sq
                hit = ok & (enter > 0)
                t_in.append(np.where(hit, enter, np.inf))
                t_out.append(np.where(hit, exit_, np.inf))
                heights.append(snapshot.ped_heights[pidx])
                roof_ok.append(np.ones(pidx.size, dtype=bool))
                kinds.append(np.full(pidx.size, "pedestrian", dtype=object))
                ids.append(snapshot.ped_ids[pidx])

        # buildings: vertical wall segments (no roofs: too high to matter)
        segs = snapshot.wall_segments
        if segs.shape[0]:
            mid = (segs[:, :2] + segs[:, 2:]) / 2.0
            half = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) / 2
            sidx = np.nonzero(np.hypot(mid[:, 0] - ox, mid[:, 1] - oz)
                              - half <= reach)[0]
            if sidx.size:
                s = segs[sidx]
                ex, ez = s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]      # (S,)
                ax, azz = s[:, 0] - ox, s[:, 1] - oz
                denom = dx[:, None] * ez[None, :] - dz[:, None] * ex[None, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (ax * ez - azz * ex)[None, :] / denom
                    u = (ax[None, :] * dz[:, None] - azz[None, :] * dx[:, None]) / denom
                hit = (np.abs(denom) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
                tw = np.where(hit, t, np.inf)
                t_in.append(tw)
                t_out.append(tw)
                heights.append(snapshot.wall_heights[sidx])
                roof_ok.append(np.zeros(sidx.size, dtype=bool))
                kinds.append(np.full(sidx.size, "building", dtype=object))
                ids.append(snapshot.wall_ids[sidx])

        if t_in:
            T_in = np.concatenate(t_in, axis=1)            # (A, K)
            T_out = np.concatenate(t_out, axis=1)
            HK = np.concatenate(heights)                   # (K,)
            ROOF = np.concatenate(roof_ok)
            KIND = np.concatenate(kinds)
            IDS = np.concatenate(ids)
        else:
            T_in = T_out = np.full((A, 0), np.inf)
            HK = np.zeros(0)
            ROOF = np.zeros(0, dtype=bool)
            KIND = IDS = np.zeros(0, dtype=object)
        K = HK.shape[0]

        # Per channel: nearest surface each beam meets, or the ground.
        tan_e = np.tan(self._elevations)                   # (C,)
        C = tan_e.shape[0]
        best_t = np.full((C, A), np.inf)
        best_k = np.full((C, A), -1, dtype=np.int64)       # -1 ground/none
        finite_in = np.isfinite(T_in)
        for ci in range(C):
            te = tan_e[ci]
            z_in = H + T_in * te
            face = finite_in & (z_in >= 0.0) & (z_in <= HK[None, :])
            t_hit = np.where(face, T_in, np.inf)
            if te < 0 and K:
                t_roof = (HK - H) / te                     # (K,)
                roof = (finite_in & ROOF[None, :] & (z_in > HK[None, :])
                        & (t_roof[None, :] >= T_in)
                        & (t_roof[None, :] <= T_out))
                t_hit = np.where(roof, t_roof[None, :], t_hit)
            if K:
                k = np.argmin(t_hit, axis=1)
                t_obj = t_hit[np.arange(A), k]
            else:
                k = np.full(A, -1)
                t_obj = np.full(A, np.inf)
            t_ground = (-H / te) if te < 0 else np.inf
            use_ground = t_ground < t_obj
            best_t[ci] = np.where(use_ground, t_ground, t_obj)
            best_k[ci] = np.where(use_ground, -1, k)

        valid = (best_t >= cfg.min_range_m) & (best_t <= reach)
        rays = C * A
        in_reach = int(valid.sum())

        dropped = self._rng.random((C, A)) < dropout
        valid &= ~dropped
        ci_idx, a_idx = np.nonzero(valid)
        t_true = best_t[ci_idx, a_idx]
        e = self._elevations[ci_idx]
        cos_e = np.cos(e)
        slant = t_true / cos_e
        if cfg.range_noise_sigma_m > 0:
            slant = slant + self._rng.normal(0.0, cfg.range_noise_sigma_m,
                                             slant.shape)
        slant = np.maximum(slant, 0.0)
        horiz = slant * cos_e
        px = ox + horiz * dx[a_idx]
        py = oz + horiz * dz[a_idx]
        pz = H + slant * np.sin(e)
        xyz = np.column_stack([px, py, pz])

        k_hit = best_k[ci_idx, a_idx]
        hit_kind = np.where(k_hit >= 0,
                            KIND[np.maximum(k_hit, 0)] if K else "ground",
                            "ground").astype(object)
        hit_id = np.where(k_hit >= 0,
                          IDS[np.maximum(k_hit, 0)] if K else "",
                          "").astype(object)
        kind_refl = np.array([REFLECTIVITY.get(k, 0.1) for k in KIND]) \
            if K else np.zeros(1)
        refl = np.where(k_hit >= 0, kind_refl[np.maximum(k_hit, 0)],
                        REFLECTIVITY["ground"]) if K else \
            np.full(k_hit.shape, REFLECTIVITY["ground"])
        intensity = refl * (1.0 - 0.6 * np.clip(slant / cfg.range_m, 0, 1))
        intensity *= range_factor
        if cfg.intensity_noise_sigma > 0 and intensity.size:
            intensity = intensity + self._rng.normal(
                0.0, cfg.intensity_noise_sigma, intensity.shape)
        intensity = np.clip(intensity, 0.0, 1.0)

        # ring (channel) and azimuth index per point: measurement metadata a
        # real spinning LiDAR reports with every return (NOT ground truth).
        cloud = PointCloud(xyz, intensity=intensity,
                           source=f"simulated_lidar:{self.sensor_id}",
                           meta={"simulated": True, "tick": snapshot.tick,
                                 "ring": ci_idx.astype(np.int16),
                                 "azimuth_index": a_idx.astype(np.int32),
                                 "channels": C, "azimuths": A})
        truth = {
            "point_object_ids": hit_id,
            "point_kinds": hit_kind,
            "objects": snapshot.truth_objects(),
            "host_vehicle_id": self.vehicle_id,
        }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.sweeps += 1
        stats = {
            "rays": int(rays),
            "returns_in_reach": in_reach,
            "dropped": int((dropped & (best_t >= cfg.min_range_m)
                            & (best_t <= reach)).sum()),
            "points": int(xyz.shape[0]),
            "candidates": int(K),
            "effective_range_m": round(reach, 2),
            "dropout_probability": round(dropout, 4),
            "scan_ms": round(elapsed_ms, 3),
        }
        return LidarScan(self.sensor_id, snapshot.tick, snapshot.time,
                         origin, heading, H, cloud, truth, stats,
                         cfg.to_dict())


def _slab(p, d, half):
    """Entry/exit parameters of a ray (origin coord p, dir d) on |x| <= half."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - p) / d
        t2 = (half - p) / d
    lo = np.minimum(t1, t2)
    hi = np.maximum(t1, t2)
    parallel = np.abs(d) < 1e-12
    inside = np.abs(p) <= half
    lo = np.where(parallel, np.where(inside, -np.inf, np.inf), lo)
    hi = np.where(parallel, np.where(inside, np.inf, -np.inf), hi)
    return lo, hi
