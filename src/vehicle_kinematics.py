"""
Pure vehicle-kinematics helpers shared by the engine and the independent
detectors (2026-10-16 driving-realism pass).

Nothing in here reads or writes simulation state; every function is a pure
function of its arguments, so the engine's own motion and every module that
predicts or audits that motion evaluate exactly the same geometry.

Three things live here:

1. ARC-LENGTH PARAMETERISED TURN ARCS.
   A turn arc is a cubic Bezier from the stop line to a point
   TURN_ARC_DISTANCE_M down the outgoing lane. The vehicle's kinematic state
   on the outgoing lane only covers the last ~8.5 m of that (it lands at the
   junction centre + MIN_POST_TURN_ADVANCE_M), while the curve itself is
   ~20-25 m long. Mapping lane progress linearly onto the Bezier parameter
   therefore drew every turning vehicle sweeping through the corner at
   1.3-2.9x its commanded speed, with the heading swinging 90 degrees in well
   under a second (measured 2026-10-16, artifacts/realism_2026_10_16/
   before_turns.json). The fix keeps the lane state exactly where it was and
   changes only the RATE: while an arc is active the lane fraction advances
   by span/length of what the vehicle drives, and the pose is read at the
   matching ARC LENGTH (not Bezier parameter), so the drawn vehicle moves at
   exactly its commanded speed along the curve.

2. QUINTIC LATERAL MANOEUVRES (pull-aside / return / corridor shifts).
   s(p) = 10p^3 - 15p^4 + 6p^5: zero lateral velocity AND acceleration at
   both ends, so a manoeuvre starts and finishes without a jerk.

3. Curvature-limited turn speed.
"""
import math


# ── Bezier geometry ─────────────────────────────────────────────────────────

ARC_LUT_SAMPLES = 32


def bezier_point(p0, p1, p2, p3, t):
    """(x, z, heading) on a cubic Bezier at parameter t (heading None if the
    tangent vanishes)."""
    u = 1.0 - t
    x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
    z = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
    tx = 3 * u**2 * (p1[0] - p0[0]) + 6 * u * t * (p2[0] - p1[0]) + 3 * t**2 * (p3[0] - p2[0])
    tz = 3 * u**2 * (p1[1] - p0[1]) + 6 * u * t * (p2[1] - p1[1]) + 3 * t**2 * (p3[1] - p2[1])
    heading = math.atan2(tz, tx) if (tx or tz) else None
    return x, z, heading


def bezier_lut(p0, p1, p2, p3, n=ARC_LUT_SAMPLES):
    """Cumulative arc length at t = i/n, i = 0..n (list of n+1 floats)."""
    cum = [0.0]
    px, pz, _ = bezier_point(p0, p1, p2, p3, 0.0)
    for i in range(1, n + 1):
        x, z, _ = bezier_point(p0, p1, p2, p3, i / n)
        cum.append(cum[-1] + math.hypot(x - px, z - pz))
        px, pz = x, z
    return cum


def bezier_t_at_length(lut, s):
    """Bezier parameter at arc length `s` (clamped), by inverting the LUT."""
    total = lut[-1]
    if total <= 0 or s <= 0:
        return 0.0
    if s >= total:
        return 1.0
    n = len(lut) - 1
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if lut[mid] < s:
            lo = mid
        else:
            hi = mid
    seg = lut[hi] - lut[lo]
    frac = 0.0 if seg <= 0 else (s - lut[lo]) / seg
    return (lo + frac) / n


def bezier_max_curvature(p0, p1, p2, p3, n=48):
    """Largest curvature (1/m) along the curve, sampled."""
    best = 0.0
    for i in range(1, n):
        t = i / n
        u = 1.0 - t
        dx = 3 * u**2 * (p1[0] - p0[0]) + 6 * u * t * (p2[0] - p1[0]) + 3 * t**2 * (p3[0] - p2[0])
        dz = 3 * u**2 * (p1[1] - p0[1]) + 6 * u * t * (p2[1] - p1[1]) + 3 * t**2 * (p3[1] - p2[1])
        ddx = 6 * u * (p2[0] - 2 * p1[0] + p0[0]) + 6 * t * (p3[0] - 2 * p2[0] + p1[0])
        ddz = 6 * u * (p2[1] - 2 * p1[1] + p0[1]) + 6 * t * (p3[1] - 2 * p2[1] + p1[1])
        speed = math.hypot(dx, dz)
        if speed < 1e-9:
            continue
        k = abs(dx * ddz - dz * ddx) / speed**3
        best = max(best, k)
    return best


def finish_arc(arc):
    """Add the arc-length fields to a freshly built turn-arc dict (in place)
    and return it: 'lut', 'length_m'. Idempotent."""
    if arc is None or 'lut' in arc:
        return arc
    lut = bezier_lut(arc['s'], arc['c1'], arc['c2'], arc['e'])
    arc['lut'] = lut
    arc['length_m'] = lut[-1]
    return arc


def arc_rate_scale(arc, lane_length_m):
    """Lane-fraction advance per metre driven, relative to an ordinary lane
    (1/lane_length): span_m / arc_length. 1.0 when the arc carries no
    length data (an arc built by older code)."""
    if arc is None:
        return 1.0
    length = arc.get('length_m')
    span_m = (arc['end_t'] - arc['start_t']) * lane_length_m
    if not length or length <= 1e-6 or span_m <= 0:
        return 1.0
    return span_m / length


def arc_point_at_fraction(arc, fraction):
    """(x, z, heading) of a vehicle at lane `fraction` while on `arc`.

    The fraction's progress through [start_t, end_t] is the share of the
    arc's LENGTH driven, so equal lane steps are equal distances on the
    curve. Falls back to the linear Bezier parameter for an arc without a
    length table."""
    span = arc['end_t'] - arc['start_t']
    share = 0.0 if span <= 0 else (fraction - arc['start_t']) / span
    share = max(0.0, min(1.0, share))
    lut = arc.get('lut')
    t = share if not lut else bezier_t_at_length(lut, share * lut[-1])
    return bezier_point(arc['s'], arc['c1'], arc['c2'], arc['e'], t)


def fraction_after_travel(position, arc, lane_length_m, travelled_m):
    """Lane fraction reached after driving `travelled_m` metres from
    `position`, honouring the arc's reduced lane rate while on it."""
    if lane_length_m <= 0:
        return position
    if arc is not None and position < arc['end_t']:
        scale = arc_rate_scale(arc, lane_length_m)
        remaining_arc_m = (arc['end_t'] - position) * lane_length_m / scale
        if travelled_m <= remaining_arc_m:
            return position + travelled_m * scale / lane_length_m
        return arc['end_t'] + (travelled_m - remaining_arc_m) / lane_length_m
    return position + travelled_m / lane_length_m


def turn_handles(start, start_dir, end, end_dir, default_m):
    """
    Bezier handle lengths (h_start, h_end) for a turn from `start` heading
    `start_dir` to `end` arriving along `end_dir`.

    Sized from the turn's own corner -- the point where the two travel lines
    meet -- with the classic circular-arc fit k = 4/3 tan(theta/4), so the
    curve is close to a constant-radius arc instead of a rounded corner with
    a kink in the middle. With one fixed handle for every turn (the previous
    rule, 6 m), the wide left turns at this map's junctions (corner ~15 m
    from each end) got a curvature peak tighter than the short right turns.
    Falls back to `default_m` for both handles when the lines do not form a
    usable corner (nearly parallel, or the corner behind either end).
    """
    ax, az = start_dir
    bx, bz = end_dir
    cross = ax * bz - az * bx
    dot = ax * bx + az * bz
    theta = abs(math.atan2(cross, dot))
    if theta < math.radians(25.0) or theta > math.radians(155.0) or abs(cross) < 1e-6:
        return default_m, default_m
    # start + s*a = end - t*b  ->  s*a + t*b = end - start
    rx, rz = end[0] - start[0], end[1] - start[1]
    det = ax * bz - az * bx
    s = (rx * bz - rz * bx) / det
    t = (ax * rz - az * rx) / det
    if s <= 0.5 or t <= 0.5:
        return default_m, default_m
    k = 4.0 / 3.0 * math.tan(theta / 4.0)
    return k * s, k * t


# ── Lateral manoeuvres ─────────────────────────────────────────────────────

def quintic(p):
    """Smoothstep-5 position profile on [0, 1]."""
    p = max(0.0, min(1.0, p))
    return p * p * p * (10.0 + p * (-15.0 + 6.0 * p))


def quintic_rate(p):
    """d quintic / dp on [0, 1] (peak 1.875 at p = 0.5)."""
    p = max(0.0, min(1.0, p))
    return 30.0 * p * p * (1.0 - p) * (1.0 - p)


QUINTIC_PEAK_RATE = 1.875


def min_travel_for_lateral(delta_m, max_yaw_rad):
    """Shortest forward distance over which a quintic lateral move of
    `delta_m` keeps the path angle within `max_yaw_rad`."""
    return QUINTIC_PEAK_RATE * abs(delta_m) / max(1e-6, math.tan(max_yaw_rad))


def lateral_reach_for_travel(travel_m, max_yaw_rad):
    """Inverse of min_travel_for_lateral."""
    return max(0.0, travel_m) * math.tan(max_yaw_rad) / QUINTIC_PEAK_RATE


# ── Turn speed ─────────────────────────────────────────────────────────────

def curvature_speed(max_curvature, lateral_accel_mps2, floor_mps, ceil_mps):
    """Speed at which `max_curvature` produces `lateral_accel_mps2`, bounded."""
    if max_curvature <= 1e-9:
        return ceil_mps
    return max(floor_mps, min(ceil_mps, math.sqrt(lateral_accel_mps2 / max_curvature)))


def approach_speed_limit(target_mps, distance_m, decel_mps2):
    """Highest speed from which `target_mps` is reachable in `distance_m` at
    `decel_mps2` (v^2 = v_t^2 + 2 a d)."""
    return math.sqrt(max(0.0, target_mps * target_mps + 2.0 * decel_mps2 * max(0.0, distance_m)))


def wrap_angle(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a
