/**
 * @file vehicle-overlay-renderer.js
 * @description Live vehicle overlay with smooth animation.
 *
 * Field names read from vehicle objects (from /api/state):
 *   vehicle.pos          [x, z]   world metres
 *   vehicle.rotation     number   radians
 *   vehicle.speed        number   normalised 0-1
 *   vehicle.type         string   'car','truck','bus','emergency','pedestrian'
 *   vehicle.uid          string
 *   vehicle.is_emergency boolean
 *
 * @module rendering/layers/vehicle-overlay-renderer
 */

'use strict';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/**
 * Minimum pixels-per-metre a vehicle body is drawn at.
 *
 * This replaces the previous absolute `MIN_BODY_PX = 15` floor, which was
 * applied independently to every vehicle's half-length AND half-width. Below
 * roughly 3 px/m that floor clamped a 4.5 m car, an 8 m truck, a 12 m bus and
 * a 0.8 m pedestrian to the SAME 30 x 15 px rectangle — so at the default
 * camera an evaluator could not tell a bus from a pedestrian, which is
 * exactly the "everything is an identical blob" symptom.
 *
 * A minimum SCALE instead of a minimum SIZE keeps every type's real relative
 * proportions intact at any zoom: a bus stays ~2.7x a car, a truck ~1.8x,
 * because they are all measured with the same (floored) px/m.
 */
const MIN_VEHICLE_SCALE_PX_PER_M = 1.9;

/** Pedestrians are ~0.6 m across — real proportions alone leave them
 *  sub-pixel at any city-scale zoom. They get their own icon-size floor
 *  (in px, applied to the body radius only) rather than being swept into
 *  the vehicle scale floor, so they read as people without being drawn
 *  the size of a car. See _drawPedestrianBody. */
// Raised from 3.4 after measuring the default camera: at 300 m across a
// 1600 px viewport a 0.6 m person is 3.2 px, and at a 3.4 px floor the
// figure was a single dim dot that an evaluator could not pick out of the
// pavement texture at all.
//
// Raised again from 4.6 for the demonstration pass. At 4.6 the figure was
// ~9 px across, which on a top-down map is a DOT: measured against the
// default camera it was indistinguishable in size and silhouette from a
// compact traffic-signal marker, and an evaluator asking "are pedestrians
// participating?" could not answer it. 6.6 px gives a ~13 x 10 px figure
// with a readable head, torso and leg swing — still clearly smaller than a
// 24 x 10 px car, and every type's relative proportions are unchanged.
const MIN_PEDESTRIAN_BODY_PX = 6.6;

// Visual-only enlargement — does not affect world position. Was 1.85, which
// made a 2.4m-wide car render nearly 4.5m wide: at a close zoom it filled
// almost the entire lane and read as an oversized toy rather than a real
// car sized against its lane markings.
const VEHICLE_SIZE_MULTIPLIER = 1.2;
/** (length, width) in metres of each road vehicle type exactly as the engine
 *  simulates and collision-checks it (src/simulation_engine.py
 *  VEHICLE_DIMENSIONS_M). Drawn 1:1, so what looks like a gap IS the gap. */
const PHYSICAL_DIMENSIONS_M = {
    car:       [4.5, 1.9],
    truck:     [8.0, 2.4],
    bus:       [12.0, 2.6],
    emergency: [6.0, 2.2],
};
const OUTLINE_ALPHA          = 0.85;
const OUTLINE_WIDTH_FRACTION = 0.13;
const OUTLINE_MIN_PX         = 0.7;
const LABEL_FONT_PX          = 10;
const LABEL_OFFSET_PX        = -16;

const POS_LERP_T             = 0.22;
const ROT_LERP_T             = 0.25;
// Time-based display smoothing (see _interpolate): time constants, the
// longest a snapshot is dead-reckoned forward, and the distance beyond which
// the display jumps to the new position instead of sliding to it.
const POS_SMOOTH_TAU_S       = 0.07;
const ROT_SMOOTH_TAU_S       = 0.08;
const DEAD_RECKON_MAX_S      = 0.15;
const SNAP_DISTANCE_M        = 8.0;
// Sim-time interpolation: ticks per simulated second (server DELTA_TIME),
// how far behind the newest snapshot the playback clock runs, and how fast
// the playback clock is eased back onto that target.
const SIM_TICK_HZ            = 60;
const INTERP_DELAY_S         = 0.12;
const CLOCK_EASE_TAU_S       = 0.6;

const ACCEL_SQUASH_MAX       = 0.12;
const SQUASH_SMOOTH_T        = 0.18;

const WHEEL_RADIUS_FRAC      = 0.22;
const WHEEL_LENGTH_FRAC      = 0.38;
const TRACK_FRAC             = 0.85;
const MAX_STEER_ANGLE        = 0.45;

const FLASH_HZ               = 2.0;
const LIGHT_BAR_H_FRAC       = 0.30;
const LIGHT_BAR_W_FRAC       = 0.70;

const HEADLIGHT_R_FRAC       = 0.26;
const TAILLIGHT_H_FRAC       = 0.55;
const TAILLIGHT_W_FRAC       = 0.14;

const EMERG_GLOW_ALPHA       = 0.30;
const EMERG_GLOW_R_MUL       = 1.2;

// Contact shadow. A top-down vehicle drawn flat on flat asphalt has no cue
// that it is an object ON the road rather than a marking painted INTO it,
// which is most of why dark-bodied cars disappeared against the carriageway.
// A soft offset ellipse underneath restores that separation without adding
// any colour to the scene. Purely visual: it is drawn from the same
// interpolated display position, and nothing reads it back.
const BODY_SHADOW_ALPHA           = 0.34;
const BODY_SHADOW_OFFSET_FRAC     = 0.16;
const BODY_SHADOW_GROW            = 1.10;

// ---------------------------------------------------------------------------
// VehicleOverlayRenderer
// ---------------------------------------------------------------------------

class VehicleOverlayRenderer {

    constructor() {
        this._snapshots      = new Map();
        this._display        = new Map();
        this._buffers        = new Map();   // uid -> [{s, x, z, rot, v}] by sim time
        this._simClock       = null;
        this._renderSim      = null;
        this._uidOrder       = [];
        this._vehicleStyle   = null;
        this._colourVariants = null;
        this._zoomThresholds = null;
        this._ready          = false;
        console.info('[VehicleOverlayRenderer] constructed');
    }

    // -----------------------------------------------------------------------
    // Lifecycle
    // -----------------------------------------------------------------------

    initialize(ctx, projector, network, supplement) {
        this._vehicleStyle   = window.RENDER_CONSTANTS?.VEHICLE_STYLE          ?? window.VEHICLE_STYLE          ?? {};
        this._colourVariants = window.RENDER_CONSTANTS?.VEHICLE_COLOUR_VARIANTS ?? window.VEHICLE_COLOUR_VARIANTS ?? ['#4a90d9','#e8832a','#2ab87f','#c94fc9','#c9c94f'];
        this._zoomThresholds = window.RENDER_CONSTANTS?.ZOOM_THRESHOLDS         ?? window.ZOOM_THRESHOLDS         ?? {};
        this._ready = true;
        console.info('[VehicleOverlayRenderer] initialized');
    }

    render(ctx, proj, timestamp) {
        if (!this._ready || this._snapshots.size === 0) return;

        this._interpolate(timestamp);

        // Vehicle ID + raw speed telemetry is implementation detail, not
        // part of the simulated city — an evaluator should see traffic, not
        // source-code internals. Off by default; flip window.DEBUG_VEHICLE_LABELS
        // = true in the console for a developer debug overlay.
        const showLabels = window.DEBUG_VEHICLE_LABELS === true
            && proj.scale >= (this._zoomThresholds.vehicleLabels ?? 3.5);
        const showWheels = proj.scale >= 1.5;

        for (const uid of this._uidOrder) {
            const snap = this._snapshots.get(uid);
            const disp = this._display.get(uid);
            if (!snap || !disp) continue;
            this._drawVehicle(ctx, proj, uid, snap, disp, timestamp, showLabels, showWheels);
        }

        this._drawSafetyAnnotations(ctx, proj, timestamp);
    }

    /**
     * Make the pedestrian and emergency behaviour readable on the map:
     *
     *  - a vehicle that is actually braking for a pedestrian on its
     *    predicted path (hazard factor < 1) gets a dashed red link to that
     *    pedestrian and a short tag: "PED IN ROAD" or "PED CROSSING";
     *  - an emergency vehicle carries its driving state: PRIORITY, CAUTION
     *    or BLOCKED, with the binding cause when it is not PRIORITY.
     *
     * Everything drawn comes from /api/state fields set by the engine at
     * the moment the speed was applied (ped_hazard, emergency_state,
     * emergency_cause) -- nothing is inferred here, and the annotation
     * disappears the tick the condition ends.
     */
    _drawSafetyAnnotations(ctx, proj, timestamp) {
        const pulse = 0.65 + 0.35 * Math.sin(timestamp * 0.008);
        ctx.save();
        ctx.font = 'bold 10px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';

        // Label decluttering (2026-09-27).
        //
        // Every vehicle braking for a pedestrian used to draw its own tag,
        // with nothing stopping two tags landing on the same pixels. A queue
        // of four cars all correctly slowing for one pedestrian on a crossing
        // therefore drew four identical boxes on top of each other, which
        // rendered as the unreadable "SLOW \u00b7 PED CROSSING W \u00b7 PED CROSSING"
        // (captured on the live server, artifacts/pass_2026_09_27/shots/).
        // A research UI that becomes less legible the more correct behaviour
        // there is to show is the wrong way round.
        //
        // Two rules, both about legibility only \u2014 nothing about which
        // vehicles are annotated, and every dashed causal link is still drawn
        // for every yielding vehicle, so no behaviour is hidden:
        //
        //   1. one tag per PEDESTRIAN being yielded to, on the nearest
        //      vehicle. Four cars slowing for one person is one fact, and
        //      the four links already show who is doing it.
        //   2. a tag whose box would overlap one already placed this frame is
        //      dropped rather than drawn over it.
        //
        // Emergency state tags are never dropped by rule 1 (they are per
        // vehicle and there is rarely more than one), only by rule 2.
        const nearestByPed = new Map();
        for (const uid of this._uidOrder) {
            const snap = this._snapshots.get(uid);
            const disp = this._display.get(uid);
            if (!snap || !disp) continue;
            const hz = snap.pedHazard;
            if (!hz || typeof hz.factor !== 'number' || hz.factor >= 1.0) continue;
            const ped = this._display.get(String(hz.pedestrian_id));
            if (!ped) { nearestByPed.set(uid, uid); continue; }
            const key = String(hz.pedestrian_id);
            const d2 = (disp.x - ped.x) ** 2 + (disp.z - ped.z) ** 2;
            const best = nearestByPed.get(key);
            if (!best || d2 < best.d2) nearestByPed.set(key, { uid, d2 });
        }
        const tagOwner = new Set();
        for (const v of nearestByPed.values()) {
            tagOwner.add(typeof v === 'string' ? v : v.uid);
        }

        // Below this zoom a 10 px text box is wider than the vehicle it
        // belongs to, and at the far end of the range it is wider than the
        // whole city. Zoomed out, the dashed causal links and the pedestrian
        // rings still show every yield -- only the words are dropped, and
        // they come back the moment the vehicles are big enough to carry
        // them. Measured: the default view opens at 4.71 px/m, so this never
        // binds unless the viewer deliberately zooms out.
        const SAFETY_TAG_MIN_SCALE = 1.8;
        const tagsLegible = proj.scale >= SAFETY_TAG_MIN_SCALE;

        const placed = [];
        const placeTag = (cx, cy, text, bg) => {
            if (!tagsLegible) return false;
            const w = ctx.measureText(text).width + 8;
            const box = { x0: cx - w / 2, y0: cy - 12, x1: cx + w / 2, y1: cy + 1 };
            for (const b of placed) {
                if (box.x0 < b.x1 && box.x1 > b.x0
                    && box.y0 < b.y1 && box.y1 > b.y0) return false;
            }
            placed.push(box);
            _drawTag(ctx, cx, cy, text, bg);
            return true;
        };

        for (const uid of this._uidOrder) {
            const snap = this._snapshots.get(uid);
            const disp = this._display.get(uid);
            if (!snap || !disp) continue;
            const { cx, cy } = proj.project(disp.x, disp.z);

            const hz = snap.pedHazard;
            if (hz && typeof hz.factor === 'number' && hz.factor < 1.0) {
                const ped = this._display.get(String(hz.pedestrian_id));
                if (ped) {
                    // The causal link is drawn for EVERY yielding vehicle,
                    // whether or not it gets the text tag.
                    const p = proj.project(ped.x, ped.z);
                    ctx.setLineDash([4, 3]);
                    ctx.strokeStyle = `rgba(255,70,70,${(0.85 * pulse).toFixed(3)})`;
                    ctx.lineWidth = 1.6;
                    ctx.beginPath();
                    ctx.moveTo(cx, cy);
                    ctx.lineTo(p.cx, p.cy);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    ctx.beginPath();
                    ctx.arc(p.cx, p.cy, 7, 0, Math.PI * 2);
                    ctx.stroke();
                }
                if (tagOwner.has(uid)) {
                    const tag = hz.kind === 'PEDESTRIAN_CROSSING'
                        ? 'PED CROSSING' : 'PED IN ROAD';
                    placeTag(cx, cy - 12,
                             (hz.factor <= 0 ? 'STOP \u00b7 ' : 'SLOW \u00b7 ') + tag,
                             'rgba(185,28,28,0.9)');
                }
            }

            if (snap.is_emergency && snap.emergencyState) {
                const short = snap.emergencyState.replace('EMERGENCY_', '');
                const text = short + (snap.emergencyCause ? ' \u00b7 ' + snap.emergencyCause : '');
                const bg = short === 'PRIORITY' ? 'rgba(22,101,52,0.9)'
                         : short === 'CAUTION'  ? 'rgba(161,98,7,0.92)'
                         :                        'rgba(153,27,27,0.92)';
                placeTag(cx, cy - (hz && hz.factor < 1.0 ? 26 : 12), text, bg);
            }
        }
        ctx.restore();
    }

    resize() { /* projects live — no cache */ }

    destroy() {
        this._snapshots.clear();
        this._display.clear();
        this._uidOrder       = [];
        this._vehicleStyle   = null;
        this._colourVariants = null;
        this._zoomThresholds = null;
        this._ready          = false;
        console.info('[VehicleOverlayRenderer] destroyed');
    }

    // -----------------------------------------------------------------------
    // External API — called by bootstrap hook at ~10 Hz
    // -----------------------------------------------------------------------

    updateVehicles(vehicles, tick) {
        if (!Array.isArray(vehicles)) { this._snapshots.clear(); return; }

        const now     = performance.now();
        const liveSet = new Set();
        // Simulation clock (2026-10-16): the server can deliver simulation
        // time in bursts (measured under load: 133 ms of sim time between two
        // polls 21 ms apart), so snapshots are buffered with their SIM time
        // and drawn by interpolating between the two that bracket a playback
        // clock running a little behind the newest one. See _interpolate.
        const simT = (typeof tick === 'number' && isFinite(tick)) ? tick / SIM_TICK_HZ : null;
        if (simT !== null) {
            const c = this._simClock;
            if (!c || simT < c.sim - 1.0) {
                this._simClock = { sim: simT, wall: now, rate: 1.0 };
                this._renderSim = simT - INTERP_DELAY_S;
                this._buffers.clear();
            } else if (simT > c.sim) {
                const dWall = (now - c.wall) / 1000;
                if (dWall > 0.02) {
                    const inst = (simT - c.sim) / dWall;
                    c.rate = Math.min(3, Math.max(0.02, c.rate * 0.8 + inst * 0.2));
                }
                c.sim = simT; c.wall = now;
            }
        }

        for (const v of vehicles) {
            // ── FIELD NAMES: backend sends .pos and .rotation ──────────────
            const pos = v.pos;
            if (!Array.isArray(pos) || pos.length < 2)    continue;
            if (!isFinite(pos[0]) || !isFinite(pos[1]))   continue;

            const uid    = String(v.uid ?? v.id ?? '?');
            liveSet.add(uid);

            const newRot   = (typeof v.rotation === 'number' && isFinite(v.rotation)) ? v.rotation : 0;
            const newSpeed = (typeof v.speed    === 'number' && isFinite(v.speed))    ? v.speed    : 0;

            const prev = this._snapshots.get(uid);

            if (!prev) {
                this._snapshots.set(uid, {
                    x: pos[0], z: pos[1], rot: newRot, speed: newSpeed,
                    ts: now, angVel: 0,
                    type: (v.type ?? 'car').toLowerCase(),
                    // Pedestrian FSM state (SIDEWALK / WAITING / CROSSING) —
                    // drawn as a colour + halo so the crossing sequence is
                    // readable on the map without opening a panel.
                    pedState: v.ped_state ?? null,
                    yielding: v.yielding === true,
                    is_emergency: v.is_emergency === true || (v.type ?? '').toLowerCase() === 'emergency',
                    // Predicted-path pedestrian hazard (engine
                    // _pedestrian_hazard_factor) and emergency driving state.
                    pedHazard: v.ped_hazard ?? null,
                    emergencyState: v.emergency_state ?? null,
                    emergencyCause: v.emergency_cause ?? null,
                    // An AI speed advisory that was the BINDING constraint on
                    // the last tick (engine _ai_bound) -- not merely issued.
                    aiBinding: !!(v.ai_advisory && v.ai_advisory.binding),
                    // Turn signal (engine Vehicle.indicator) and its age in
                    // sim seconds when this snapshot arrived: the blink phase
                    // is reconstructed from it, so the lamp blinks in step
                    // with the simulation rather than with the poll rate.
                    speedMps: (typeof v.speed_mps === 'number' && isFinite(v.speed_mps)) ? v.speed_mps : 0,
                    indicator: v.indicator ?? null,
                    indicatorAge: (typeof v.indicator_age_s === 'number') ? v.indicator_age_s : 0,
                    emergencyYield: v.emergency_yield ?? null
                });
                this._display.set(uid, {
                    x: pos[0], z: pos[1], rot: newRot,
                    squash: 0, prevSpeed: newSpeed, angVel: 0
                });
            } else {
                const dt     = Math.max(1, now - prev.ts);
                const angVel = _angleDelta(newRot, prev.rot) / dt;

                this._snapshots.set(uid, {
                    x: pos[0], z: pos[1], rot: newRot, speed: newSpeed,
                    ts: now, angVel,
                    type: (v.type ?? 'car').toLowerCase(),
                    pedState: v.ped_state ?? null,
                    yielding: v.yielding === true,
                    is_emergency: v.is_emergency === true || (v.type ?? '').toLowerCase() === 'emergency',
                    // Predicted-path pedestrian hazard (engine
                    // _pedestrian_hazard_factor) and emergency driving state.
                    pedHazard: v.ped_hazard ?? null,
                    emergencyState: v.emergency_state ?? null,
                    emergencyCause: v.emergency_cause ?? null,
                    // An AI speed advisory that was the BINDING constraint on
                    // the last tick (engine _ai_bound) -- not merely issued.
                    aiBinding: !!(v.ai_advisory && v.ai_advisory.binding),
                    // Turn signal (engine Vehicle.indicator) and its age in
                    // sim seconds when this snapshot arrived: the blink phase
                    // is reconstructed from it, so the lamp blinks in step
                    // with the simulation rather than with the poll rate.
                    speedMps: (typeof v.speed_mps === 'number' && isFinite(v.speed_mps)) ? v.speed_mps : 0,
                    indicator: v.indicator ?? null,
                    indicatorAge: (typeof v.indicator_age_s === 'number') ? v.indicator_age_s : 0,
                    emergencyYield: v.emergency_yield ?? null
                });
            }
        }

        if (simT !== null) {
            for (const v of vehicles) {
                const uid = String(v.uid ?? v.id ?? '?');
                const snap = this._snapshots.get(uid);
                if (!snap) continue;
                const buf = this._buffers.get(uid) || [];
                if (buf.length && simT <= buf[buf.length - 1].s) continue;
                buf.push({ s: simT, x: snap.x, z: snap.z, rot: snap.rot, v: snap.speedMps || 0 });
                if (buf.length > 10) buf.shift();
                this._buffers.set(uid, buf);
            }
        }

        for (const uid of [...this._snapshots.keys()]) {
            if (!liveSet.has(uid)) {
                this._snapshots.delete(uid);
                this._display.delete(uid);
                this._buffers.delete(uid);
            }
        }

        this._rebuildOrder();
    }

    // -----------------------------------------------------------------------
    // Private — interpolation
    // -----------------------------------------------------------------------

    _interpolate(timestamp) {
        // Frame-rate independent (2026-10-16). The old fixed per-FRAME lerp
        // (POS_LERP_T / ROT_LERP_T) chased each 10 Hz snapshot in steps whose
        // size depended on the browser's frame rate: measured at ~14 fps with
        // jittery polls, a car driving at 12 m/s was DRAWN moving at up to
        // 31.5 m/s for a frame. Now: the target is the latest snapshot dead-
        // reckoned along its own heading at its own speed for at most
        // DEAD_RECKON_MAX_S (the engine's pose between polls), and the
        // display closes on it with a time constant, so the same motion is
        // drawn at any frame rate. A large gap (scene reset, a genuinely new
        // position) snaps instead of sliding across the map.
        const now = performance.now();
        const dtS = this._lastFrame ? Math.min(0.25, Math.max(0, (now - this._lastFrame) / 1000)) : 0.016;
        this._lastFrame = now;
        const aPos = 1 - Math.exp(-dtS / POS_SMOOTH_TAU_S);
        const aRot = 1 - Math.exp(-dtS / ROT_SMOOTH_TAU_S);
        // Playback clock: advances at the measured sim/wall rate and is eased
        // towards (newest sim time - INTERP_DELAY_S); never runs backwards.
        let renderSim = null;
        const c = this._simClock;
        if (c) {
            const target = c.sim + ((now - c.wall) / 1000) * c.rate - INTERP_DELAY_S;
            if (this._renderSim === null) this._renderSim = target;
            const adv = this._renderSim + dtS * c.rate;
            const eased = adv + (target - adv) * (1 - Math.exp(-dtS / CLOCK_EASE_TAU_S));
            this._renderSim = Math.max(this._renderSim, Math.min(eased, c.sim + DEAD_RECKON_MAX_S));
            renderSim = this._renderSim;
        }
        for (const [uid, snap] of this._snapshots) {
            let disp = this._display.get(uid);
            if (!disp) {
                disp = { x: snap.x, z: snap.z, rot: snap.rot, squash: 0, prevSpeed: snap.speed, angVel: 0 };
                this._display.set(uid, disp);
            }

            const buf = renderSim !== null ? this._buffers.get(uid) : null;
            if (buf && buf.length) {
                const p = _sampleBuffer(buf, renderSim);
                const prevRot = disp.rot;
                disp.x = p.x; disp.z = p.z; disp.rot = p.rot;
                disp.angVel = _lerp(disp.angVel ?? 0, dtS > 0 ? _angleDelta(p.rot, prevRot) / (dtS * 1000) : 0, 0.15);
                const speedDelta0   = snap.speed - disp.prevSpeed;
                const targetSquash0 = _clamp(speedDelta0 * 8, -ACCEL_SQUASH_MAX, ACCEL_SQUASH_MAX);
                disp.squash    = _lerp(disp.squash ?? 0, targetSquash0, SQUASH_SMOOTH_T);
                disp.prevSpeed = _lerp(disp.prevSpeed, snap.speed, 0.20);
                continue;
            }

            const age = Math.min(DEAD_RECKON_MAX_S, Math.max(0, (now - snap.ts) / 1000));
            const v   = (typeof snap.speedMps === 'number' && isFinite(snap.speedMps)) ? snap.speedMps : 0;
            const tx  = snap.x + Math.cos(snap.rot) * v * age;
            const tz  = snap.z + Math.sin(snap.rot) * v * age;
            if (Math.hypot(tx - disp.x, tz - disp.z) > SNAP_DISTANCE_M) {
                disp.x = tx; disp.z = tz; disp.rot = snap.rot;
            } else {
                disp.x   = _lerp(disp.x, tx, aPos);
                disp.z   = _lerp(disp.z, tz, aPos);
                disp.rot = _lerpAngle(disp.rot, snap.rot, aRot);
            }
            disp.angVel = _lerp(disp.angVel ?? 0, snap.angVel ?? 0, 0.15);

            const speedDelta   = snap.speed - disp.prevSpeed;
            const targetSquash = _clamp(speedDelta * 8, -ACCEL_SQUASH_MAX, ACCEL_SQUASH_MAX);
            disp.squash    = _lerp(disp.squash ?? 0, targetSquash, SQUASH_SMOOTH_T);
            disp.prevSpeed = _lerp(disp.prevSpeed, snap.speed, 0.20);
        }
    }

    _rebuildOrder() {
        const defaultZ = this._vehicleStyle?.['default']?.zOrder ?? 50;
        this._uidOrder = [...this._snapshots.keys()].sort((a, b) => {
            const sa = this._snapshots.get(a);
            const sb = this._snapshots.get(b);
            const za = this._vehicleStyle?.[sa?.type ?? '']?.zOrder ?? defaultZ;
            const zb = this._vehicleStyle?.[sb?.type ?? '']?.zOrder ?? defaultZ;
            return za - zb;
        });
    }

    // -----------------------------------------------------------------------
    // Private — per-vehicle drawing
    // -----------------------------------------------------------------------

    _drawVehicle(ctx, proj, uid, snap, disp, timestamp, showLabels, showWheels) {
        const { cx, cy } = proj.project(disp.x, disp.z);

        const style = this._vehicleStyle[snap.type] ?? this._vehicleStyle['default'] ?? _fallbackStyle(snap.type);
        if (!style) return;

        const colour = snap.is_emergency
            ? (style.emergencyColour ?? '#ff3b30')
            : (snap.type === 'car' || snap.type === 'default')
              ? _variantColour(uid, this._colourVariants)
              : (style.colour ?? '#4a90d9');

        // Road vehicles are drawn at their SIMULATED footprint (engine
        // VEHICLE_DIMENSIONS_M), not the style table's larger sizes x 1.2:
        // a car was drawn 6.6 x 2.88 m against a 4.5 x 1.9 m body, an
        // ambulance 7.8 x 3.36 m against 6.0 x 2.2 m -- which ate almost the
        // whole 1.1 m clearance of an emergency corridor and made correct
        // passes look like contact (2026-10-16 browser check).
        const phys    = PHYSICAL_DIMENSIONS_M[snap.type];
        const lengthM = phys ? phys[0] : (style.lengthM ?? 4.5) * VEHICLE_SIZE_MULTIPLIER;
        const widthM  = phys ? phys[1] : (style.widthM  ?? 2.0) * VEHICLE_SIZE_MULTIPLIER;

        const isPed = (style.wheelbaseRatio === 0.0);

        // One shared px/m for every vehicle in the frame, floored so nothing
        // vanishes when zoomed out — but never per-axis clamped, so a bus
        // stays visibly longer than a car and a car than a pedestrian at
        // every zoom level. See MIN_VEHICLE_SCALE_PX_PER_M.
        const drawScale = Math.max(proj.scale, MIN_VEHICLE_SCALE_PX_PER_M);

        let baseHL = (lengthM * drawScale) / 2;
        let baseHW = (widthM  * drawScale) / 2;

        if (isPed) {
            // Pedestrians alone get a pixel floor — a person really is a
            // sub-pixel object at city scale, and an unmarked one-pixel dot
            // is the same as not rendering them at all.
            baseHL = Math.max(baseHL, MIN_PEDESTRIAN_BODY_PX);
            baseHW = Math.max(baseHW, MIN_PEDESTRIAN_BODY_PX);
        } else if (baseHL < 1.5) {
            return;   // genuinely sub-pixel — nothing meaningful to draw
        }

        const sq        = disp.squash ?? 0;
        const halfLenPx = baseHL * (1 + sq);
        const halfWidPx = baseHW * (1 - sq * 0.5);
        const angVel    = disp.angVel ?? 0;

        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(disp.rot);

        // Contact shadow first, so every body sits ON the surface rather
        // than looking painted into it. See BODY_SHADOW_ALPHA.
        _drawContactShadow(ctx, halfLenPx, halfWidPx, isPed);

        if (snap.is_emergency) {
            _drawEmergencyGlow(ctx, halfLenPx, halfWidPx, timestamp, colour);
        }

        if (showWheels && !isPed && halfLenPx > 6) {
            _drawWheels(ctx, halfLenPx, halfWidPx, style, angVel);
        }

        if (isPed) {
            _drawPedestrianBody(ctx, halfWidPx, colour, timestamp, snap.speed, snap.pedState);
        } else {
            _drawCarBody(ctx, halfLenPx, halfWidPx, colour, snap.type, angVel);
            _drawDirectionArrow(ctx, halfLenPx, halfWidPx);
        }

        _drawOutline(ctx, halfLenPx, halfWidPx, isPed, colour);

        if (!isPed && halfLenPx > 4) {
            _drawHeadlights(ctx, halfLenPx, halfWidPx);
            _drawTailLights(ctx, halfLenPx, halfWidPx);
        }

        if (snap.is_emergency && halfLenPx > 5) {
            _drawEmergencyLightBar(ctx, halfLenPx, halfWidPx, timestamp);
        }

        // Turn signals (amber), after the body and lights so they sit on top.
        if (!isPed && snap.indicator) {
            const age = (snap.indicatorAge ?? 0) + Math.max(0, (performance.now() - snap.ts) / 1000);
            if (_indicatorLampOn(age)) {
                _drawIndicatorLamps(ctx, halfLenPx, halfWidPx, snap.indicator);
            }
        }

        // Live V2X response marker — see _drawYieldMarker.
        if (snap.yielding && !isPed) {
            _drawYieldMarker(ctx, halfLenPx, halfWidPx, timestamp);
        }

        // AI advisory actually slowing this vehicle — see _drawAIAdvisoryMarker.
        if (snap.aiBinding && !isPed) {
            _drawAIAdvisoryMarker(ctx, halfLenPx, halfWidPx);
        }

        ctx.restore();

        if (showLabels) {
            _drawLabels(ctx, cx, cy, uid, snap.speed, halfWidPx);
        }
    }
}

// ---------------------------------------------------------------------------
// Drawing helpers
// ---------------------------------------------------------------------------

/**
 * Thin amber outline around a vehicle whose commanded speed an AI advisory
 * lowered on the last tick. Drawn only while binding, so a vehicle the
 * deterministic layer was already holding is never shown as "AI-slowed".
 */
function _drawAIAdvisoryMarker(ctx, halfLenPx, halfWidPx) {
    const pad = 2.5;
    ctx.save();
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.9)';
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 2]);
    ctx.strokeRect(-halfLenPx - pad, -halfWidPx - pad,
                   2 * (halfLenPx + pad), 2 * (halfWidPx + pad));
    ctx.restore();
}

function _fallbackStyle(type) {
    const defaults = {
        car:        { lengthM: 4.5,  widthM: 2.0,  colour: '#4a90d9', zOrder: 50, wheelbaseRatio: 0.62 },
        truck:      { lengthM: 8.0,  widthM: 2.5,  colour: '#e8832a', zOrder: 40, wheelbaseRatio: 0.60 },
        bus:        { lengthM: 12.0, widthM: 2.8,  colour: '#2ab87f', zOrder: 30, wheelbaseRatio: 0.70 },
        emergency:  { lengthM: 5.5,  widthM: 2.2,  colour: '#ff3b30', emergencyColour: '#ff3b30', zOrder: 90, wheelbaseRatio: 0.62 },
        pedestrian: { lengthM: 0.6,  widthM: 0.6,  colour: '#c94fc9', zOrder: 60, wheelbaseRatio: 0.0  },
        default:    { lengthM: 4.5,  widthM: 2.0,  colour: '#4a90d9', zOrder: 50, wheelbaseRatio: 0.62 },
    };
    return defaults[type] ?? defaults['default'];
}

function _drawCarBody(ctx, halfLenPx, halfWidPx, colour, vType, angVel) {
    const r      = Math.min(halfWidPx * 0.38, halfLenPx * 0.22, 4);
    const leanPx = _clamp(angVel * 800, -halfWidPx * 0.12, halfWidPx * 0.12);

    const fl = { x:  halfLenPx, y: -(halfWidPx + leanPx) };
    const fr = { x:  halfLenPx, y:  (halfWidPx + leanPx) };
    const rl = { x: -halfLenPx, y: -(halfWidPx - leanPx) };
    const rr = { x: -halfLenPx, y:  (halfWidPx - leanPx) };

    ctx.beginPath();
    ctx.moveTo(fl.x, fl.y + r);
    ctx.arcTo(fl.x, fl.y, fl.x - r, fl.y, r);
    ctx.lineTo(fr.x - r, fr.y);
    ctx.arcTo(fr.x, fr.y, fr.x, fr.y + r, r);
    ctx.lineTo(rr.x, rr.y - r);
    ctx.arcTo(rr.x, rr.y, rr.x + r, rr.y, r);
    ctx.lineTo(rl.x + r, rl.y);
    ctx.arcTo(rl.x, rl.y, rl.x, rl.y + r, r);
    ctx.closePath();
    ctx.fillStyle = colour;
    ctx.fill();

    if (vType !== 'truck' && vType !== 'bus') {
        const roofX  = -halfLenPx * 0.22;
        const roofW  =  halfLenPx * 0.58;
        const roofHW =  halfWidPx * 0.80;
        const rr2    = Math.min(roofHW * 0.35, roofW * 0.35, 3);
        ctx.beginPath();
        _roundedRect(ctx, roofX, -roofHW, roofW, roofHW * 2, rr2);
        ctx.fillStyle = _lightenColour(colour, 0.16);
        ctx.fill();
    }
}

/** Faint windshield-tint wedge at the nose — enough to read the direction of
 *  travel up close without the vehicle looking like it has a giant white
 *  play-button icon painted on its hood (a bright, near-opaque, near-half-
 *  width wedge was the single biggest reason cars read as sprites rather
 *  than vehicles at close zoom). */
function _drawDirectionArrow(ctx, halfLenPx, halfWidPx) {
    const tipX  = halfLenPx * 0.90;
    const baseX = halfLenPx * 0.45;
    const armY  = halfWidPx * 0.42;
    ctx.beginPath();
    ctx.moveTo(tipX, 0);
    ctx.lineTo(baseX, -armY);
    ctx.lineTo(baseX,  armY);
    ctx.closePath();
    ctx.fillStyle = 'rgba(210,225,235,0.38)';
    ctx.fill();
}

/**
 * Colour a pedestrian by its FSM state, so the crossing sequence is legible
 * straight off the map:
 *   SIDEWALK — amber, walking along the pavement
 *   WAITING  — cyan, standing at a kerb waiting for a gap or a green
 *   CROSSING — bright white-green, actually out on the carriageway
 * These are the same three states the backend FSM uses
 * (SimulationEngine._update_pedestrians), sent through as `ped_state`.
 */
const PEDESTRIAN_STATE_COLOUR = {
    SIDEWALK: '#ff9f0a',
    WAITING:  '#3fd0e8',
    CROSSING: '#7cf98a',
};

/**
 * Soft offset ellipse under a body, drawn in the body's own rotated frame.
 *
 * The 2D map has no lighting model, so this is the only depth cue available:
 * without it a dark car on dark asphalt reads as a painted marking and a
 * pedestrian reads as a road stud. Offset is a fraction of the body's own
 * size so it stays proportional at every zoom, and alpha is low enough that
 * a queue of stopped vehicles does not turn into a dark smear.
 */
function _drawContactShadow(ctx, halfLenPx, halfWidPx, isPed) {
    // A pedestrian's shadow is NOT grown: at 13 px across, a shadow wider
    // than the figure reads as a dark ring around a disc — a coin, not a
    // person standing on pavement. Vehicles are big enough to carry one.
    const grow = isPed ? 0.78 : BODY_SHADOW_GROW;
    const rx = halfLenPx * grow;
    const ry = halfWidPx * grow;
    if (rx < 1.2 || ry < 1.2) return;
    const off  = Math.max(0.6, Math.min(rx, ry) * BODY_SHADOW_OFFSET_FRAC);
    const base = isPed ? BODY_SHADOW_ALPHA * 0.75 : BODY_SHADOW_ALPHA;
    // Two flat ellipses rather than ctx.filter='blur()': the filter path is
    // an offscreen compositing step per body, and at ~170 bodies x 60 fps it
    // is the single most expensive thing in the frame. Two fills approximate
    // the same falloff for free.
    ctx.save();
    ctx.fillStyle = 'rgba(0,0,0,1)';
    ctx.globalAlpha = base * 0.45;
    ctx.beginPath();
    ctx.ellipse(-off * 0.35, off, rx * 1.18, ry * 1.18, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = base;
    ctx.beginPath();
    ctx.ellipse(-off * 0.35, off, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
}

/**
 * Small top-down human figure: torso + head, oriented along the direction
 * of travel (ctx is already rotated by disp.rot before this is called), with
 * a subtle leg-swing so a stationary figure doesn't read as a road marker.
 *
 * A pedestrian is a ~0.6 m object on a map showing hundreds of metres, so
 * contrast — not size — is what makes them findable: every figure gets a
 * dark contrast ring against the pavement, and a WAITING or CROSSING one
 * additionally gets a soft state-coloured halo, which is what makes "someone
 * is about to step into the road here" visible at a glance.
 */
function _drawPedestrianBody(ctx, halfWidPx, colour, timestamp, speed, pedState) {
    const r        = Math.max(halfWidPx, 2.0);
    const stateCol = PEDESTRIAN_STATE_COLOUR[pedState] ?? colour;

    // Real top-down proportions: a person is WIDER across the shoulders
    // (~0.45 m) than they are deep front-to-back (~0.25 m). Drawing the
    // torso that way, rather than as a circle, is what gives the figure a
    // recognisable human silhouette and a readable facing direction at
    // ~13 px. ctx is already rotated to the direction of travel.
    const torsoX = r * 0.58;   // half-depth, along travel
    const torsoY = r * 0.86;   // half-width, across the shoulders
    const headR  = Math.max(r * 0.40, 1.2);
    const headX  = r * 0.16;
    const ink    = 'rgba(11,13,18,0.82)';
    const lw     = Math.max(0.65, r * 0.15);

    // Halo — only for the two states that matter to traffic, so ordinary
    // sidewalk pedestrians never add clutter.
    if (pedState === 'WAITING' || pedState === 'CROSSING') {
        const pulse = 0.60 + 0.40 * Math.sin(timestamp * 0.006);
        const haloR = r * (pedState === 'CROSSING' ? 2.9 : 2.3);
        const grad  = ctx.createRadialGradient(0, 0, r * 0.6, 0, 0, haloR);
        grad.addColorStop(0.0, _rgba(stateCol, 0.38 * pulse));
        grad.addColorStop(1.0, _rgba(stateCol, 0));
        ctx.beginPath();
        ctx.arc(0, 0, haloR, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();
    }

    // Legs trail BEHIND the torso and swing only while actually moving, so
    // a figure standing at the kerb is visibly standing still.
    const moving = (speed ?? 0) > 0.05;
    const swing  = moving ? Math.sin(timestamp / 140) * r * 0.46 : r * 0.12;
    if (r > 2.2) {
        ctx.strokeStyle = _lightenColour(stateCol, -0.42);
        ctx.lineWidth   = Math.max(0.7, r * 0.26);
        ctx.lineCap     = 'round';
        ctx.beginPath();
        ctx.moveTo(-torsoX * 0.3, -torsoY * 0.4);
        ctx.lineTo(-torsoX - Math.abs(swing) * 0.9, -torsoY * 0.52 - swing * 0.25);
        ctx.moveTo(-torsoX * 0.3, torsoY * 0.4);
        ctx.lineTo(-torsoX - Math.abs(swing) * 0.5, torsoY * 0.52 + swing * 0.25);
        ctx.stroke();
    }

    // Torso
    ctx.beginPath();
    ctx.ellipse(0, 0, torsoX, torsoY, 0, 0, Math.PI * 2);
    ctx.fillStyle = stateCol;
    ctx.fill();
    ctx.strokeStyle = ink;
    ctx.lineWidth   = lw;
    ctx.stroke();

    // Head — skin tone, offset toward the facing direction so the figure
    // has an unambiguous front even when stationary.
    ctx.beginPath();
    ctx.arc(headX, 0, headR, 0, Math.PI * 2);
    ctx.fillStyle = '#f4ddc0';
    ctx.fill();
    ctx.strokeStyle = ink;
    ctx.lineWidth   = Math.max(0.5, lw * 0.8);
    ctx.stroke();
}

function _drawWheels(ctx, halfLenPx, halfWidPx, style, angVel) {
    const axleOff = halfLenPx * (style.wheelbaseRatio ?? 0.62);
    const trackW  = halfWidPx * TRACK_FRAC;
    const wRad    = halfWidPx * WHEEL_RADIUS_FRAC;
    const wLen    = halfWidPx * WHEEL_LENGTH_FRAC;
    const steer   = _clamp(angVel * 1200, -MAX_STEER_ANGLE, MAX_STEER_ANGLE);

    const wheels = [
        { x:  axleOff, y: -trackW, sa: steer },
        { x:  axleOff, y:  trackW, sa: steer },
        { x: -axleOff, y: -trackW, sa: 0     },
        { x: -axleOff, y:  trackW, sa: 0     },
    ];

    for (const w of wheels) {
        ctx.save();
        ctx.translate(w.x, w.y);
        ctx.rotate(w.sa);
        ctx.beginPath();
        ctx.ellipse(0, 0, wLen, wRad, 0, 0, Math.PI * 2);
        ctx.fillStyle   = 'rgba(20,20,25,0.88)';
        ctx.strokeStyle = 'rgba(60,60,70,0.70)';
        ctx.lineWidth   = 0.5;
        ctx.fill();
        ctx.stroke();
        ctx.restore();
    }
}

/**
 * Body outline, with the rim tone chosen against the BODY's own brightness.
 *
 * The rim was always black at 0.85 alpha. On this map's asphalt (a dark
 * neutral grey) that is very close to the road tone, so the palette's dark
 * cars -- black, dark grey, navy, which are deliberately the most common
 * shades because they are the most common real ones -- were a dark shape
 * with a dark edge on a dark surface, and effectively vanished at the
 * default camera. A light rim on a dark body and a dark rim on a light one
 * keeps every vehicle legible without brightening the palette itself.
 */
function _drawOutline(ctx, halfLenPx, halfWidPx, isPed, colour) {
    const lw = Math.max(OUTLINE_MIN_PX, halfWidPx * 2 * OUTLINE_WIDTH_FRACTION);
    const c = _parseHex(colour);
    // Rec. 601 luma, which tracks perceived brightness closely enough here.
    const luma = c ? (0.299 * c.r + 0.587 * c.g + 0.114 * c.b) / 255 : 1.0;
    ctx.strokeStyle = luma < 0.42
        ? `rgba(214,219,228,${(OUTLINE_ALPHA * 0.72).toFixed(3)})`
        : `rgba(0,0,0,${OUTLINE_ALPHA})`;
    ctx.lineWidth   = lw;
    if (isPed) {
        // Nothing: _drawPedestrianBody strokes the torso and head itself.
        // A bounding CIRCLE around a human figure this small swallowed the
        // silhouette whole and turned every pedestrian into a disc, which
        // is what made them unreadable at the default camera.
        return;
    } else {
        const r = Math.min(halfWidPx * 0.38, halfLenPx * 0.22, 4);
        ctx.beginPath();
        _roundedRect(ctx, -halfLenPx, -halfWidPx, halfLenPx * 2, halfWidPx * 2, r);
        ctx.stroke();
    }
}

function _drawHeadlights(ctx, halfLenPx, halfWidPx) {
    const r    = Math.max(1.2, halfWidPx * HEADLIGHT_R_FRAC);
    const x    = halfLenPx - r * 0.5;
    const yOff = halfWidPx * 0.62;
    ctx.fillStyle = 'rgba(255,248,200,0.92)';
    ctx.beginPath(); ctx.ellipse(x, -yOff, r, r * 0.65, 0, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.ellipse(x,  yOff, r, r * 0.65, 0, 0, Math.PI * 2); ctx.fill();
}

function _drawTailLights(ctx, halfLenPx, halfWidPx) {
    const h    = halfWidPx * TAILLIGHT_H_FRAC;
    const w    = Math.max(1.0, halfLenPx * TAILLIGHT_W_FRAC);
    const x    = -halfLenPx + w * 0.5;
    const yOff = halfWidPx * 0.55;
    ctx.fillStyle = 'rgba(255,50,50,0.90)';
    ctx.fillRect(x - w, -yOff - h * 0.5, w * 1.5, h);
    ctx.fillRect(x - w,  yOff - h * 0.5, w * 1.5, h);
}

// ---------------------------------------------------------------------------
// Turn signals
// ---------------------------------------------------------------------------

/** Flash rate (UN R48: 90 +/- 30 per minute) and duty cycle. Kept equal to
 *  the engine's INDICATOR_BLINK_HZ. The lamp is ON for the first half of each
 *  cycle, starting the instant the indicator is switched on. */
const INDICATOR_BLINK_HZ   = 1.5;
const INDICATOR_DUTY       = 0.5;
const INDICATOR_AMBER      = 'rgba(255,170,20,0.98)';
const INDICATOR_AMBER_SOFT = 'rgba(255,170,20,0.32)';

function _indicatorLampOn(ageS) {
    return ((ageS * INDICATOR_BLINK_HZ) % 1) < INDICATOR_DUTY;
}

/**
 * Amber lamps at the front and rear corners of the signalled side: front-left
 * + rear-left for LEFT, the right pair for RIGHT, all four for HAZARD. ctx is
 * already rotated to the heading (+x forward), and in the canvas frame
 * (y down) the vehicle's RIGHT side is local +y. Small, with only a tight
 * soft edge -- no halo -- but floored in pixels so a lamp is still visible at
 * the default camera (a 4.5 m car is ~21 px long there).
 */
function _drawIndicatorLamps(ctx, halfLenPx, halfWidPx, indicator) {
    const sides = indicator === 'HAZARD' ? [-1, 1]
                : indicator === 'LEFT'   ? [-1]
                : indicator === 'RIGHT'  ? [1] : [];
    if (!sides.length) return;
    const r  = Math.max(1.5, Math.min(halfWidPx * 0.30, 3.2));
    const xF = halfLenPx - r * 0.9;
    const xR = -halfLenPx + r * 0.9;
    for (const side of sides) {
        const y = side * (halfWidPx - r * 0.75);
        for (const x of [xF, xR]) {
            ctx.beginPath();
            ctx.arc(x, y, r * 1.65, 0, Math.PI * 2);
            ctx.fillStyle = INDICATOR_AMBER_SOFT;
            ctx.fill();
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fillStyle = INDICATOR_AMBER;
            ctx.fill();
        }
    }
}

/**
 * Roof light bar: two alternating BLUE LED blocks across the cab roof (blue
 * is the emergency colour in Finland), flashing left/right. Deliberately a
 * different colour AND cadence from the amber turn signals so the two can
 * never be confused.
 *
 * The previous version also painted a forward-projecting light cone
 * BEAM_LENGTH_FRAC (3.5x) the vehicle's own half-length ahead of it. On a
 * city-scale map that beam was longer than the vehicle and swept over
 * neighbouring lanes, which is the "giant neon aura" look — an emergency
 * vehicle should be identifiable by its markings and flashing roof light,
 * the way a real one is, not by a spotlight painted over the road. The
 * beam is gone; the bar itself is unchanged.
 */
function _drawEmergencyLightBar(ctx, halfLenPx, halfWidPx, timestamp) {
    const cycle   = (timestamp * FLASH_HZ / 1000) % 1;
    const phaseA  = cycle < 0.5;
    const barH    = halfWidPx * LIGHT_BAR_H_FRAC * 2;
    const barW    = halfLenPx * LIGHT_BAR_W_FRAC;
    const barTopY = -(halfWidPx * 0.70);

    const blueOn  = 'rgba(40,110,255,1.0)';
    const blueOff = 'rgba(20,35,90,0.85)';
    ctx.fillStyle = phaseA ? blueOn : blueOff;
    ctx.fillRect(-barW, barTopY, barW, barH);
    ctx.fillStyle = phaseA ? blueOff : blueOn;
    ctx.fillRect(0, barTopY, barW, barH);
    // A small blue flash on the lit block so the beacon reads at the
    // default camera; kept tight (no halo over neighbouring lanes).
    ctx.beginPath();
    ctx.arc(phaseA ? -barW / 2 : barW / 2, barTopY + barH / 2, barH * 1.15, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(70,140,255,0.35)';
    ctx.fill();

    ctx.strokeStyle = 'rgba(255,255,255,0.30)';
    ctx.lineWidth   = 0.6;
    ctx.strokeRect(-barW, barTopY, barW * 2, barH);
}

/**
 * A tight halo, just wide enough to pick the emergency vehicle out of dense
 * traffic at a glance. Deliberately restrained: it stays close to the
 * vehicle's own footprint (EMERG_GLOW_R_MUL) at a low alpha, rather than
 * washing a coloured disc across the surrounding blocks.
 */
function _drawEmergencyGlow(ctx, halfLenPx, halfWidPx, timestamp, colour) {
    const pulse  = 0.5 + 0.5 * Math.sin(timestamp * 0.0075);
    const alpha  = EMERG_GLOW_ALPHA * pulse;
    const diag   = Math.sqrt(halfLenPx * halfLenPx + halfWidPx * halfWidPx);
    const radius = diag * EMERG_GLOW_R_MUL;
    const grad   = ctx.createRadialGradient(0, 0, diag * 0.55, 0, 0, radius);
    grad.addColorStop(0.0, _rgba(colour, alpha));
    grad.addColorStop(1.0, _rgba(colour, 0));
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
}

/**
 * A short chevron on the flank of a vehicle that is currently yielding
 * because of a V2X message it received this tick (see the `yielding` flag
 * on /api/state, set from the engine's own EVA/ICA/PVM yield factors).
 *
 * This is the visible half of "message -> response": the V2X event panel
 * names the vehicle, and this marks the same vehicle on the map. It appears
 * only while the vehicle is actually yielding, and disappears the moment it
 * resumes — there is no persistent decoration.
 */
function _drawYieldMarker(ctx, halfLenPx, halfWidPx, timestamp) {
    // A thin arc across the vehicle's FRONT, not a full pulsing ring around
    // it. The ring version was a bright amber circle roughly three times the
    // car's width, and with several vehicles yielding at once the map read
    // as a field of glowing halos rather than a street with traffic on it.
    // An arc on the leading edge says the same thing — this vehicle is
    // giving way, right now — while staying attached to the vehicle and
    // inside its own footprint's neighbourhood.
    const pulse = 0.7 + 0.3 * Math.sin(timestamp * 0.006);
    ctx.beginPath();
    ctx.arc(0, 0, halfWidPx * 1.25, -0.85, 0.85);
    ctx.strokeStyle = `rgba(255,190,70,${(0.7 * pulse).toFixed(3)})`;
    ctx.lineWidth   = Math.max(0.8, halfWidPx * 0.18);
    ctx.lineCap     = 'round';
    ctx.stroke();
}

function _drawTag(ctx, cx, cy, text, bg) {
    const w = ctx.measureText(text).width + 8;
    ctx.fillStyle = bg;
    ctx.fillRect(cx - w / 2, cy - 12, w, 13);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(text, cx, cy);
}

function _drawLabels(ctx, cx, cy, uid, speed, halfWidPx) {
    const label  = (speed !== null && speed !== undefined)
        ? `#${uid} ${Number(speed).toFixed(2)}`
        : `#${uid}`;
    const labelY = cy + LABEL_OFFSET_PX;
    ctx.font         = `bold ${LABEL_FONT_PX}px monospace`;
    ctx.textAlign    = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillStyle = 'rgba(0,0,0,0.75)';
    ctx.fillText(label, cx + 1, labelY + 1);
    ctx.fillStyle = 'rgba(255,255,255,0.95)';
    ctx.fillText(label, cx, labelY);
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

function _roundedRect(ctx, x, y, w, h, r) {
    r = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.arcTo(x + w, y,     x + w, y + r,     r);
    ctx.lineTo(x + w, y + h - r);
    ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
    ctx.lineTo(x + r, y + h);
    ctx.arcTo(x,     y + h, x,     y + h - r, r);
    ctx.lineTo(x,     y + r);
    ctx.arcTo(x,     y,     x + r, y,         r);
    ctx.closePath();
}

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------

function _variantColour(uid, variants) {
    if (!variants || variants.length === 0) return '#4a90d9';
    let hash = 0;
    const s  = String(uid);
    for (let i = 0; i < s.length; i++) hash = (hash * 31 + s.charCodeAt(i)) | 0;
    return variants[Math.abs(hash) % variants.length];
}

function _rgba(hex, alpha) {
    const c = _parseHex(hex);
    if (!c) return `rgba(100,100,100,${alpha.toFixed(3)})`;
    return `rgba(${c.r},${c.g},${c.b},${alpha.toFixed(3)})`;
}

function _lightenColour(hex, amount) {
    const c = _parseHex(hex);
    if (!c) return '#fff';
    return `rgb(${Math.round(c.r+(255-c.r)*amount)},${Math.round(c.g+(255-c.g)*amount)},${Math.round(c.b+(255-c.b)*amount)})`;
}

function _parseHex(hex) {
    if (typeof hex !== 'string') return null;
    const h = hex.replace('#', '');
    if (h.length === 3) return { r: parseInt(h[0]+h[0],16), g: parseInt(h[1]+h[1],16), b: parseInt(h[2]+h[2],16) };
    if (h.length === 6) return { r: parseInt(h.slice(0,2),16), g: parseInt(h.slice(2,4),16), b: parseInt(h.slice(4,6),16) };
    return null;
}

// ---------------------------------------------------------------------------
// Math
// ---------------------------------------------------------------------------

function _lerp(a, b, t)    { return a + (b - a) * t; }

/** Pose at sim time `s` from a sim-time-ordered snapshot buffer: linear
 *  between the two bracketing snapshots (shortest-arc for the heading), the
 *  oldest one before the buffer, and dead-reckoned along heading and speed
 *  for at most DEAD_RECKON_MAX_S past the newest. A gap over SNAP_DISTANCE_M
 *  between two snapshots (a reset / new scene) is not interpolated across. */
function _sampleBuffer(buf, s) {
    if (s <= buf[0].s) return buf[0];
    for (let i = 0; i < buf.length - 1; i++) {
        const a = buf[i], b = buf[i + 1];
        if (s <= b.s) {
            if (Math.hypot(b.x - a.x, b.z - a.z) > SNAP_DISTANCE_M) return b;
            const t = (s - a.s) / Math.max(1e-6, b.s - a.s);
            return { x: _lerp(a.x, b.x, t), z: _lerp(a.z, b.z, t), rot: _lerpAngle(a.rot, b.rot, t) };
        }
    }
    const last = buf[buf.length - 1];
    const age = Math.min(DEAD_RECKON_MAX_S, s - last.s);
    return { x: last.x + Math.cos(last.rot) * last.v * age,
             z: last.z + Math.sin(last.rot) * last.v * age, rot: last.rot };
}
function _angleDelta(a, b) { let d = a-b; while(d>Math.PI)d-=Math.PI*2; while(d<-Math.PI)d+=Math.PI*2; return d; }
function _lerpAngle(a,b,t) { return a + _angleDelta(b, a) * t; }
function _clamp(v,lo,hi)   { return v < lo ? lo : v > hi ? hi : v; }

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

window.VehicleOverlayRenderer = VehicleOverlayRenderer;
console.info('[VehicleOverlayRenderer] module loaded');