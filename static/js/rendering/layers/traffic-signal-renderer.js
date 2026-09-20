/**
 * @file traffic-signal-renderer.js
 * @description Renders intersection pavement geometry and traffic signal
 * poles/housings/active phase lights.
 *
 * Geometry is derived entirely from existing road/intersection data — no
 * new backend fields are required:
 *   - For each known intersection, the two roads whose geometry actually
 *     passes through its position are found by proximity, giving each
 *     crossing's true width and orientation on both axes.
 *   - Any other place two roads geometrically cross but have no
 *     intersection entity (e.g. a partial grid where the corner junction
 *     was never modelled) is also detected, purely from road geometry, and
 *     drawn as a plain unsignalized pavement box — so the road network
 *     reads as a complete grid instead of stopping short at one corner.
 *
 * Draws:
 *   - A rotated, rounded-rect pavement box sized to the two crossing roads
 *     (real intersection geometry + turning-area curb radius), instead of
 *     a generic circular glow
 *   - One signal housing per controlled approach (not one housing centred
 *     on the junction), so light position corresponds to the approach it
 *     governs — still driven by the same single per-intersection signal
 *     state as before; only placement changed, not signal logic
 *   - Vertical pole from ground to housing, three phase lights per housing
 *
 * @module rendering/layers/traffic-signal-renderer
 */

'use strict';

const LIGHT_RADIUS_M  = 1.0;
const MIN_LIGHT_PX    = 7.0;   // pixel floor so signal housings stay readable at any zoom
const INTERSECTION_PAD_MIN_PX = 22;
const INTERSECTION_PAD_M      = 16;
/** Pole height in metres (visual only — 2D top-down approximation). */
const POLE_HEIGHT_M   = 5.0;
const POLE_WIDTH_M    = 0.25;

/** Max distance (metres) from an intersection's declared position to a
 *  road's centreline for that road to be considered "through" it. */
const ROAD_SEARCH_TOL_M   = 8;
/** Geometric road/road crossings within this distance of a known
 *  intersection are treated as the same junction, not a separate one. */
const CROSSING_DEDUP_TOL_M = 20;
/** Minimum on-screen size of the intersection pavement box, in pixels. */
const BOX_MIN_PX          = 10;
/** Corner curb radius as a fraction of the box's shorter side. */
const BOX_CORNER_FRACTION = 0.16;
/** Extra clearance beyond the box edge for signal-housing placement. */
const APPROACH_MARGIN_M   = 3.5;

class TrafficSignalRenderer {

    constructor(network, supplement) {
        this._network   = network ?? {};
        this._style     = null;
        this._ready     = false;
        this._crossings = [];
        console.info('[TrafficSignalRenderer] constructed');
    }

    initialize(ctx, projector, network, supplement) {
        this._network = network ?? this._network;
        this._style   = window.RENDER_CONSTANTS?.SIGNAL_STYLE
                     ?? window.SIGNAL_STYLE
                     ?? _FALLBACK_SIGNAL_STYLE;
        this._crossings = _computeCrossings(this._network);
        this._ready   = true;
        console.info('[TrafficSignalRenderer] initialized —',
            (this._network.signals?.length ?? 0), 'signals,',
            this._crossings.length, 'intersection boxes',
            `(${this._crossings.filter(c => c.signalized).length} signalized)`);
    }

    render(ctx, projector, timestamp) {
        if (!this._ready) return;

        const signals      = this._network?.signals ?? [];
        const intersections = this._network?.intersections ?? [];
        const crossings     = this._crossings ?? [];
        if (signals.length === 0 && intersections.length === 0) return;

        const lightPx = Math.max(projector.metresToPixels(LIGHT_RADIUS_M), MIN_LIGHT_PX);
        const derivedIds = new Set(crossings.filter(c => c.intersection).map(c => c.intersection.id));
        const signalsById = new Map(signals.map(s => [s.id, s]));

        ctx.save();

        // Pass 1 — pavement boxes for every real and derived crossing.
        for (const c of crossings) {
            this._drawIntersectionBox(ctx, projector, c);
        }
        // Fallback — any intersection whose two roads couldn't be resolved
        // still gets the legacy circular pad so nothing silently vanishes.
        for (const ix of intersections) {
            if (derivedIds.has(ix.id)) continue;
            this._drawLegacyPad(ctx, projector, ix);
        }

        // Pass 2 — one signal housing per controlled approach. Each approach
        // is matched to the signal for ITS OWN group (NS/EW), derived from
        // the physical orientation of the road it sits on — not a single
        // shared signal for the whole intersection — so opposite approaches
        // can show different colours.
        for (const c of crossings) {
            if (!c.signalized || !c.intersection?.signalId) continue;
            const signalNS = signalsById.get(`${c.intersection.signalId}_NS`);
            const signalEW = signalsById.get(`${c.intersection.signalId}_EW`);
            if (!signalNS && !signalEW) continue;
            this._drawApproachSignals(ctx, projector, c, { NS: signalNS, EW: signalEW }, lightPx, timestamp);
        }
        for (const ix of intersections) {
            if (derivedIds.has(ix.id)) continue;
            const signal = ix.signalId ? signalsById.get(ix.signalId) : null;
            if (signal) this._drawSignal(ctx, projector, signal, lightPx, timestamp);
        }

        ctx.restore();
    }

    /**
     * Applies live traffic-light states from /api/state (data.traffic_lights)
     * onto the matching signals in the network, keyed by id.
     * @param {Array<{id:string, state:string}>} lights
     */
    updateSignals(lights) {
        if (!this._ready || !Array.isArray(lights)) return;
        const signals = this._network?.signals ?? [];
        const byId = new Map(signals.map(s => [s.id, s]));
        for (const light of lights) {
            const signal = byId.get(light.id);
            if (signal) signal._clientState = light.state;
        }
    }

    resize() { /* projects live */ }

    destroy() {
        this._ready     = false;
        this._network   = null;
        this._style     = null;
        this._crossings = [];
        console.info('[TrafficSignalRenderer] destroyed');
    }

    // -----------------------------------------------------------------------
    // Private — intersection pavement geometry
    // -----------------------------------------------------------------------

    /** Real intersection box: a rotated, rounded-rect pavement patch sized to
     *  the two crossing roads, with a corner curb radius so the shape reads
     *  as turning geometry rather than a plain crossing of two ribbons. */
    _drawIntersectionBox(ctx, proj, c) {
        const { cx, cy } = proj.project(c.pos.x, c.pos.z);
        const angle = Math.atan2(c.dirA.z, c.dirA.x);

        const wPx = Math.max(proj.metresToPixels(c.widthB), BOX_MIN_PX);
        const hPx = Math.max(proj.metresToPixels(c.widthA), BOX_MIN_PX);
        const r   = Math.min(wPx, hPx) * BOX_CORNER_FRACTION;

        // Both signalized and unsignalized junctions read as plain paved
        // intersection boxes — a slightly lighter asphalt patch with a worn
        // kerb-line stroke, like real intersection paving. No radial glow:
        // a junction is a patch of road surface, not a light source, and a
        // soft gradient bloom behind every crossing is what made the map
        // read as a network diagram instead of a street grid.
        const fill   = c.signalized ? 'rgba(58,58,72,0.55)' : 'rgba(50,50,62,0.45)';
        const stroke = c.signalized ? 'rgba(210,210,220,0.22)' : 'rgba(190,190,205,0.18)';

        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(angle);

        _roundRect(ctx, -wPx / 2, -hPx / 2, wPx, hPx, r);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.lineWidth   = Math.max(1, Math.min(wPx, hPx) * 0.02);
        ctx.strokeStyle = stroke;
        ctx.stroke();

        ctx.restore();
    }

    /** Legacy soft circular pad — used only when a road pair couldn't be
     *  resolved for an intersection, so the junction still reads as
     *  deliberate rather than disappearing. */
    _drawLegacyPad(ctx, proj, ix) {
        if (!ix || !ix.pos) return;
        const { cx, cy } = proj.project(ix.pos.x, ix.pos.z);
        const padPx = Math.max(proj.metresToPixels(INTERSECTION_PAD_M), INTERSECTION_PAD_MIN_PX);

        // Plain paved patch, no glow — same restrained treatment as the
        // resolved intersection boxes above.
        ctx.beginPath();
        ctx.arc(cx, cy, padPx, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(54,54,68,0.45)';
        ctx.fill();

        ctx.beginPath();
        ctx.arc(cx, cy, padPx * 0.9, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(200,200,212,0.16)';
        ctx.lineWidth   = Math.max(1, padPx * 0.02);
        ctx.stroke();
    }

    // -----------------------------------------------------------------------
    // Private — signal placement
    // -----------------------------------------------------------------------

    /** One housing per approach direction (both ends of both crossing
     *  roads), each reflecting the live signal state for ITS OWN group
     *  (NS or EW, from c.groupA/c.groupB — the physical orientation of the
     *  road that approach sits on) instead of one shared state, so a
     *  viewer can see which approach is red vs green. */
    _drawApproachSignals(ctx, proj, c, signalsByGroup, lightPx, timestamp) {
        const halfA = c.widthB / 2 + APPROACH_MARGIN_M; // clearance along dirA
        const halfB = c.widthA / 2 + APPROACH_MARGIN_M; // clearance along dirB

        const approaches = [
            { x: c.pos.x + c.dirA.x * halfA, z: c.pos.z + c.dirA.z * halfA, group: c.groupA },
            { x: c.pos.x - c.dirA.x * halfA, z: c.pos.z - c.dirA.z * halfA, group: c.groupA },
            { x: c.pos.x + c.dirB.x * halfB, z: c.pos.z + c.dirB.z * halfB, group: c.groupB },
            { x: c.pos.x - c.dirB.x * halfB, z: c.pos.z - c.dirB.z * halfB, group: c.groupB },
        ];

        for (const { group, ...worldPos } of approaches) {
            const signal = signalsByGroup[group] ?? signalsByGroup.NS ?? signalsByGroup.EW;
            if (!signal) continue;
            this._drawSignalHousing(ctx, proj, worldPos, signal, lightPx, timestamp);
        }
    }

    /** Fallback single centred housing — used only for intersections whose
     *  crossing roads couldn't be resolved (paired with _drawLegacyPad). */
    _drawSignal(ctx, proj, signal, lightPx, timestamp) {
        if (!signal.pos) return;
        this._drawSignalHousing(ctx, proj, signal.pos, signal, lightPx, timestamp);
    }

    /** Full pole+housing detail is ~60px tall regardless of zoom (it's built
     *  from a pixel floor, MIN_LIGHT_PX, so it stays legible when zoomed far
     *  out). That's fine for one centred marker, but four of them placed a
     *  few metres apart around a compact intersection overlap into an
     *  unreadable blob at low zoom and bury the crosswalk/stop-line detail
     *  under them. Below this threshold each approach gets a single compact
     *  colour dot instead; at/above it there's enough room for the full
     *  pole and 3-light stack. Tied to MIN_LIGHT_PX because that's the same
     *  value that pins the housing's pixel floor. */
    _drawSignalHousing(ctx, proj, worldPos, signal, lightPx, timestamp) {
        if (proj.scale < MIN_LIGHT_PX) {
            this._drawCompactSignal(ctx, proj, worldPos, signal, lightPx);
            return;
        }

        const { cx, cy } = proj.project(worldPos.x, worldPos.z);

        const rawState   = signal._clientState ?? signal.state ?? 'RED';
        const state      = rawState.toUpperCase();
        const phaseStyle = this._style.phases[state]
                        ?? this._style.phases['RED'];

        const padding    = lightPx * (this._style.housingPadding ?? 0.15);
        const housing    = lightPx + padding;

        // ── Pole ─────────────────────────────────────────────────────────
        const polePx   = Math.max(1.0, proj.metresToPixels(POLE_WIDTH_M));
        const poleHPx  = proj.metresToPixels(POLE_HEIGHT_M);
        ctx.fillStyle  = '#2a2a3a';
        ctx.fillRect(cx - polePx / 2, cy, polePx, poleHPx * 0.35);  // stub visible in top-down

        // ── Housing box ───────────────────────────────────────────────────
        const boxW  = housing * 2.2;
        const boxH  = housing * 7.5;   // tall enough for 3 lights stacked
        const boxX  = cx - boxW / 2;
        const boxY  = cy - boxH / 2;
        const rBox  = Math.min(boxW * 0.22, 3);

        // Housing shadow
        ctx.fillStyle = 'rgba(0,0,0,0.35)';
        _roundRect(ctx, boxX + 2, boxY + 2, boxW, boxH, rBox);
        ctx.fill();

        // Housing body
        ctx.fillStyle   = this._style.housingColour ?? '#1a1a26';
        ctx.strokeStyle = this._style.housingStroke ?? '#2e2e3e';
        ctx.lineWidth   = Math.max(0.5, polePx * 0.4);
        _roundRect(ctx, boxX, boxY, boxW, boxH, rBox);
        ctx.fill();
        ctx.stroke();

        // ── Three phase lights ────────────────────────────────────────────
        const phases  = ['RED', 'YELLOW', 'GREEN'];
        const offsets = [-1, 0, 1];   // red top, yellow middle, green bottom

        for (let i = 0; i < phases.length; i++) {
            const ph   = phases[i];
            const pSt  = this._style.phases[ph];
            const lcy  = cy + offsets[i] * housing * 2.5;
            const isActive = ph === state;

            if (isActive) {
                // Glow behind active light
                ctx.save();
                ctx.shadowColor = phaseStyle.glowColour;
                ctx.shadowBlur  = lightPx * (this._style.glowMultiplier ?? 3.0);
                ctx.beginPath();
                ctx.arc(cx, lcy, lightPx, 0, Math.PI * 2);
                ctx.fillStyle = phaseStyle.activeColour;
                ctx.fill();
                ctx.restore();

                // Bright centre spot
                ctx.beginPath();
                ctx.arc(cx, lcy, lightPx * 0.45, 0, Math.PI * 2);
                ctx.fillStyle = 'rgba(255,255,255,0.55)';
                ctx.fill();
            } else {
                // Dim inactive light
                ctx.beginPath();
                ctx.arc(cx, lcy, lightPx, 0, Math.PI * 2);
                ctx.fillStyle = pSt.inactiveColour;
                ctx.fill();
            }
        }
    }

    /** Compact approach marker, used when zoomed out too far for the full
     *  pole/housing to fit without four of them overlapping into a blob.
     *
     *  This used to be a single solid colour dot. Measured at the default
     *  camera that produced a ~6 px circle — the same size and silhouette
     *  as a pedestrian figure, so the two were not tellable apart, and
     *  nothing about the marker said "traffic light" to someone who had not
     *  been told. It is now a miniature three-aspect head: a dark housing
     *  with the lit aspect in its real vertical position (red top, amber
     *  middle, green bottom) and the other two shown as dim sockets.
     *
     *  That gives three independent cues at ~7 x 16 px — an unmistakable
     *  silhouette, the colour, and the POSITION of the lit aspect (which
     *  also makes the state readable without relying on colour vision) —
     *  while still costing less screen area than the full housing. No
     *  shadowBlur bloom: a real signal head is a few centimetres of LED,
     *  not a light source that blooms tens of metres across the street. */
    _drawCompactSignal(ctx, proj, worldPos, signal, lightPx) {
        const { cx, cy } = proj.project(worldPos.x, worldPos.z);

        const rawState = signal._clientState ?? signal.state ?? 'RED';
        const state    = rawState.toUpperCase();

        const w  = Math.max(5.0, lightPx * 0.92);
        const h  = w * 2.25;
        const r  = w * 0.27;
        const x0 = cx - w / 2;
        const y0 = cy - h / 2;

        // Drop shadow — separates the head from the carriageway underneath.
        ctx.fillStyle = 'rgba(0,0,0,0.45)';
        _roundRect(ctx, x0 + 1, y0 + 1.4, w, h, w * 0.3);
        ctx.fill();

        // Housing
        ctx.fillStyle   = this._style.housingColour ?? '#14141c';
        ctx.strokeStyle = 'rgba(226,228,238,0.34)';
        ctx.lineWidth   = Math.max(0.6, w * 0.10);
        _roundRect(ctx, x0, y0, w, h, w * 0.3);
        ctx.fill();
        ctx.stroke();

        // Three aspects in their real order; only the live one is lit.
        const phases = ['RED', 'YELLOW', 'GREEN'];
        for (let i = 0; i < 3; i++) {
            const ph  = phases[i];
            const pSt = this._style.phases[ph] ?? this._style.phases['RED'];
            const ly  = y0 + h * (0.21 + i * 0.29);
            ctx.beginPath();
            ctx.arc(cx, ly, r, 0, Math.PI * 2);
            if (ph === state) {
                ctx.fillStyle = pSt.activeColour;
                ctx.fill();
                // Small specular centre so the lit aspect reads as emitting.
                ctx.beginPath();
                ctx.arc(cx - r * 0.18, ly - r * 0.18, r * 0.36, 0, Math.PI * 2);
                ctx.fillStyle = 'rgba(255,255,255,0.6)';
                ctx.fill();
            } else {
                ctx.fillStyle = pSt.inactiveColour ?? 'rgba(255,255,255,0.10)';
                ctx.fill();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry — derives intersection boxes purely from existing road/intersection data
// ---------------------------------------------------------------------------

/**
 * Builds the full list of intersection crossings to render: one signalized
 * entry per known intersection (roads resolved by proximity to its declared
 * position), plus any additional geometric road/road crossing that has no
 * intersection entity at all, drawn unsignalized. Everything here is derived
 * from `network.roads` / `network.intersections` — no fabricated data.
 */
function _computeCrossings(network) {
    const GU    = window.GeometryUtils;
    const roads = network?.roads ?? [];
    const intersections = network?.intersections ?? [];
    if (!GU || roads.length === 0) return [];

    const crossings = [];

    for (const ix of intersections) {
        if (!ix.pos) continue;
        const through = _roadsThroughPoint(GU, roads, ix.pos, ROAD_SEARCH_TOL_M);
        if (through.length < 2) continue; // caller falls back to the legacy pad
        const [ra, rb] = through;
        crossings.push({
            pos: ix.pos,
            dirA: ra.tangent, widthA: ra.road.totalWidthM || 7, groupA: _tangentGroup(ra.tangent),
            dirB: rb.tangent, widthB: rb.road.totalWidthM || 7, groupB: _tangentGroup(rb.tangent),
            signalized: true,
            intersection: ix,
        });
    }

    for (let i = 0; i < roads.length; i++) {
        for (let j = i + 1; j < roads.length; j++) {
            const pt = _findRoadCrossingPoint(GU, roads[i], roads[j]);
            if (!pt) continue;

            const nearKnown = intersections.some(ix => ix.pos &&
                Math.hypot(ix.pos.x - pt.x, ix.pos.z - pt.z) < CROSSING_DEDUP_TOL_M);
            if (nearKnown) continue;

            const closestA = GU.closestPointOnPolylineXZ(roads[i].geometry, pt);
            const closestB = GU.closestPointOnPolylineXZ(roads[j].geometry, pt);
            if (!closestA || !closestB) continue;

            crossings.push({
                pos: pt,
                dirA: GU.tangentAtSegmentXZ(roads[i].geometry, closestA.segIndex),
                widthA: roads[i].totalWidthM || 7,
                dirB: GU.tangentAtSegmentXZ(roads[j].geometry, closestB.segIndex),
                widthB: roads[j].totalWidthM || 7,
                signalized: false,
                intersection: null,
            });
        }
    }

    return crossings;
}

/** Classifies a road's tangent direction into an NS/EW approach group,
 *  mirroring the backend's RoadNetwork.get_lane_group orientation rule:
 *  a road running more north-south (|z| >= |x|) is "NS", else "EW". */
function _tangentGroup(tangent) {
    if (!tangent) return 'NS';
    return Math.abs(tangent.z) >= Math.abs(tangent.x) ? 'NS' : 'EW';
}

/** Finds up to 2 roads whose geometry passes within `tol` metres of `pos`,
 *  nearest first, each with its tangent direction at that point. */
function _roadsThroughPoint(GU, roads, pos, tol) {
    const found = [];
    for (const road of roads) {
        if (!Array.isArray(road.geometry) || road.geometry.length < 2) continue;
        const closest = GU.closestPointOnPolylineXZ(road.geometry, pos);
        if (!closest || closest.distance > tol) continue;
        found.push({
            road,
            tangent: GU.tangentAtSegmentXZ(road.geometry, closest.segIndex),
            distance: closest.distance,
        });
    }
    found.sort((a, b) => a.distance - b.distance);
    return found.slice(0, 2);
}

/** First geometric crossing point between two road polylines, or null. */
function _findRoadCrossingPoint(GU, roadA, roadB) {
    const ga = roadA.geometry, gb = roadB.geometry;
    if (!Array.isArray(ga) || !Array.isArray(gb) || ga.length < 2 || gb.length < 2) return null;
    for (let i = 0; i < ga.length - 1; i++) {
        for (let j = 0; j < gb.length - 1; j++) {
            const pt = GU.segmentIntersectionXZ(ga[i], ga[i + 1], gb[j], gb[j + 1]);
            if (pt) return pt;
        }
    }
    return null;
}

// ---------------------------------------------------------------------------
// Canvas helpers
// ---------------------------------------------------------------------------

function _roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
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
// Fallback
// ---------------------------------------------------------------------------

const _FALLBACK_SIGNAL_STYLE = {
    housingColour:  '#1a1a26',
    housingStroke:  '#2e2e3e',
    housingPadding: 0.15,
    glowMultiplier: 3.0,
    defaultState:   'RED',
    phases: {
        GREEN:  { activeColour:'#32d74b', glowColour:'#32d74b', inactiveColour:'#0a2a12' },
        YELLOW: { activeColour:'#ffd60a', glowColour:'#ffd60a', inactiveColour:'#3a2e00' },
        RED:    { activeColour:'#ff453a', glowColour:'#ff453a', inactiveColour:'#3a1010' },
    },
};

window.TrafficSignalRenderer = TrafficSignalRenderer;
console.info('[TrafficSignalRenderer] module loaded');
