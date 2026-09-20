/**
 * @file crosswalk-renderer.js
 * @description Renders zebra crossings on the exact line pedestrians walk.
 *
 * Geometry source (in priority order):
 *   1. kerbA / kerbB — the two kerb points the BACKEND resolved from the
 *      real sidewalk network (RoadNetwork._build_crosswalk_geometry, sent
 *      through /api/road-network). This is the same pair a crossing
 *      pedestrian interpolates between, so the painted zebra and the
 *      walked path are guaranteed to coincide.
 *   2. pos + direction — legacy fallback: a fixed-width band centred on
 *      the crossing position, used only if the backend sends no kerbs.
 *
 * Draws, per crossing:
 *   - a darkened road-surface band under the stripes
 *   - kerb-to-kerb white zebra stripes
 *   - stop-line-side edge lines
 *   - for an unsignalised mid-block crossing, a pair of warning bars
 *     marking it as a give-way crossing rather than a signalled one
 *
 * @module rendering/layers/crosswalk-renderer
 */

'use strict';

const DEFAULT_CROSSING_SPAN_M = 13;
/** Max distance (metres) from a crosswalk's position to a road's centreline
 *  for that road to be considered the one being crossed (fallback path). */
const CROSSING_ROAD_SEARCH_TOL_M = 8;

/** Depth of the painted crossing along the direction of vehicle travel. */
const CROSSING_DEPTH_M = 4.0;

/** Below this the crossing is a couple of pixels of noise — draw a single
 *  flat bar instead of individual stripes. */
const MIN_STRIPED_DEPTH_PX = 3.0;

class CrosswalkRenderer {

    constructor(network, supplement) {
        this._network = network ?? {};
        this._style   = null;
        this._ready   = false;
        console.info('[CrosswalkRenderer] constructed');
    }

    initialize(ctx, projector, network, supplement) {
        this._network = network ?? this._network;
        this._style   = window.RENDER_CONSTANTS?.CROSSWALK_STYLE
                     ?? window.CROSSWALK_STYLE
                     ?? _FALLBACK_CROSSWALK_STYLE;
        this._ready   = true;
        console.info('[CrosswalkRenderer] initialized —',
            (this._network.crosswalks?.length ?? 0), 'crosswalks');
    }

    render(ctx, projector, timestamp) {
        if (!this._ready) return;
        const crosswalks = this._network?.crosswalks ?? [];
        if (crosswalks.length === 0) return;

        ctx.save();
        for (const cw of crosswalks) {
            this._drawCrosswalk(ctx, projector, cw);
        }
        ctx.restore();
    }

    resize() { /* projects live */ }

    destroy() {
        this._ready   = false;
        this._network = null;
        this._style   = null;
        console.info('[CrosswalkRenderer] destroyed');
    }

    // -----------------------------------------------------------------------
    // Private
    // -----------------------------------------------------------------------

    /**
     * Resolves the crossing's walked axis in world metres.
     * @returns {{ mx:number, mz:number, ux:number, uz:number, spanM:number }|null}
     *   midpoint, unit vector kerb→kerb, and kerb-to-kerb span.
     */
    _axisOf(cw) {
        if (cw.kerbA && cw.kerbB) {
            const dx = cw.kerbB.x - cw.kerbA.x;
            const dz = cw.kerbB.z - cw.kerbA.z;
            const spanM = Math.hypot(dx, dz);
            if (spanM > 0.5) {
                return {
                    mx: (cw.kerbA.x + cw.kerbB.x) / 2,
                    mz: (cw.kerbA.z + cw.kerbB.z) / 2,
                    ux: dx / spanM,
                    uz: dz / spanM,
                    spanM,
                };
            }
        }
        if (!cw.pos) return null;
        // Fallback: a band across the road, oriented by the NS/EW direction.
        const spanM = this._resolveCrossingSpan(cw);
        const isNS  = cw.direction === 'NS';
        return {
            mx: cw.pos.x, mz: cw.pos.z,
            ux: isNS ? 1 : 0,          // crossing a N–S road → walk east–west
            uz: isNS ? 0 : 1,
            spanM,
        };
    }

    _drawCrosswalk(ctx, proj, cw) {
        const axis = this._axisOf(cw);
        if (!axis) return;

        const { cx, cy } = proj.project(axis.mx, axis.mz);
        const spanPx  = proj.metresToPixels(axis.spanM);
        const depthPx = proj.metresToPixels(CROSSING_DEPTH_M);
        if (spanPx < 3) return;

        // Canvas rotation for the walked axis. project() is a pure
        // translate+uniform-scale of world (x, z) onto (cx, cy), so a world
        // direction maps to the same angle on screen.
        const angle = Math.atan2(axis.uz, axis.ux);

        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(angle);

        const halfSpan  = spanPx / 2;
        const halfDepth = depthPx / 2;

        // Darkened road surface under the crossing.
        ctx.fillStyle = 'rgba(18,18,26,0.55)';
        ctx.fillRect(-halfSpan, -halfDepth, spanPx, depthPx);

        const stripeColour = this._style.stripeColour ?? 'rgba(255,255,255,0.85)';

        if (depthPx < MIN_STRIPED_DEPTH_PX) {
            // Too small for readable stripes — one solid bar keeps the
            // crossing visible when zoomed out without turning to speckle.
            ctx.fillStyle = stripeColour;
            ctx.fillRect(-halfSpan, -halfDepth, spanPx, Math.max(1, depthPx));
            ctx.restore();
            return;
        }

        // Zebra stripes run ALONG the direction of vehicle travel, laid out
        // across the walked span — the real-world orientation.
        const stripeW = proj.metresToPixels(this._style.stripeWidthM ?? 0.55);
        const gapW    = proj.metresToPixels(this._style.stripeGapM   ?? 0.55);
        const pitch   = Math.max(1.2, stripeW + gapW);
        const n       = Math.max(this._style.minStripes ?? 4, Math.floor(spanPx / pitch));
        const drawnW  = Math.max(0.8, stripeW);
        const total   = n * pitch - gapW;

        ctx.fillStyle = stripeColour;
        let x = -total / 2;
        for (let i = 0; i < n; i++) {
            ctx.fillRect(x, -halfDepth, drawnW, depthPx);
            x += pitch;
        }

        // Edge lines on the two sides vehicles approach from.
        ctx.strokeStyle = 'rgba(255,255,255,0.40)';
        ctx.lineWidth   = Math.max(0.7, depthPx * 0.05);
        ctx.beginPath();
        ctx.moveTo(-halfSpan, -halfDepth); ctx.lineTo(halfSpan, -halfDepth);
        ctx.moveTo(-halfSpan,  halfDepth); ctx.lineTo(halfSpan,  halfDepth);
        ctx.stroke();

        // Unsignalised mid-block crossings carry give-way markings so an
        // evaluator can tell at a glance which crossings are signal-
        // controlled and which rely on drivers yielding.
        if (cw.kind === 'midblock' && depthPx > 5) {
            ctx.fillStyle = 'rgba(255,214,80,0.55)';
            const barPx = Math.max(0.8, depthPx * 0.10);
            ctx.fillRect(-halfSpan, -halfDepth - barPx * 2.2, spanPx, barPx);
            ctx.fillRect(-halfSpan,  halfDepth + barPx * 1.2, spanPx, barPx);
        }

        ctx.restore();
    }

    /**
     * Fallback span: the width of the road this crossing spans, found by
     * proximity + orientation. Only used when the backend sends no kerb
     * points (see _axisOf).
     */
    _resolveCrossingSpan(cw) {
        const GU = window.GeometryUtils;
        const roads = this._network?.roads ?? [];
        if (!GU || !cw.pos || roads.length === 0) return DEFAULT_CROSSING_SPAN_M;

        const wantVertical = cw.direction === 'NS';
        let best = null;

        for (const road of roads) {
            if (!Array.isArray(road.geometry) || road.geometry.length < 2) continue;
            const closest = GU.closestPointOnPolylineXZ(road.geometry, cw.pos);
            if (!closest || closest.distance > CROSSING_ROAD_SEARCH_TOL_M) continue;

            const tangent = GU.tangentAtSegmentXZ(road.geometry, closest.segIndex);
            const isVertical = Math.abs(tangent.z) >= Math.abs(tangent.x);
            if (isVertical !== wantVertical) continue;

            if (!best || closest.distance < best.distance) {
                best = { road, distance: closest.distance };
            }
        }

        return best ? (best.road.totalWidthM || DEFAULT_CROSSING_SPAN_M) + 1 : DEFAULT_CROSSING_SPAN_M;
    }
}

const _FALLBACK_CROSSWALK_STYLE = {
    stripeColour:  'rgba(255,255,255,0.85)',
    stripeWidthM:  0.55,
    stripeGapM:    0.55,
    minStripes:    4,
};

window.CrosswalkRenderer = CrosswalkRenderer;
console.info('[CrosswalkRenderer] module loaded');
