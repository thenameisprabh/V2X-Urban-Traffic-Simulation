/**
 * @file sidewalk-renderer.js
 * @description Renders sidewalks as solid paved bands with a curb edge line.
 *
 * Draws:
 *   - Paved sidewalk fill (concrete grey-blue)
 *   - Curb edge stroke (bright kerb line facing the road)
 *
 * @module rendering/layers/sidewalk-renderer
 */

'use strict';

class SidewalkRenderer {

    constructor(network, supplement) {
        this._network = network ?? {};
        this._style   = null;
        this._ready   = false;
        console.info('[SidewalkRenderer] constructed');
    }

    initialize(ctx, projector, network, supplement) {
        this._network = network ?? this._network;
        this._style   = window.RENDER_CONSTANTS?.SIDEWALK_STYLE
                     ?? window.SIDEWALK_STYLE
                     ?? _FALLBACK_SIDEWALK_STYLE;
        this._ready   = true;
        console.info('[SidewalkRenderer] initialized —',
            (this._network.sidewalks?.length ?? 0), 'sidewalks');
    }

    render(ctx, projector, timestamp) {
        if (!this._ready) return;
        const sidewalks = this._network?.sidewalks ?? [];
        if (sidewalks.length === 0) return;

        ctx.save();
        for (const sw of sidewalks) {
            this._drawSidewalk(ctx, projector, sw);
        }
        ctx.restore();
    }

    resize() { /* projects live */ }

    destroy() {
        this._ready   = false;
        this._network = null;
        this._style   = null;
        console.info('[SidewalkRenderer] destroyed');
    }

    // -----------------------------------------------------------------------
    // Private
    // -----------------------------------------------------------------------

    _drawSidewalk(ctx, proj, sw) {
        const geom = sw.geometry;
        if (!Array.isArray(geom) || geom.length < 2) return;

        let widthPx = proj.metresToPixels(sw.widthM ?? 2.5);
        if (widthPx < (this._style.minWidthPx ?? 1.0)) return;
        // A real sidewalk never visually disappears next to its road — keep
        // it legible even when the true data width shrinks below a couple
        // of pixels, so BUILDING → SIDEWALK → CURB → ROAD stays readable.
        widthPx = Math.max(widthPx, this._style.minDrawWidthPx ?? widthPx);

        // This map stores each sidewalk as ONE straight polyline running a
        // road's whole length, so it crosses the carriageway of every road
        // that meets it. Drawing the raw polyline painted a pale band
        // straight over every junction from all four approaches — the
        // single strongest "wireframe overlay, not a street" artefact on
        // the map. `pavedSegments` are the stretches the backend (and the
        // pedestrian simulation) consider genuine footway; anything else is
        // road surface and is skipped. A backend that does not send them
        // falls back to the whole polyline.
        const segments = (Array.isArray(sw.pavedSegments) && sw.pavedSegments.length)
            ? sw.pavedSegments
            : [[0, 1]];

        for (const [t0, t1] of segments) {
            const pts = _polylineSlice(geom, t0, t1).map(p => proj.project(p.x, p.z));
            if (pts.length < 2) continue;

            // ── Pavement fill ────────────────────────────────────────────
            ctx.beginPath();
            ctx.moveTo(pts[0].cx, pts[0].cy);
            for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].cx, pts[i].cy);
            ctx.strokeStyle = this._style.colour      ?? 'rgba(185,185,210,0.32)';
            ctx.lineWidth   = widthPx;
            // Butt, not round: a rounded cap would bulge the pavement back
            // out over the kerb line it was just clipped at.
            ctx.lineCap     = 'butt';
            ctx.lineJoin    = 'round';
            ctx.stroke();

            // ── Curb edge line ───────────────────────────────────────────
            const curbPx = Math.max(0.8, widthPx * 0.08);
            ctx.beginPath();
            ctx.moveTo(pts[0].cx, pts[0].cy);
            for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].cx, pts[i].cy);
            ctx.strokeStyle = this._style.curbColour  ?? 'rgba(230,230,255,0.55)';
            ctx.lineWidth   = curbPx;
            ctx.lineCap     = 'butt';
            ctx.stroke();
        }
    }
}

/**
 * The sub-polyline of `geom` between fractional positions t0 and t1
 * (0..1 by arc length), including exact interpolated endpoints.
 *
 * Fractions are measured the same way the backend measures them
 * (cumulative segment length over total length), so a segment clipped here
 * ends exactly where the backend says the pavement ends.
 */
function _polylineSlice(geom, t0, t1) {
    if (!(t1 > t0)) return [];
    const lens = [];
    let total = 0;
    for (let i = 1; i < geom.length; i++) {
        const d = Math.hypot(geom[i].x - geom[i - 1].x, geom[i].z - geom[i - 1].z);
        lens.push(d);
        total += d;
    }
    if (total <= 0) return [];

    const at = (t) => {
        let target = Math.max(0, Math.min(1, t)) * total;
        let acc = 0;
        for (let i = 0; i < lens.length; i++) {
            if (acc + lens[i] >= target || i === lens.length - 1) {
                const local = lens[i] <= 0 ? 0 : (target - acc) / lens[i];
                return {
                    x: geom[i].x + (geom[i + 1].x - geom[i].x) * local,
                    z: geom[i].z + (geom[i + 1].z - geom[i].z) * local,
                };
            }
            acc += lens[i];
        }
        return { x: geom[geom.length - 1].x, z: geom[geom.length - 1].z };
    };

    const out = [at(t0)];
    let acc = 0;
    for (let i = 0; i < lens.length; i++) {
        acc += lens[i];
        const t = acc / total;
        if (t > t0 && t < t1) out.push({ x: geom[i + 1].x, z: geom[i + 1].z });
    }
    out.push(at(t1));
    return out;
}

const _FALLBACK_SIDEWALK_STYLE = {
    colour:      'rgba(185,185,210,0.32)',
    curbColour:  'rgba(230,230,255,0.55)',
    minWidthPx:  1.0,
};

window.SidewalkRenderer = SidewalkRenderer;
console.info('[SidewalkRenderer] module loaded');