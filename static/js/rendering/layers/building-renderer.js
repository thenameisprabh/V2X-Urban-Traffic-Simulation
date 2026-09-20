/**
 * @file building-renderer.js
 * @description Renders building footprints as restrained pseudo-3D blocks:
 *   ground shadow → extruded facade walls (with a faint window grid and a
 *   door notch on the longest visible wall) → a tinted roof cap. Height,
 *   footprint size and per-building colour jitter are the only things that
 *   vary — there is no glow, no labels, no per-building animation.
 *
 * Layer order: index 6 — above crosswalks, below traffic signals.
 *
 * Data shape:
 *   supplement._buildings = {
 *     buildings: Array<{
 *       id:       string,
 *       geometry: [{x,z}],
 *       type:     'commercial'|'residential'|'industrial'|'civic'|'default',
 *       heightM?: number,
 *       levels?:  number
 *     }>
 *   }
 *
 * Interface contract (called by MapLayerManager):
 *   initialize(ctx, projector, network, supplement) → void
 *   render(ctx, projector, timestamp)               → void
 *   resize(cssWidth, cssHeight)                     → void
 *   destroy()                                       → void
 *
 * @module rendering/layers/building-renderer
 */

'use strict';

/** Minimum building footprint area in px² — smaller buildings are skipped. */
const MIN_AREA_PX2 = 9;

/** Wall-extrusion / window / door detail only renders once a building's
 *  lift height clears this many px — below it we fall back to a flat
 *  tinted footprint so far-zoomed-out views stay calm, not noisy. */
const MIN_DETAIL_LIFT_PX = 4.5;

/** Windows only render once a wall segment is at least this tall/long,
 *  so window rows never degrade into speckle noise. */
const MIN_WINDOW_WALL_PX = 10;

class BuildingRenderer {

    constructor(network, supplement) {
        this._supplement = supplement ?? {};
        this._style      = null;
        this._ready      = false;

        console.info('[BuildingRenderer] constructed');
    }

    // -----------------------------------------------------------------------
    // Lifecycle
    // -----------------------------------------------------------------------

    initialize(ctx, projector, network, supplement) {
        this._supplement = supplement ?? this._supplement;

        this._style = window.RENDER_CONSTANTS?.BUILDING_STYLE
                   ?? window.BUILDING_STYLE
                   ?? _FALLBACK_BUILDING_STYLE;

        this._ready = true;

        const count = this._supplement?._buildings?.buildings?.length ?? 0;
        console.info('[BuildingRenderer] initialized —', count, 'buildings');
    }

    render(ctx, projector, timestamp) {
        if (!this._ready) return;

        const buildings = this._supplement?._buildings?.buildings ?? [];
        if (buildings.length === 0) return;

        ctx.save();

        // Pass 1 — ground shadows (drawn first, under every footprint)
        for (const b of buildings) {
            this._drawShadow(ctx, projector, b);
        }

        // Pass 2 — extruded block: walls (+windows/door) then roof cap
        for (const b of buildings) {
            this._drawBuilding(ctx, projector, b);
        }

        ctx.restore();
    }

    resize(cssWidth, cssHeight) {
        // Always projects live
    }

    destroy() {
        this._ready      = false;
        this._supplement = null;
        this._style      = null;
        console.info('[BuildingRenderer] destroyed');
    }

    // -----------------------------------------------------------------------
    // Private
    // -----------------------------------------------------------------------

    _resolveStyle(building) {
        const type = building.type ?? 'default';
        return this._style[type] ?? this._style.default;
    }

    _footprintOf(building) {
        return building.footprint ?? building.geometry;
    }

    _drawShadow(ctx, proj, building) {
        const geom = this._footprintOf(building);
        if (!Array.isArray(geom) || geom.length < 3) return;

        const s    = this._resolveStyle(building);
        const pts  = geom.map(p => proj.project(p[0], p[1]));

        // Estimate a pseudo-height offset (isometric-lite shadow)
        const heightM  = building.heightM ?? 6;
        const heightPx = Math.min(proj.metresToPixels(heightM) * 0.3, 8);

        ctx.save();
        ctx.translate(heightPx, heightPx);   // shadow offset

        ctx.beginPath();
        ctx.moveTo(pts[0].cx, pts[0].cy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].cx, pts[i].cy);
        ctx.closePath();

        ctx.fillStyle = s.shadowColour;
        ctx.fill();

        ctx.restore();
    }

    /**
     * Draws one building as a lifted block: visible wall faces (the two
     * edges of a convex footprint that face away from the lift direction),
     * a faint window grid + door notch on those walls, then the roof cap
     * on top. Falls back to a flat tinted footprint when too small on
     * screen for the extrusion to read cleanly.
     */
    _drawBuilding(ctx, proj, building) {
        const geom = this._footprintOf(building);
        if (!Array.isArray(geom) || geom.length < 3) return;

        const pts = geom.map(p => proj.project(p[0], p[1]));
        if (_polygonArea(pts) < MIN_AREA_PX2) return;

        const s = this._resolveStyle(building);
        const jitter = _hashJitter(building.id ?? '');

        const roofColour = _shade(s.roofColour, jitter * 10 - 5);
        const wallColour = _shade(s.wallColour, jitter * 8 - 4);

        const heightM  = building.heightM ?? (building.levels ? building.levels * 3.2 : 6);
        const liftPx   = Math.min(proj.metresToPixels(heightM) * 0.55, 30);

        if (liftPx < MIN_DETAIL_LIFT_PX) {
            // Flat fallback — calm, no extrusion at tiny sizes.
            ctx.beginPath();
            ctx.moveTo(pts[0].cx, pts[0].cy);
            for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].cx, pts[i].cy);
            ctx.closePath();
            ctx.fillStyle   = roofColour;
            ctx.fill();
            ctx.strokeStyle = s.outlineColour;
            ctx.lineWidth   = 0.8;
            ctx.stroke();
            return;
        }

        const lift = { dx: -liftPx * 0.42, dy: -liftPx };
        const roofPts = pts.map(p => ({ cx: p.cx + lift.dx, cy: p.cy + lift.dy }));

        // ── Walls: only the edges facing away from the lift direction ──────
        let longestEdge = null;
        let longestLen  = -1;

        const n = pts.length;
        for (let i = 0; i < n; i++) {
            const j = (i + 1) % n;
            const p1 = pts[i], p2 = pts[j];
            const ex = p2.cx - p1.cx, ey = p2.cy - p1.cy;
            const edgeLen = Math.hypot(ex, ey);
            if (edgeLen < 0.5) continue;

            // Outward normal (rotate edge -90deg); visible walls are the
            // ones whose normal points away from the lift (roof) direction.
            const nx = ey, ny = -ex;
            const dot = nx * lift.dx + ny * lift.dy;
            if (dot >= 0) continue; // back-facing — hidden under the roof

            this._drawWallQuad(ctx, p1, p2, roofPts[i], roofPts[j], wallColour, s.outlineColour);
            this._drawWindows(ctx, p1, p2, roofPts[i], roofPts[j], building, s);

            if (edgeLen > longestLen) {
                longestLen  = edgeLen;
                longestEdge = { p1, p2 };
            }
        }

        // ── Door notch on the longest visible wall base ────────────────────
        if (longestEdge && longestLen > 14) {
            this._drawEntrance(ctx, longestEdge.p1, longestEdge.p2, s);
        }

        // ── Roof cap ─────────────────────────────────────────────────────
        ctx.beginPath();
        ctx.moveTo(roofPts[0].cx, roofPts[0].cy);
        for (let i = 1; i < roofPts.length; i++) ctx.lineTo(roofPts[i].cx, roofPts[i].cy);
        ctx.closePath();
        ctx.fillStyle   = roofColour;
        ctx.fill();
        ctx.strokeStyle = s.outlineColour;
        ctx.lineWidth   = 0.8;
        ctx.stroke();
    }

    _drawWallQuad(ctx, base1, base2, top1, top2, wallColour, outlineColour) {
        ctx.beginPath();
        ctx.moveTo(base1.cx, base1.cy);
        ctx.lineTo(base2.cx, base2.cy);
        ctx.lineTo(top2.cx, top2.cy);
        ctx.lineTo(top1.cx, top1.cy);
        ctx.closePath();
        ctx.fillStyle   = wallColour;
        ctx.fill();
        ctx.strokeStyle = outlineColour;
        ctx.lineWidth   = 0.6;
        ctx.stroke();
    }

    /** Faint window grid across one wall quad — restrained, not glowing. */
    _drawWindows(ctx, base1, base2, top1, top2, building, style) {
        const wallLenPx = Math.hypot(base2.cx - base1.cx, base2.cy - base1.cy);
        const wallHtPx  = Math.hypot(top1.cx - base1.cx, top1.cy - base1.cy);
        if (wallLenPx < MIN_WINDOW_WALL_PX || wallHtPx < MIN_WINDOW_WALL_PX) return;

        const levels = Math.max(1, Math.min(building.levels ?? 3, 12));
        const rows   = Math.max(1, Math.min(levels, Math.floor(wallHtPx / 5)));
        const cols   = Math.max(1, Math.min(Math.floor(wallLenPx / 6), 10));
        if (rows < 1 || cols < 1) return;

        const rowH = wallHtPx / (rows + 1);
        const colW = wallLenPx / (cols + 1);
        const winW = Math.max(1, colW * 0.42);
        const winH = Math.max(1, rowH * 0.5);

        const ux = (base2.cx - base1.cx) / wallLenPx;
        const uy = (base2.cy - base1.cy) / wallLenPx;
        const vx = (top1.cx - base1.cx) / wallHtPx;
        const vy = (top1.cy - base1.cy) / wallHtPx;

        for (let r = 1; r <= rows; r++) {
            for (let c = 1; c <= cols; c++) {
                const seed = _hashJitter(`${building.id ?? ''}_${r}_${c}`);
                const lit  = seed > 0.82; // a handful of dim interior lights
                const cx = base1.cx + ux * (colW * c) + vx * (rowH * r);
                const cy = base1.cy + uy * (colW * c) + vy * (rowH * r);

                ctx.fillStyle = lit
                    ? (style.windowLitColour ?? 'rgba(255,224,168,0.30)')
                    : (style.windowColour    ?? 'rgba(210,220,235,0.16)');
                ctx.fillRect(cx - winW / 2, cy - winH / 2, winW, winH);
            }
        }
    }

    /** Small darker doorway notch at the midpoint of the base of a wall. */
    _drawEntrance(ctx, p1, p2, style) {
        const mx = (p1.cx + p2.cx) / 2;
        const my = (p1.cy + p2.cy) / 2;
        const ex = p2.cx - p1.cx, ey = p2.cy - p1.cy;
        const len = Math.hypot(ex, ey);
        if (len < 1) return;
        const ux = ex / len, uy = ey / len;

        const doorW = Math.min(4, len * 0.12);
        const doorH = Math.max(1.5, doorW * 1.4);

        // perpendicular a hair outward so the door sits on the kerb-facing edge
        const nx = uy, ny = -ux;

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(mx - ux * doorW / 2, my - uy * doorW / 2);
        ctx.lineTo(mx + ux * doorW / 2, my + uy * doorW / 2);
        ctx.lineTo(mx + ux * doorW / 2 + nx * doorH, my + uy * doorW / 2 + ny * doorH);
        ctx.lineTo(mx - ux * doorW / 2 + nx * doorH, my - uy * doorW / 2 + ny * doorH);
        ctx.closePath();
        ctx.fillStyle = style.doorColour ?? 'rgba(20,16,12,0.65)';
        ctx.fill();
        ctx.restore();
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Shoelace formula — returns absolute polygon area in px². */
function _polygonArea(pts) {
    let area = 0;
    const n  = pts.length;
    for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        area += pts[i].cx * pts[j].cy;
        area -= pts[j].cx * pts[i].cy;
    }
    return Math.abs(area) / 2;
}

/** Deterministic [0,1) pseudo-random value from a string id — stable across
 *  frames (no flicker), used for restrained per-building/per-window variety. */
function _hashJitter(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
        h ^= str.charCodeAt(i);
        h = Math.imul(h, 16777619);
    }
    // Map uint32 to [0,1)
    return ((h >>> 0) % 100000) / 100000;
}

/** Lightens (+) or darkens (-) a '#rrggbb' colour by `amt` percent. */
function _shade(hex, amt) {
    if (typeof hex !== 'string' || hex[0] !== '#' || hex.length !== 7) return hex;
    const num = parseInt(hex.slice(1), 16);
    let r = (num >> 16) & 0xff, g = (num >> 8) & 0xff, b = num & 0xff;
    const f = amt / 100;
    r = Math.max(0, Math.min(255, Math.round(r + (f >= 0 ? (255 - r) : r) * f)));
    g = Math.max(0, Math.min(255, Math.round(g + (f >= 0 ? (255 - g) : g) * f)));
    b = Math.max(0, Math.min(255, Math.round(b + (f >= 0 ? (255 - b) : b) * f)));
    return `#${((1 << 24) + (r << 16) + (g << 8) + b).toString(16).slice(1)}`;
}

// ---------------------------------------------------------------------------
// Fallback
// ---------------------------------------------------------------------------

const _FALLBACK_BUILDING_STYLE = {
    default: {
        wallColour:    '#1e1e2c',
        roofColour:    '#2a2a3a',
        outlineColour: '#14141e',
        shadowColour:  'rgba(0,0,0,0.40)',
        windowColour:     'rgba(210,220,235,0.16)',
        windowLitColour:  'rgba(255,224,168,0.30)',
        doorColour:       'rgba(20,16,12,0.65)',
    },
    commercial:  { wallColour:'#1a2030', roofColour:'#222840', outlineColour:'#10101e', shadowColour:'rgba(0,0,0,0.45)', windowColour:'rgba(210,220,235,0.16)', windowLitColour:'rgba(255,224,168,0.30)', doorColour:'rgba(20,16,12,0.65)' },
    residential: { wallColour:'#201e28', roofColour:'#282634', outlineColour:'#141220', shadowColour:'rgba(0,0,0,0.38)', windowColour:'rgba(210,220,235,0.16)', windowLitColour:'rgba(255,224,168,0.30)', doorColour:'rgba(20,16,12,0.65)' },
    industrial:  { wallColour:'#1c1c22', roofColour:'#242428', outlineColour:'#101010', shadowColour:'rgba(0,0,0,0.50)', windowColour:'rgba(210,220,235,0.16)', windowLitColour:'rgba(255,224,168,0.30)', doorColour:'rgba(20,16,12,0.65)' },
};

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

window.BuildingRenderer = BuildingRenderer;
console.info('[BuildingRenderer] module loaded');
