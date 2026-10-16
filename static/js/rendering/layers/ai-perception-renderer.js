/**
 * @file ai-perception-renderer.js
 * @description Map overlay for the simulated-LiDAR perception. Reads
 *              window.aiPerceptionStore (owned by static/js/ai-panel.js);
 *              never fetches, never writes.
 *
 *   OFF         nothing
 *   DETECTIONS  sensor range ring + one outline per detection
 *   TRACKS      sensor range ring + tracked objects with a 1 s velocity
 *               stroke; the selected track adds its predicted path
 *   POINTS      TRACKS + the (subsampled) point cloud as 1 px dots
 *
 * Deliberately restrained: low alpha, thin strokes, a label only on the
 * selected object -- the city stays the dominant visual. Vehicles under a
 * binding AI advisory are marked by VehicleOverlayRenderer (ai_advisory).
 */
'use strict';

const _AI_MIN_SCALE = 0.35;          // px per metre below which we draw nothing

class AIPerceptionRenderer {
  constructor() {
    this._store = null;
  }

  initialize() {
    this._store = window.aiPerceptionStore || null;
  }

  render(ctx, proj) {
    const store = this._store || (this._store = window.aiPerceptionStore || null);
    if (!store || store.mode === 'OFF') return;
    if (proj.scale < _AI_MIN_SCALE) return;
    ctx.save();
    for (const f of store.frames || []) {
      this._sensor(ctx, proj, f);
      if (store.mode === 'POINTS') this._points(ctx, proj, f);
      if (store.mode === 'DETECTIONS') this._detections(ctx, proj, f);
      else this._tracks(ctx, proj, f, store.selectedTrack);
    }
    if (store.selectedDetail && store.mode !== 'DETECTIONS') {
      this._prediction(ctx, proj, store.selectedDetail.prediction);
    }
    ctx.restore();
  }

  _sensor(ctx, proj, f) {
    const o = f.origin;
    const r = (f.scan && f.scan.effective_range_m) || 60;
    const { cx, cy } = proj.project(o[0], o[1]);
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.4)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    ctx.arc(cx, cy, r * proj.scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(245, 158, 11, 0.85)';
    ctx.beginPath();
    ctx.arc(cx, cy, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  _points(ctx, proj, f) {
    const pts = f.points && f.points.xyz;
    if (!pts) return;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const ground = p[2] < 0.25;
      ctx.fillStyle = ground ? 'rgba(148, 163, 184, 0.4)'
                             : 'rgba(251, 191, 36, 0.95)';
      const { cx, cy } = proj.project(p[0], p[1]);
      const sz = ground ? 1.5 : 2.2;
      ctx.fillRect(cx - sz / 2, cy - sz / 2, sz, sz);
    }
  }

  _box(ctx, proj, x, z, len, wid, heading) {
    const h = heading || 0;
    const c = Math.cos(h), s = Math.sin(h);
    const hl = Math.max(len, 0.6) / 2, hw = Math.max(wid, 0.6) / 2;
    const corners = [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]].map(([a, b]) =>
      proj.project(x + a * c - b * s, z + a * s + b * c));
    ctx.beginPath();
    corners.forEach((p, i) => (i ? ctx.lineTo(p.cx, p.cy) : ctx.moveTo(p.cx, p.cy)));
    ctx.closePath();
    ctx.stroke();
  }

  _detections(ctx, proj, f) {
    ctx.lineWidth = 1;
    for (const d of f.detections || []) {
      if (d.class === 'STATIC_OBSTACLE') continue;
      ctx.strokeStyle = d.class === 'PEDESTRIAN' ? 'rgba(52, 211, 153, 0.8)'
                                                 : 'rgba(245, 158, 11, 0.8)';
      this._box(ctx, proj, d.position[0], d.position[1], d.bbox.length_m,
                d.bbox.width_m, d.heading_rad);
    }
  }

  _tracks(ctx, proj, f, selected) {
    for (const t of f.tracks || []) {
      const [x, z] = t.position;
      const { cx, cy } = proj.project(x, z);
      const ped = t.class === 'PEDESTRIAN';
      const sel = selected === t.track_id;
      ctx.strokeStyle = ped ? 'rgba(52, 211, 153, 0.85)' : 'rgba(245, 158, 11, 0.85)';
      ctx.lineWidth = sel ? 2.5 : 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(4, (ped ? 0.6 : 1.4) * proj.scale), 0, Math.PI * 2);
      ctx.stroke();
      const [vx, vz] = t.velocity || [0, 0];
      if (Math.hypot(vx, vz) > 0.3) {               // 1 s of travel
        const e = proj.project(x + vx, z + vz);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(e.cx, e.cy);
        ctx.stroke();
      }
      if (sel) {
        ctx.fillStyle = 'rgba(226, 232, 240, 0.95)';
        ctx.font = '11px system-ui, sans-serif';
        ctx.fillText(`${t.track_id.split('_').pop()} ${t.speed_mps.toFixed(1)} m/s`,
                     cx + 8, cy - 8);
      }
    }
  }

  _prediction(ctx, proj, pred) {
    if (!pred || !pred.horizons) return;
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    pred.horizons.forEach((h, i) => {
      const p = proj.project(h.position[0], h.position[1]);
      if (i) ctx.lineTo(p.cx, p.cy); else ctx.moveTo(p.cx, p.cy);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

if (typeof window !== 'undefined') {
  window.AIPerceptionRenderer = AIPerceptionRenderer;
  console.info('[AIPerceptionRenderer] class registered');
}
