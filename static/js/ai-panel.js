/**
 * @file ai-panel.js
 * @description AI decision layer + simulated-LiDAR perception panels, and
 *              the data store the map overlay (AIPerceptionRenderer) reads.
 *
 * Everything shown comes from the server as measured:
 *   GET /api/ai/status          mode (live | local | fallback | off), latency,
 *                               counts -- never an asserted "AI active"
 *   GET /api/ai/decisions       the causal ledger (simulation time)
 *   GET /api/perception         simulated-LiDAR frames: detections, tracks
 *   GET /api/perception/object  one track's chain: points -> cluster ->
 *                               detection -> track -> prediction -> decisions
 *
 * Owns window.aiPerceptionStore; the renderer only reads it.
 */
'use strict';

(function () {
  const store = window.aiPerceptionStore = {
    mode: 'TRACKS',                 // OFF | DETECTIONS | TRACKS | POINTS
    frames: [],
    decisions: [],
    status: null,
    selectedTrack: null,
    selectedDetail: null,
  };
  try {
    const saved = localStorage.getItem('aiPerceptionMode');
    if (['OFF', 'DETECTIONS', 'TRACKS', 'POINTS'].includes(saved)) store.mode = saved;
  } catch (_) { /* storage unavailable: default mode */ }

  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const num = (v, d = 1) => (v == null || Number.isNaN(Number(v))) ? '—' : Number(v).toFixed(d);

  const MODE_STYLE = {
    live:     ['LIVE LLM', 'var(--accent-green,#34d399)', 'Hosted model'],
    local:    ['LOCAL', 'var(--accent-cyan,#22d3ee)', 'Model server on this machine'],
    fallback: ['FALLBACK', 'var(--accent-amber,#f59e0b)', 'Deterministic rules decide — no AI model is running'],
    replay:   ['REPLAY', 'var(--accent-cyan,#22d3ee)', 'Recorded model responses'],
    test:     ['TEST', 'var(--accent-amber,#f59e0b)', 'Test stand-in, not a model'],
    off:      ['OFF', 'var(--text-muted,#94a3b8)', 'Decision layer disabled'],
  };

  const PROVIDER_NAME = { openrouter: 'OpenRouter', anthropic: 'Anthropic',
    openai: 'OpenAI-compatible', mock: 'mock (test)' };

  // Shown when the last model answer was thrown away rather than executed.
  const SUPERSEDED_STYLE = ['STALE / REJECTED', 'var(--accent-amber,#f59e0b)'];

  function providerLabel(d) {
    if (!d.provider || d.provider === 'none') return 'none — not configured';
    if (d.provider === 'openai' && (d.provider_detail || {}).native_openai) return 'OpenAI';
    return PROVIDER_NAME[d.provider] || d.provider;
  }

  // Whether the configured provider can be asked -- NOT whether it decided.
  function advisoryText(d) {
    switch (d.provider_state) {
      case 'connected': return 'CONNECTED';
      case 'pending': return 'READY — no answer yet';
      case 'failed': return `FAILED — ${d.provider_error || 'error'}`;
      case 'configured_unavailable': return `UNAVAILABLE — ${d.unavailable_reason || 'cannot run'}`;
      case 'forced_fallback': return 'FORCED OFF by operator';
      case 'budget_exhausted': return 'BUDGET USED UP';
      case 'rate_limited': return 'RATE-LIMITED';
      case 'replay': return 'REPLAY';
      default: return 'NOT CONFIGURED';
    }
  }

  // ── markup (inserted into the Telemetry panel) ────────────────────────
  function mount() {
    const host = document.getElementById('ai-panels');
    if (!host) return false;
    host.innerHTML = `
      <div class="panel-section">
        <div class="section-label">AI decision layer <span class="research-pill" id="ai-mode-pill">…</span></div>
        <div class="section-content">
          <div class="research-note" id="ai-mode-note"></div>
          <div class="research-rows">
            <div class="research-row"><span class="rr-label">Real-time controller</span><span class="rr-value" id="ai-rt-controller">DETERMINISTIC · always in control</span></div>
            <div class="research-row"><span class="rr-label">Provider</span><span class="rr-value muted" id="ai-provider">—</span></div>
            <div class="research-row"><span class="rr-label">Model</span><span class="rr-value muted" id="ai-model">—</span></div>
            <div class="research-row"><span class="rr-label">LLM advisory</span><span class="rr-value muted" id="ai-advisory">—</span></div>
            <div class="research-row"><span class="rr-label">LLM status</span><span class="rr-value muted" id="ai-llm-status">—</span></div>
            <div class="research-row"><span class="rr-label">Connection</span><span class="rr-value muted" id="ai-connection">—</span></div>
            <div class="research-row"><span class="rr-label">Model calls</span><span class="rr-value muted" id="ai-calls">—</span></div>
            <div class="research-row"><span class="rr-label">Latency last · p50 / p95</span><span class="rr-value muted" id="ai-latency">—</span></div>
            <div class="research-row"><span class="rr-label">Decisions</span><span class="rr-value muted" id="ai-decisions">—</span></div>
            <div class="research-row"><span class="rr-label">Source</span><span class="rr-value muted" id="ai-source">—</span></div>
            <div class="research-row"><span class="rr-label">Accepted / modified / rejected</span><span class="rr-value muted" id="ai-validator">—</span></div>
            <div class="research-row"><span class="rr-label">Stale answers rejected</span><span class="rr-value muted" id="ai-stale">—</span></div>
            <div class="research-row"><span class="rr-label">Changed a vehicle</span><span class="rr-value muted" id="ai-applied">—</span></div>
          </div>
          <div class="ai-subhead">Current decision</div>
          <div class="ai-chain" id="ai-current">No decision yet.</div>
        </div>
      </div>
      <div class="panel-section">
        <div class="section-label">Perception <span class="research-pill" style="color:var(--accent-amber,#f59e0b)">simulated LiDAR</span></div>
        <div class="section-content">
          <div class="ai-toggle" id="lidar-mode-toggle" role="group" aria-label="LiDAR map layer">
            <button class="chip" data-mode="OFF" type="button">Off</button>
            <button class="chip" data-mode="DETECTIONS" type="button">Detections</button>
            <button class="chip" data-mode="TRACKS" type="button">Tracks</button>
            <button class="chip" data-mode="POINTS" type="button">Point cloud</button>
          </div>
          <div class="research-rows" id="lidar-sensors"></div>
          <div class="ai-objects" id="lidar-objects"></div>
          <div class="ai-chain" id="lidar-object-detail" hidden></div>
          <div class="research-note">Points are ray-cast against simulation geometry;
            detection, tracking and prediction work from those points only.</div>
        </div>
      </div>`;
    host.querySelectorAll('#lidar-mode-toggle .chip').forEach((b) => {
      b.addEventListener('click', () => {
        store.mode = b.dataset.mode;
        try { localStorage.setItem('aiPerceptionMode', store.mode); } catch (_) {}
        renderToggle();
        pollPerception(true);
      });
    });
    renderToggle();
    return true;
  }

  function renderToggle() {
    document.querySelectorAll('#lidar-mode-toggle .chip').forEach((b) => {
      const on = b.dataset.mode === store.mode;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }

  function set(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  // ── status ────────────────────────────────────────────────────────────
  // provider_state (server: AIRuntime.provider_state) -> connection text
  function connectionText(d) {
    switch (d.provider_state) {
      case 'connected': return 'connected — last model call succeeded';
      case 'pending': return 'configured — awaiting first model answer';
      case 'failed': return `FAILED — ${d.provider_error || 'error'}`;
      case 'configured_unavailable': return 'UNAVAILABLE — provider configured but cannot run';
      case 'forced_fallback': return 'fallback forced by operator';
      case 'budget_exhausted': return 'request budget used up — fallback only';
      case 'rate_limited': return `RATE-LIMITED (HTTP 429) — retry in ${num(d.rate_limit_cooldown_s, 0)} s`;
      case 'replay': return 'replaying recorded answers';
      default: return 'no provider configured';
    }
  }

  function llmStatusText(d, c) {
    const staleModel = (c.stale_llm || 0) + (c.stale_test || 0);
    const stale = staleModel ? ` · ${staleModel} answer${staleModel === 1 ? '' : 's'} too late (rejected)` : '';
    switch (d.provider_state) {
      case 'connected':
        return (d.last_decision_source === 'llm' ? 'available — answer in use' : 'available — last answer not used') + stale;
      case 'budget_exhausted': {
        const b = d.llm_budget || {};
        return `budget exhausted (${b.used}/${b.max_requests})` + stale;
      }
      case 'rate_limited': return 'rate-limited (HTTP 429), cooling down' + stale;
      case 'pending': return 'waiting for first answer' + stale;
      case 'failed': return `failed (${d.provider_error || 'error'})` + stale;
      case 'configured_unavailable': return 'configured, unavailable' + stale;
      case 'not_configured': return 'not configured';
      default: return (d.provider_state || 'unknown') + stale;
    }
  }

  function renderStatus(d) {
    store.status = d;
    const mode = d.mode || 'fallback';
    const state = d.provider_state;
    let [label, colour, note] = MODE_STYLE[mode] || [String(mode).toUpperCase(), '', ''];
    // A configured or reachable model is not a model deciding. LIVE LLM /
    // LOCAL only when the last cycle was answered by a model decision that
    // passed schema, safety and freshness validation and had something
    // executed (server: llm_executing). A model answer thrown away as stale
    // or rejected says so; anything else is the deterministic fallback.
    const modelNotUsed = (mode === 'live' || mode === 'local') && !d.llm_executing;
    const superseded = ['stale', 'rejected'].includes(d.last_cycle_outcome);
    if (modelNotUsed) [label, colour] = superseded ? SUPERSEDED_STYLE : MODE_STYLE.fallback;
    const pill = document.getElementById('ai-mode-pill');
    if (pill) { pill.textContent = label; pill.style.color = colour; }
    let text = note;
    if (state === 'configured_unavailable') {
      text = `LIVE CONFIGURED — PROVIDER UNAVAILABLE. ${d.unavailable_reason || ''} Fallback rules are active.`;
    } else if (state === 'failed') {
      text = `Provider ${d.provider} / ${d.model} FAILED (${d.provider_error}). Fallback rules are active; the model is retried every cycle.`;
    } else if (state === 'not_configured' && mode === 'fallback') {
      text += `. ${d.unavailable_reason || 'No provider credential is configured.'}`;
    } else if (state === 'pending') {
      text = `Model ${d.provider} / ${d.model} configured — first answer pending. ` +
        'The deterministic controller and fallback rules are in control.';
    } else if (modelNotUsed && superseded) {
      text = `Model ${d.provider} / ${d.model}: the last answer was ` +
        (d.last_cycle_outcome === 'stale' ? 'too late (stale)' : 'rejected by validation') +
        ' and was not executed; the deterministic fallback answered that cycle.';
    } else if (modelNotUsed) {
      text = `Model ${d.provider} / ${d.model} is reachable, but the last decision ` +
        (d.last_cycle_outcome === 'no_action' ? 'from the model proposed nothing to execute'
          : 'came from the fallback rules') +
        (d.rejected_model_decisions ? ` (${d.rejected_model_decisions} model answers rejected by validation)` : '') + '.';
    } else if (state === 'connected') {
      text += ' — decisions are coming from the model.';
    } else if (state === 'budget_exhausted') {
      const b = d.llm_budget || {};
      text = `Model request budget used up (${b.used} of ${b.max_requests}, KESKUSTORI_AI_MAX_REQUESTS). Fallback rules are active.`;
    } else if (state === 'rate_limited') {
      text = `Provider ${d.provider} rate-limited the requests (HTTP 429). Fallback rules are active until the cool-down ends.`;
    }
    // FALLBACK names who decided the LAST advisory cycle, not whether the
    // simulation's safety behaviour is running: emergency yielding, the
    // corridor, pull-aside manoeuvres and signal preemption are
    // deterministic engine rules and never wait for the model.
    if (label === MODE_STYLE.fallback[0] || label === SUPERSEDED_STYLE[0]) {
      label = label === MODE_STYLE.fallback[0] ? 'DETERMINISTIC / FALLBACK' : label;
      if (pill) pill.textContent = label;
      text += ' FALLBACK = the deterministic real-time controller is deciding;' +
        ' emergency yielding, corridor and preemption do not depend on the LLM.';
    }
    set('ai-mode-note', text);
    const dl = d.decision_layer || {};
    const c = (dl.ai || {}).counts || {};
    set('ai-llm-status', llmStatusText(d, c));
    const ex = dl.executor || {};
    // the tier the server reported using, else the one requested
    const pd = d.provider_detail || {};
    const servedTier = (pd.last_call || {}).service_tier;
    set('ai-provider', providerLabel(d) + (servedTier ? ` · tier ${servedTier}`
      : pd.service_tier ? ` · tier ${pd.service_tier} requested` : ''));
    set('ai-model', d.model || '—');
    set('ai-advisory', advisoryText(d));
    set('ai-connection', connectionText(d));
    const pc = d.provider_calls;
    const failed = pc ? Object.values(pc.failures || {}).reduce((a, b) => a + b, 0) : 0;
    const bud = d.llm_budget || {};
    set('ai-calls', pc ? `${pc.requests} sent · ${pc.successes} ok · ${failed} failed` +
      (pc.last_error_category ? ` (last: ${pc.last_error_category})` : '') +
      (bud.max_requests != null ? ` · budget ${bud.used}/${bud.max_requests}` : '') +
      (d.rejected_model_decisions ? ` · ${d.rejected_model_decisions} answers rejected` : '') : 'none');
    const lat = d.latency_ms || {};
    set('ai-latency', lat.n ? `${num(d.last_latency_ms, 0)} ms · ${num(lat.p50, 0)} / ${num(lat.p95, 0)} ms (n=${lat.n})`
      : (pc && pc.requests ? 'no successful model calls' : 'no model calls'));
    set('ai-decisions', `${c.cycles || 0}`);
    const src = d.decision_sources || {};
    set('ai-source', Object.keys(src).length
      ? ['llm', 'fallback', 'replay', 'test'].filter((k) => src[k])
          .map((k) => `${k === 'llm' ? 'LLM' : k} ${src[k]}`).join(' · ') +
        (c.malformed ? ` · ${c.malformed} malformed` : '')
      : '—');
    set('ai-validator', `${c.items_accepted || 0} / ${c.items_modified || 0} / ${c.items_rejected || 0}`);
    const staleModel = (c.stale_llm || 0) + (c.stale_test || 0);
    set('ai-stale', `${c.items_stale || 0} items` +
      (staleModel ? ` · ${staleModel} model answer${staleModel === 1 ? '' : 's'} too late` : ''));
    set('ai-applied', `speed ${ex.speed_applied || 0} · priority ${ex.priority_applied || 0} · route ${ex.route_taken || 0}` +
      (ex.speed_never_binding ? ` · ${ex.speed_never_binding} never binding` : ''));
  }

  // ── current decision: the causal chain ───────────────────────────────
  const STEP = {
    AI_PERCEPTION: 'Perception', AI_PREDICTION: 'Prediction', AI_DECISION: 'Decision',
    SAFETY_VALIDATION: 'Validation', ACTION_APPLIED: 'Vehicle', ACTION_RESULT: 'Result',
  };

  function describe(ev) {
    switch (ev.type) {
      case 'AI_PERCEPTION': {
        const f = ev.by_fusion || {};
        return `${ev.objects} objects (LiDAR+V2X ${f['lidar+v2x'] || 0}, LiDAR ${f.lidar_only || 0}, V2X ${f.v2x_only || 0})` +
          (ev.emergency && ev.emergency.length ? ` · EVA ${ev.emergency.join(', ')}` : '');
      }
      case 'AI_PREDICTION': {
        const c = (ev.conflicts || [])[0];
        return c ? `${c.a} / ${c.b}: ${c.time_to_conflict_s == null ? 'closest' : 'conflict in ' + num(c.time_to_conflict_s) + ' s'}, p=${num(c.probability, 2)}`
                 : 'no predicted conflict';
      }
      case 'AI_DECISION':
        return ev.malformed ? 'malformed output — rejected' :
          `${ev.actions} speed · ${ev.priority_requests} priority · ${ev.route_preferences} route — ${ev.explanation || ''}`;
      case 'SAFETY_VALIDATION': {
        const items = (ev.items || []).filter((i) => i.kind !== 'hazard').map((i) =>
          `${i.target || i.kind}: ${i.status}` + (i.reasons && i.reasons.length ? ` (${i.reasons[0]})` : '')).join('; ');
        return `${ev.decision_status}${items ? ' — ' + items : ''}`;
      }
      case 'ACTION_APPLIED':
        if (ev.kind === 'speed') return `${ev.vehicle_id} ${ev.action_type}: ${num(ev.speed_before_mps)} → ${num(ev.commanded_with_ai_mps)} m/s (without AI ${num(ev.commanded_without_ai_mps)})`;
        if (ev.kind === 'priority') return `priority for ${ev.vehicle_id} at ${ev.intersection_id} (${ev.group})` +
          (ev.engine_already_requesting ? ', engine was already requesting' : '');
        return `${ev.vehicle_id} took ${ev.movement} at ${ev.intersection_id}`;
      case 'ACTION_RESULT':
        if (ev.kind === 'speed') return ev.bound
          ? `min ${num(ev.min_speed_mps)} m/s · nearest pedestrian ${num(ev.min_pedestrian_distance_m)} m · collision ${ev.in_collision_during_advisory ? 'YES' : 'none'}`
          : 'never binding — deterministic layer was already slower';
        if (ev.kind === 'priority') return `${ev.vehicle_id}'s signal ${ev.signal_for_group}, preemption ${ev.preemption}`;
        return ev.outcome;
      default: return '';
    }
  }

  function renderDecisions(list) {
    store.decisions = list;
    const el = document.getElementById('ai-current');
    if (!el) return;
    const d = list.find((x) => x.events.some((e) => e.type === 'ACTION_APPLIED')) || list[0];
    if (!d) { el.textContent = 'No decision yet.'; return; }
    const src = d.decision_source === 'llm'
      ? `Source: LLM ${d.model || ''}${d.latency_ms != null ? ` (${num(d.latency_ms, 0)} ms)` : ''}`
      : d.decision_source === 'fallback'
        ? `Source: fallback rules${d.provider_error ? ` (LLM ${d.provider_error})` : ''}`
        : `Source: ${d.decision_source || d.source}`;
    el.innerHTML = `<div class="ai-chain-head">${esc(d.decision_id)} · ${esc(d.scope)} · ${esc(src)} · t=${num(d.sim_time)} s</div>` +
      d.events.map((ev) => `<div class="ai-chain-step"><span class="ai-step-name">${STEP[ev.type]}</span>` +
        `<span class="ai-step-text">${esc(describe(ev))}</span></div>`).join('');
  }

  // ── perception ───────────────────────────────────────────────────────
  function renderPerception(data) {
    store.frames = data.frames || [];
    const rows = document.getElementById('lidar-sensors');
    if (rows) {
      rows.innerHTML = store.frames.map((f) => {
        const s = f.sensor || {};
        const name = s.mount === 'vehicle' ? `roof · ${s.vehicle_id}` : 'Keskustori RSU';
        return `<div class="research-row"><span class="rr-label">${esc(name)}</span>` +
          `<span class="rr-value">${f.scan.points} pts · ${f.detections.length} det · ${f.tracks.length} tracks</span></div>`;
      }).join('') || '<div class="research-note">No sensor frame yet.</div>';
    }
    const objs = document.getElementById('lidar-objects');
    if (objs) {
      const tracks = [];
      store.frames.forEach((f) => f.tracks.forEach((t) => tracks.push(t)));
      tracks.sort((a, b) => a.track_id.localeCompare(b.track_id));
      const shown = tracks.slice(0, 10);
      const label = (t) => `${t.class === 'PEDESTRIAN' ? 'Pedestrian' : 'Vehicle'} ` +
        `${t.track_id.split('_').pop()} · ${num(t.speed_mps)} m/s`;
      const key = shown.map((t) => t.track_id).join('|');
      if (objs.dataset.key !== key) {
        // Rebuild only when the SET of objects changes: rebuilding every
        // poll replaced the button under the pointer and lost clicks.
        objs.dataset.key = key;
        objs.innerHTML = shown.map((t) =>
          `<button type="button" class="ai-object" data-track="${esc(t.track_id)}">${esc(label(t))}</button>`).join('');
      } else {
        shown.forEach((t, i) => { objs.children[i].textContent = label(t); });
      }
      Array.from(objs.children).forEach((b) =>
        b.classList.toggle('active', b.dataset.track === store.selectedTrack));
      if (!objs.dataset.bound) {
        objs.dataset.bound = '1';
        objs.addEventListener('click', (ev) => {
          const b = ev.target.closest('.ai-object');
          if (b) select(b.dataset.track);
        });
      }
    }
  }

  async function select(trackId) {
    store.selectedTrack = store.selectedTrack === trackId ? null : trackId;
    const el = document.getElementById('lidar-object-detail');
    if (!store.selectedTrack) { store.selectedDetail = null; if (el) el.hidden = true; return; }
    try {
      const r = await fetch(`/api/perception/object/${encodeURIComponent(trackId)}`);
      const d = await r.json();
      if (d.status !== 'ok') throw new Error(d.message);
      store.selectedDetail = d;
      const det = d.detection || {};
      const t = d.track;
      const assoc = t.map || {};
      const p = (d.prediction.horizons || []).filter((h) => [1, 2, 3].includes(h.horizon_s));
      el.hidden = false;
      el.innerHTML = [
        ['Points', `${d.raw_points} returns (simulated LiDAR)`],
        ['Detection', `${esc(det.class)} · ${num(det.bbox && det.bbox.length_m)} × ${num(det.bbox && det.bbox.width_m)} m, ${num(det.height_m)} m high · score ${num(det.confidence, 2)}`],
        ['Track', `${esc(t.track_id)} · ${num(t.speed_mps)} m/s · age ${num(t.age_s)} s · ±${num(t.position_sigma_m, 2)} m` +
          (assoc.lane_id ? ` · ${esc(assoc.lane_id)}` : '') +
          (assoc.distance_to_stop_line_m != null ? `, ${num(assoc.distance_to_stop_line_m, 0)} m to stop line` : '') +
          (assoc.crosswalk_id ? ` · on ${esc(assoc.crosswalk_id)}` : '')],
        ['Prediction', `${esc(d.prediction.model)} · ` + p.map((h) => `${h.horizon_s} s ±${num(h.sigma_m)} m`).join(', ')],
        ['Decisions', d.cited_by_decisions.length
          ? d.cited_by_decisions.map((c) => `${esc(c.decision_id)} ${esc(c.summary.status)}`).join(', ') : 'not cited'],
      ].map(([k, v]) => `<div class="ai-chain-step"><span class="ai-step-name">${k}</span><span class="ai-step-text">${v}</span></div>`).join('');
    } catch (err) {
      store.selectedDetail = null;
      if (el) { el.hidden = false; el.textContent = `No longer tracked (${err.message}).`; }
    }
  }

  // ── polling ──────────────────────────────────────────────────────────
  let lastPoints = 0;
  async function pollPerception(force) {
    const now = Date.now();
    const wantPoints = store.mode === 'POINTS' && (force === true || now - lastPoints > 1000);
    try {
      const d = await fetch(`/api/perception${wantPoints ? '?points=true' : ''}`).then((r) => r.json());
      if (wantPoints) lastPoints = now;
      else if (store.mode === 'POINTS') {           // keep the last point set
        (d.frames || []).forEach((f) => {
          const old = store.frames.find((o) => o.sensor.sensor_id === f.sensor.sensor_id);
          if (old && old.points) f.points = old.points;
        });
      }
      renderPerception(d);
    } catch (_) { /* server busy: keep last frame */ }
  }

  async function pollAI() {
    try {
      const [s, d] = await Promise.all([
        fetch('/api/ai/status').then((r) => r.json()),
        fetch('/api/ai/decisions?limit=12').then((r) => r.json()),
      ]);
      renderStatus(s);
      renderDecisions(d.decisions || []);
    } catch (_) { /* keep last */ }
  }

  function start() {
    if (!mount()) return;
    pollAI();
    pollPerception(true);
    setInterval(pollPerception, 500);
    setInterval(pollAI, 1000);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
