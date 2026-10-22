/**
 * @file rendering-bootstrap.js
 * @description Wires the complete 2D rendering infrastructure into the page.
 *
 * Execution order:
 *   1. Wait for DOMContentLoaded
 *   2. Fetch /api/road-network → roadNetworkAdapter → RenderNetwork
 *   3. Load OSMSupplementProvider
 *   4. Construct SimProjector, MapLayerManager, ViewModeController, MapInteraction
 *   5. Register all layer renderers
 *   6. Initialize MapLayerManager → starts render loop
 *   7. Wire window.updateVehicles / window.updateMessages hooks
 *   8. Expose window.mapRenderer for console inspection and testing
 *
 * Isolation contract:
 *   - Does NOT modify main-app.js or KeskustoriApp in any way
 *   - Does NOT share state with Three.js renderer
 *   - The only shared resources are the DOM canvas elements
 *   - If bootstrap fails at any step, it logs clearly and stops gracefully
 *
 * @module rendering/core/rendering-bootstrap
 */

'use strict';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** Road network API endpoint. */
const ROAD_NETWORK_ENDPOINT = '/api/road-network';

/** Supplement data paths (empty JSON files are fine — 404 is handled). */
const SUPPLEMENT_PATHS = {
    buildings  : '/static/data/static/buildings.json',
    vegetation : '/static/data/static/vegetation.json',
    water      : '/static/data/static/water.json',
    urban      : '/static/data/static/urban.json',
};

// ---------------------------------------------------------------------------
// Bootstrap entry point
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
    // Small delay to let other DOMContentLoaded handlers (UI wiring, etc.) run first.
    // The 2D pipeline has no dependency on any legacy app initialisation.
    setTimeout(() => _boot().catch(_fatalError), 50);
});

// ---------------------------------------------------------------------------
// Main bootstrap sequence
// ---------------------------------------------------------------------------

/**
 * Full async bootstrap sequence.
 * Each step is clearly labelled so failures are easy to diagnose.
 * @returns {Promise<void>}
 */
async function _boot() {
    console.info('[Bootstrap] 2D rendering bootstrap starting...');

    // ── Step 1: Acquire canvas elements ────────────────────────────────────
    const simCanvas = document.getElementById('sim-canvas');
    const mapCanvas = document.getElementById('map-canvas');

    if (!simCanvas) throw new Error('[Bootstrap] #sim-canvas not found in DOM');
    if (!mapCanvas) throw new Error('[Bootstrap] #map-canvas not found in DOM');

    console.info('[Bootstrap] Step 1 ✓ — canvases acquired',
        '| sim-canvas:', simCanvas.id,
        '| map-canvas:', mapCanvas.id);

    // ── Step 2: Fetch road network from backend ─────────────────────────────
    // NOTE: The previous Step 2 waited for window.app (KeskustoriApp), but
    // main-app.js is not loaded in index.html, so window.app was never set
    // and the 10-second timeout killed the entire bootstrap before it touched
    // the network or canvas. The 2D pipeline has no runtime dependency on
    // KeskustoriApp; that gate has been removed.
    const apiJson = await _fetchRoadNetwork();
    console.info('[Bootstrap] Step 2 ✓ — road network fetched');

    // ── Step 3: Adapt to RenderNetwork ─────────────────────────────────────
    if (typeof window.roadNetworkAdapter !== 'function') {
        throw new Error('[Bootstrap] roadNetworkAdapter not loaded — check script order');
    }
    const rawNetwork = window.roadNetworkAdapter(apiJson);

    if (!rawNetwork || typeof rawNetwork !== 'object') {
        throw new Error('[Bootstrap] roadNetworkAdapter returned null/undefined');
    }

    // The adapter returns `roads` (not `ways`).
    // RoadRenderer reads network.roads — this must be preserved here.
    const network = {
        ...rawNetwork,
        roads         : Array.isArray(rawNetwork.roads)         ? [...rawNetwork.roads]         : (Array.isArray(rawNetwork.ways) ? [...rawNetwork.ways] : []),
        intersections : Array.isArray(rawNetwork.intersections) ? rawNetwork.intersections       : [],
        signals       : Array.isArray(rawNetwork.signals)       ? rawNetwork.signals             : [],
        sidewalks     : Array.isArray(rawNetwork.sidewalks)     ? rawNetwork.sidewalks           : [],
        crosswalks    : Array.isArray(rawNetwork.crosswalks)    ? rawNetwork.crosswalks          : [],
        stopLines     : Array.isArray(rawNetwork.stopLines)     ? rawNetwork.stopLines           : [],
        spawnPoints   : Array.isArray(rawNetwork.spawnPoints)   ? rawNetwork.spawnPoints         : [],
        bounds        : rawNetwork.bounds || { min_x: 0, max_x: 800, min_z: 0, max_z: 800 },
        meta          : rawNetwork.meta   || {},
    };

    console.info('[Bootstrap] Step 3 ✓ — RenderNetwork built:', {
        roads         : network.roads.length,
        intersections : network.intersections.length,
        signals       : network.signals.length,
        sidewalks     : network.sidewalks.length,
        crosswalks    : network.crosswalks.length,
    });

    // ── Step 4: Load OSM supplement ─────────────────────────────────────────
    if (!window.OSMSupplementProvider && window.OSMSupplement) {
        window.OSMSupplementProvider = window.OSMSupplement;
    }
    if (typeof window.OSMSupplementProvider !== 'function') {
        throw new Error('[Bootstrap] OSMSupplementProvider not loaded — check script order');
    }
    const supplement = new window.OSMSupplementProvider(SUPPLEMENT_PATHS);
    await supplement.load();
    console.info('[Bootstrap] Step 4 ✓ — supplement loaded');

    // ── Step 5: Construct SimProjector and fit to world bounds ─────────────
    if (typeof window.SimProjector !== 'function') {
        throw new Error('[Bootstrap] SimProjector not loaded — check script order');
    }
    // Bounds must cover every rendered feature, not just road centrelines —
    // buildings (and, when present, vegetation/water) can extend past the
    // road network's own extent, so they're folded into the fit bounds here.
    // This is recomputed from live data on every call, so a fit/reset control
    // always reflects whatever is actually loaded, not a cached snapshot.
    const computeDisplayBounds = () => _computeDisplayBounds(network, supplement);

    const projector = new window.SimProjector(mapCanvas, computeDisplayBounds());
    projector.resize();   // set physical pixel buffer from real CSS dimensions
    projector.fit();      // fit the FULL world bounds into the canvas — origin/scale valid

    // ── Default view ───────────────────────────────────────────────────────
    // fit() frames the WHOLE 1100 x 1180 m network, which puts a 4.5 m car
    // at about 3 px and every building under a pixel of wall height — the
    // city collapses into a network diagram and nothing in it is
    // identifiable without zooming. The application instead opens on the
    // view the map itself declares (metadata.default_view: the main square
    // junction, framed to a stated width in metres), so the opening frame
    // shows a real street scene at a scale where vehicles, pedestrians,
    // crossings and building frontages are all legible.
    //
    // The full-city view is never lost: double-click (map-interaction.js)
    // calls refitToNetwork() below, and scrolling out reaches it too.
    const defaultView = _resolveDefaultView(network, computeDisplayBounds(), projector);
    projector.animateTo(defaultView.x, defaultView.z, defaultView.scale, 0);
    projector.defaultView = defaultView;

    // NOTE: fitIntersections() used to be called here to "nicely" frame the
    // intersection cluster. That crops the view to only the bounding box of
    // intersection *centres*, which excludes every road's far end (spawn
    // approaches) and any block lying outside that tight box — the city
    // reads as a handful of disconnected line fragments floating in empty
    // space instead of a connected network. fit() over the full network
    // bounds is what makes the whole connected city visible on load.
    //
    // refitToNetwork() re-derives bounds from the live network/supplement
    // data and re-fits — this is what the existing double-click-to-reset
    // interaction (map-interaction.js) calls, so "reset view" never falls
    // back to a stale bounding box.
    projector.refitToNetwork = () => {
        projector.setBounds(computeDisplayBounds());
        projector.fit();
    };
    window._simProjector = projector;

    console.info('[Bootstrap] Step 5 ✓ — SimProjector ready, scale:', projector.scale.toFixed(4));

    // ── Step 6: Construct MapLayerManager ──────────────────────────────────
    if (typeof window.MapLayerManager !== 'function') {
        throw new Error('[Bootstrap] MapLayerManager not loaded — check script order');
    }
    const layerManager = new window.MapLayerManager(mapCanvas, projector, network, supplement);
    console.info('[Bootstrap] Step 6 ✓ — MapLayerManager constructed');

    // ── Step 7: Register layer renderers ───────────────────────────────────
    _registerLayers(layerManager, network, supplement);
    console.info('[Bootstrap] Step 7 ✓ — layers registered');

    // ── Step 8: Construct ViewModeController ───────────────────────────────
    // IMPORTANT: initialMode is MAP_2D — the 2D pipeline is the active renderer.
    // SIM_3D mode hides #map-canvas (display:none, opacity:0) and pauses the
    // render loop, so nothing would ever appear on screen.
    if (typeof window.ViewModeController !== 'function') {
        throw new Error('[Bootstrap] ViewModeController not loaded — check script order');
    }
    const viewController = new window.ViewModeController(
        simCanvas, mapCanvas, layerManager,
        { initialMode: 'MAP_2D' }
    );
    console.info('[Bootstrap] Step 8 ✓ — ViewModeController ready, mode:', viewController.mode);

    // ── Step 9: Initialize MapLayerManager (starts render loop) ────────────
    await layerManager.initialize();
    console.info('[Bootstrap] Step 9 ✓ — render loop started');

    // ── Step 9a: Wire vehicle update hook ──────────────────────────────────
    // api-client.js calls window.updateVehicles(data.vehicles) at up to 10 Hz.
    // We install that hook here, after initialize(), so the renderer instance
    // is guaranteed to be ready before any poll result can arrive.
    const vehicleLayer = layerManager.getLayer('VehicleOverlayRenderer');
    if (vehicleLayer && typeof vehicleLayer.updateVehicles === 'function') {
        window.updateVehicles = (vehicles, tick) => {
            vehicleLayer.updateVehicles(vehicles, tick);
            layerManager.markDirty();
        };
        console.info('[Bootstrap] Step 9a ✓ — window.updateVehicles wired to VehicleOverlayRenderer');
    } else {
        window.updateVehicles = () => {};
        console.warn('[Bootstrap] Step 9a ⚠ — VehicleOverlayRenderer not found; updateVehicles is a no-op');
    }

    // ── Step 9b: Wire traffic-light update hook ─────────────────────────────
    const signalLayer = layerManager.getLayer('TrafficSignalRenderer');
    if (signalLayer && typeof signalLayer.updateSignals === 'function') {
        window.updateTrafficLights = (lights) => {
            signalLayer.updateSignals(lights);
            layerManager.markDirty();
        };
        console.info('[Bootstrap] Step 9b ✓ — window.updateTrafficLights wired to TrafficSignalRenderer');
    } else {
        window.updateTrafficLights = () => {};
        console.warn('[Bootstrap] Step 9b ⚠ — TrafficSignalRenderer.updateSignals not found');
    }

    // ── Step 9c: Wire V2V message update hook ──────────────────────────────
    if (window.v2vMessageStore) {
        window.updateMessages = (messages, vehicles, state) => {
            window.v2vMessageStore.updateVehiclePositions(vehicles);
            window.v2vMessageStore.update(messages, state.tick);
            layerManager.markDirty();
        };
        console.info('[Bootstrap] Step 9c ✓ — window.updateMessages wired to V2VMessageStore');
    } else {
        window.updateMessages = () => {};
        console.warn('[Bootstrap] Step 9c ⚠ — V2VMessageStore not found; updateMessages is a no-op');
    }

    // ── Step 10: Force one dirty frame so roads appear immediately ──────────
    layerManager.markDirty();

    // ── Step 11: Construct MapInteraction ──────────────────────────────────
    if (typeof window.MapInteraction !== 'function') {
        throw new Error('[Bootstrap] MapInteraction not loaded — check script order');
    }
    const interaction = new window.MapInteraction(mapCanvas, projector, layerManager);
    interaction.enable();   // MAP_2D mode — interaction active immediately
    console.info('[Bootstrap] Step 11 ✓ — MapInteraction enabled');

    // ── Step 12: Expose for testing and external UI wiring ─────────────────
    window.mapRenderer = Object.freeze({
        projector,
        layerManager,
        viewController,
        interaction,
        network,
        supplement,
    });

    // Camera control helpers for UI panels and vehicle list
    window.followVehicle = (uid) => {
        if (typeof projector.followVehicle === 'function') {
            projector.followVehicle(uid);
            layerManager.markDirty();
            console.info('[Bootstrap] followVehicle()', uid);
        }
    };
    window.stopFollow = () => {
        if (typeof projector.stopFollow === 'function') {
            projector.stopFollow();
            layerManager.markDirty();
            console.info('[Bootstrap] stopFollow()');
        }
    };

    console.info(
        '%c[Bootstrap] 2D rendering infrastructure READY ✓',
        'color: #00d4ff; font-weight: bold; font-size: 13px'
    );
    console.info('[Bootstrap] Access via window.mapRenderer');
    console.info('[Bootstrap] Camera: window.followVehicle(uid) / window.stopFollow() / Escape key');
}

// ---------------------------------------------------------------------------
// Layer registration
// ---------------------------------------------------------------------------

/**
 * Registers all layer renderers in render order (bottom → top).
 * Layers whose constructor is not yet defined are silently skipped.
 *
 * @param {MapLayerManager} mgr
 * @param {object} network
 * @param {object} supplement
 */
function _registerLayers(mgr, network, supplement) {
    const layerDefs = [
        // [name,                  Constructor,                     phase]
        ['TerrainRenderer',        window.TerrainRenderer,          1],
        ['WaterRenderer',          window.WaterRenderer,            4],
        ['VegetationRenderer',     window.VegetationRenderer,       4],
        // Street furniture sits UNDER the roads so paving/parking can never
        // cover a carriageway.
        ['UrbanRenderer',          window.UrbanRenderer,            4],
        ['RoadRenderer',           window.RoadRenderer,             2],
        ['SidewalkRenderer',       window.SidewalkRenderer,         2],
        ['CrosswalkRenderer',      window.CrosswalkRenderer,        2],
        ['BuildingRenderer',       window.BuildingRenderer,         3],
        // V2VOverlayRenderer draws BEFORE signals/vehicles so broadcast rings
        // read as ground-level coverage context instead of painting over the
        // signal housings and vehicle bodies that must stay legible on top.
        ['V2VOverlayRenderer',     window.V2VOverlayRenderer,       4],
        // Simulated-LiDAR perception overlay (sensor ring, detections,
        // tracks, optional point cloud): under signals and vehicle bodies.
        ['AIPerceptionRenderer',   window.AIPerceptionRenderer,     4],
        ['TrafficSignalRenderer',  window.TrafficSignalRenderer,    2],
        ['VehicleOverlayRenderer', window.VehicleOverlayRenderer,   5],
    ];

    for (const [name, Ctor, phase] of layerDefs) {
        if (typeof Ctor !== 'function') {
            console.warn(`[Bootstrap] ${name} not available (Phase ${phase} scaffold) — skipping`);
            continue;
        }
        try {
            const instance = new Ctor(network, supplement);
            mgr.addLayer(instance);
            console.info(`[Bootstrap] registered layer: ${name} (Phase ${phase})`);
        } catch (err) {
            console.warn(`[Bootstrap] ${name} failed to construct (Phase ${phase}) — skipping:`, err.message);
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * Fetches the road network JSON from the backend.
 * @returns {Promise<object>}
 */
async function _fetchRoadNetwork() {
    let response;
    try {
        response = await fetch(ROAD_NETWORK_ENDPOINT);
    } catch (err) {
        throw new Error(`[Bootstrap] Network error fetching ${ROAD_NETWORK_ENDPOINT}: ${err.message}`);
    }
    if (!response.ok) {
        throw new Error(`[Bootstrap] ${ROAD_NETWORK_ENDPOINT} returned HTTP ${response.status}`);
    }
    let json;
    try {
        json = await response.json();
    } catch (err) {
        throw new Error(`[Bootstrap] Failed to parse road network JSON: ${err.message}`);
    }
    return json;
}

/** Breathing room, in metres, added beyond the outermost real feature. */
const DISPLAY_BOUNDS_PADDING_M = 30;

/** Fallback framing width (metres of world across the canvas) when the map
 *  declares no default_view. Chosen so a 3.5 m lane is several pixels wide
 *  and a 4.5 m car is ~15 px long on a typical desktop canvas. */
const FALLBACK_VIEW_WIDTH_M = 460;

/**
 * Resolves the camera pose the application opens on.
 *
 * Prefers `metadata.default_view` from the map itself ({ center: [x, z],
 * width_m }), which is what lets the MAP decide which junction is its hero
 * shot rather than the renderer guessing. Falls back to the centroid of the
 * road network's own bounds at FALLBACK_VIEW_WIDTH_M.
 *
 * @param {object} network
 * @param {{min_x:number,max_x:number,min_z:number,max_z:number}} bounds
 * @param {SimProjector} projector  supplies the real canvas width in CSS px
 * @returns {{ x:number, z:number, scale:number, widthM:number, name:string }}
 */
function _resolveDefaultView(network, bounds, projector) {
    const view = network?.metadata?.default_view ?? null;

    let x = (bounds.min_x + bounds.max_x) / 2;
    let z = (bounds.min_z + bounds.max_z) / 2;
    let widthM = FALLBACK_VIEW_WIDTH_M;
    let name = 'network centre';

    if (view && Array.isArray(view.center) && view.center.length >= 2 &&
        isFinite(view.center[0]) && isFinite(view.center[1])) {
        x = view.center[0];
        z = view.center[1];
        name = view.name || 'default_view';
    }
    if (view && isFinite(view.width_m) && view.width_m > 0) {
        widthM = view.width_m;
    }

    const canvasW = projector.cssWidth || window.innerWidth || 1440;
    const scale = canvasW / widthM;

    console.info('[Bootstrap] default view:', name,
        `centre (${x}, ${z}) — ${widthM} m across → ${scale.toFixed(2)} px/m`);

    return { x, z, scale, widthM, name };
}

/**
 * Extends [minX, maxX, minZ, maxZ] (mutated in the returned accumulator)
 * to include one {x, z} point, tolerating [x, z] array points too.
 * @private
 */
function _extendBounds(acc, p) {
    if (!p) return;
    const x = Array.isArray(p) ? p[0] : p.x;
    const z = Array.isArray(p) ? p[1] : p.z;
    if (typeof x !== 'number' || typeof z !== 'number' || !isFinite(x) || !isFinite(z)) return;
    if (x < acc.minX) acc.minX = x;
    if (x > acc.maxX) acc.maxX = x;
    if (z < acc.minZ) acc.minZ = z;
    if (z > acc.maxZ) acc.maxZ = z;
}

/**
 * Computes the camera-fit bounds from every currently-loaded geometry
 * source: the road network's own bounds (roads/intersections, computed
 * server-side) plus building, vegetation, and water footprints, so the
 * initial view and any later "fit" never clip real content.
 *
 * @param {object} network    RenderNetwork (has .bounds from the backend)
 * @param {OSMSupplementProvider} supplement
 * @returns {{min_x:number,max_x:number,min_z:number,max_z:number}}
 */
function _computeDisplayBounds(network, supplement) {
    const b = network.bounds || { min_x: 0, max_x: 800, min_z: 0, max_z: 800 };
    const acc = { minX: b.min_x, maxX: b.max_x, minZ: b.min_z, maxZ: b.max_z };

    const buildings = supplement.getBuildings().buildings || [];
    for (const bldg of buildings) {
        for (const p of (bldg.footprint || bldg.geometry || [])) _extendBounds(acc, p);
    }

    const vegetation = supplement.getVegetation();
    for (const area of (vegetation.areas || [])) {
        for (const p of (area.polygon || [])) _extendBounds(acc, p);
    }
    for (const tree of (vegetation.trees || [])) _extendBounds(acc, tree.pos);

    const water = supplement.getWater();
    for (const body of (water.bodies || [])) {
        for (const p of (body.polygon || [])) _extendBounds(acc, p);
    }
    for (const way of (water.ways || [])) {
        for (const p of (way.polyline || [])) _extendBounds(acc, p);
    }

    return {
        min_x: acc.minX - DISPLAY_BOUNDS_PADDING_M,
        max_x: acc.maxX + DISPLAY_BOUNDS_PADDING_M,
        min_z: acc.minZ - DISPLAY_BOUNDS_PADDING_M,
        max_z: acc.maxZ + DISPLAY_BOUNDS_PADDING_M,
    };
}

/**
 * Handles a fatal bootstrap error.
 * @param {Error} err
 */
function _fatalError(err) {
    console.error('%c[Bootstrap] FATAL — 2D rendering failed to initialise',
        'color: #ff4444; font-weight: bold;');
    console.error('[Bootstrap]', err);
}

console.info('[Bootstrap] rendering-bootstrap.js loaded');