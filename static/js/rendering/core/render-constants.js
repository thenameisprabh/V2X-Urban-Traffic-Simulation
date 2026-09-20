/**
 * render-constants.js
 * ─────────────────────────────────────────────────────────────────────────────
 * Single source of truth for all visual configuration in the rendering system.
 */

'use strict';

// ─── Road Visual Configuration ────────────────────────────────────────────────
// Surface/casing tones are neutral asphalt greys. They were a saturated
// blue-violet (#2a2a3e and darker), which is not a colour tarmac is and was
// the single largest reason the rendered map read as a synthetic
// visualisation surface rather than a street seen from above. Lane markings
// and the vehicles themselves keep their contrast against these.

const ROAD_STYLE = {
  major: {
    surfaceColour:   '#33343a',
    casingColour:    '#1b1c20',
    shadowColour:    'rgba(0,0,0,0.65)',
    markingColour:   'rgba(255,255,255,0.85)',
    centreColour:    'rgba(255,210,40,0.90)',
    casingWidthM:    1.2,
    shadowWidthM:    2.5,
    drawCasing:      true,
    drawMarkings:    true,
    drawShadow:      true,
    drawCentreLine:  true,
    zOrder:          40,
  },
  arterial: {
    surfaceColour:   '#2e2f35',
    casingColour:    '#1b1c20',
    shadowColour:    'rgba(0,0,0,0.55)',
    markingColour:   'rgba(255,255,255,0.75)',
    centreColour:    'rgba(255,210,40,0.80)',
    casingWidthM:    1.0,
    shadowWidthM:    2.0,
    drawCasing:      true,
    drawMarkings:    true,
    drawShadow:      true,
    drawCentreLine:  true,
    zOrder:          35,
  },
  collector: {
    surfaceColour:   '#2a2b31',
    casingColour:    '#18191d',
    shadowColour:    'rgba(0,0,0,0.40)',
    markingColour:   'rgba(255,255,255,0.60)',
    centreColour:    'rgba(255,210,40,0.65)',
    casingWidthM:    0.8,
    shadowWidthM:    1.5,
    drawCasing:      true,
    drawMarkings:    true,
    drawShadow:      false,
    drawCentreLine:  true,
    zOrder:          30,
  },
  local: {
    surfaceColour:   '#26272c',
    casingColour:    '#16171b',
    shadowColour:    'rgba(0,0,0,0.30)',
    markingColour:   'rgba(255,255,255,0.45)',
    centreColour:    'rgba(255,210,40,0.50)',
    casingWidthM:    0.5,
    shadowWidthM:    1.0,
    drawCasing:      true,
    drawMarkings:    false,
    drawShadow:      false,
    drawCentreLine:  false,
    zOrder:          20,
  },
  service: {
    surfaceColour:   '#212227',
    casingColour:    '#141519',
    shadowColour:    'rgba(0,0,0,0.20)',
    markingColour:   'rgba(200,200,200,0.25)',
    centreColour:    'rgba(200,200,200,0.25)',
    casingWidthM:    0.3,
    shadowWidthM:    0.5,
    drawCasing:      false,
    drawMarkings:    false,
    drawShadow:      false,
    drawCentreLine:  false,
    zOrder:          10,
  },
  path: {
    surfaceColour:   '#182018',
    casingColour:    '#101a10',
    shadowColour:    'rgba(0,0,0,0.15)',
    markingColour:   'rgba(140,200,140,0.30)',
    centreColour:    'rgba(140,200,140,0.30)',
    casingWidthM:    0.2,
    shadowWidthM:    0.3,
    drawCasing:      false,
    drawMarkings:    false,
    drawShadow:      false,
    drawCentreLine:  false,
    zOrder:          5,
  },
};

// ─── Vehicle Visual Configuration ────────────────────────────────────────────

/**
 * Physical dimensions and colours per vehicle type.
 * Vehicles are sized larger so they're clearly visible even at default zoom.
 * Multiple colour variants per common type are handled by VEHICLE_COLOUR_VARIANTS.
 */
const VEHICLE_STYLE = {
  car: {
    colour:          '#4a90d9',
    emergencyColour: '#ff3b30',
    widthM:          2.4,
    lengthM:         5.5,
    wheelbaseRatio:  0.6,
    zOrder:          60,
  },
  bus: {
    colour:          '#c4cdd6',
    emergencyColour: '#c4cdd6',
    widthM:          3.2,
    lengthM:         14.0,
    wheelbaseRatio:  0.75,
    zOrder:          58,
  },
  truck: {
    colour:          '#8f96a3',
    emergencyColour: '#8f96a3',
    widthM:          3.0,
    lengthM:         10.0,
    wheelbaseRatio:  0.65,
    zOrder:          57,
  },
  cyclist: {
    colour:          '#34c759',
    emergencyColour: '#34c759',
    widthM:          1.0,
    lengthM:         2.2,
    wheelbaseRatio:  0.6,
    zOrder:          55,
  },
  pedestrian: {
    colour:          '#ff9f0a',
    emergencyColour: '#ff9f0a',
    widthM:          0.8,
    lengthM:         0.8,
    wheelbaseRatio:  0.0,
    zOrder:          54,
  },
  motorcycle: {
    colour:          '#30d158',
    emergencyColour: '#30d158',
    widthM:          1.2,
    lengthM:         2.8,
    wheelbaseRatio:  0.6,
    zOrder:          56,
  },
  parked: {
    colour:          '#636366',
    emergencyColour: '#636366',
    widthM:          2.4,
    lengthM:         5.5,
    wheelbaseRatio:  0.6,
    zOrder:          45,
  },
  emergency: {
    colour:          '#ff3b30',
    emergencyColour: '#ff3b30',
    widthM:          2.8,
    lengthM:         6.5,
    wheelbaseRatio:  0.62,
    zOrder:          70,
  },
  default: {
    colour:          '#48484a',
    emergencyColour: '#ff3b30',
    widthM:          2.4,
    lengthM:         5.5,
    wheelbaseRatio:  0.6,
    zOrder:          50,
  },
};

/**
 * Colour palette for car colour variation.
 * Vehicles cycle through these based on their uid hash so each car
 * has a stable, distinct colour across frames. Weighted toward the
 * whites/greys/blacks/silvers that actually dominate real city traffic
 * (a handful of muted colours in the mix, no saturated neon) rather than
 * a rainbow of iOS accent colours cycling car to car.
 */
const VEHICLE_COLOUR_VARIANTS = [
  '#e8e9ec',   // white
  '#c8cad0',   // silver
  '#8a8d94',   // grey
  '#4a4d54',   // dark grey
  '#242629',   // black
  '#2c3e5c',   // navy
  '#5a2a2a',   // dark red
  '#5c5646',   // tan / beige
  '#8a8d94',   // grey (repeat — most common real-world shade)
  '#c8cad0',   // silver (repeat)
];

// ─── Traffic Signal Configuration ────────────────────────────────────────────

const SIGNAL_STYLE = {
  housingColour:    '#1a1a22',
  housingStroke:    '#2e2e3c',
  housingPadding:   0.15,
  // Restrained bloom behind the active light — enough to read as an LED
  // signal head, not a neon halo. Was 3.0 (a blur radius 3x the light's own
  // radius), which is what made every intersection read as a glowing node
  // in a network diagram rather than physical infrastructure.
  glowMultiplier:   0.9,

  phases: {
    GREEN:  {
      activeColour:  '#32d74b',
      glowColour:    '#32d74b',
      inactiveColour:'#0a2a12',
    },
    YELLOW: {
      activeColour:  '#ffd60a',
      glowColour:    '#ffd60a',
      inactiveColour:'#3a2e00',
    },
    RED:    {
      activeColour:  '#ff453a',
      glowColour:    '#ff453a',
      inactiveColour:'#3a1010',
    },
  },

  defaultState: 'RED',
};

// ─── Building Visual Configuration ───────────────────────────────────────────
// Muted Nordic townscape palette: brick-red and mustard wooden houses,
// pale-render commercial blocks, dark slate industrial sheds — chosen to
// read clearly against the dark asphalt/terrain background without
// tipping into neon/sci-fi saturation.

// windowColour/windowLitColour are deliberately low-alpha — a faint facade
// grid, not a glowing V2X-style effect. doorColour marks a plausible
// street-level entrance notch on the longest visible wall.
const BUILDING_STYLE = {
  commercial:  { wallColour: '#3a4250', roofColour: '#5b6577', outlineColour: '#20242c', shadowColour: 'rgba(0,0,0,0.45)', windowColour: 'rgba(220,230,240,0.20)', windowLitColour: 'rgba(255,214,150,0.32)', doorColour: 'rgba(16,18,22,0.70)' },
  residential: { wallColour: '#5a3428', roofColour: '#8a5040', outlineColour: '#2a1810', shadowColour: 'rgba(0,0,0,0.38)', windowColour: 'rgba(235,225,215,0.18)', windowLitColour: 'rgba(255,214,150,0.32)', doorColour: 'rgba(20,12,8,0.70)' },
  industrial:  { wallColour: '#383e3c', roofColour: '#4c554f', outlineColour: '#181c1a', shadowColour: 'rgba(0,0,0,0.50)', windowColour: 'rgba(210,220,215,0.14)', windowLitColour: 'rgba(255,214,150,0.24)', doorColour: 'rgba(12,14,12,0.70)' },
  civic:       { wallColour: '#464338', roofColour: '#78704f', outlineColour: '#26241c', shadowColour: 'rgba(0,0,0,0.42)', windowColour: 'rgba(240,232,210,0.20)', windowLitColour: 'rgba(255,220,160,0.30)', doorColour: 'rgba(24,20,12,0.70)' },
  default:     { wallColour: '#40404a', roofColour: '#5c5c68', outlineColour: '#202024', shadowColour: 'rgba(0,0,0,0.40)', windowColour: 'rgba(215,220,230,0.18)', windowLitColour: 'rgba(255,214,150,0.28)', doorColour: 'rgba(16,16,18,0.70)' },
};

// ─── Terrain / Ground Configuration ──────────────────────────────────────────
// A muted asphalt/concrete ground tone, not a near-black "void" — the city
// needs to read as sitting on real ground, not floating in empty space.
// Kept dark enough that a night-capable "mission control" HUD still reads
// clearly on top of it.

const TERRAIN_STYLE = {
  gradientStops: [
    { pos: 0.0, colour: '#2b2e33' },
    { pos: 0.5, colour: '#24262b' },
    { pos: 1.0, colour: '#1d1f23' },
  ],
  noiseColour:  '#33363c',
  noiseAlpha:   0.035,
  noiseCellPx:  4,
  noiseDensity: 0.45,
};

const VIGNETTE_STYLE = {
  stops: [
    { pos: 0.00, colour: 'rgba(0,0,0,0)'    },
    { pos: 0.60, colour: 'rgba(0,0,0,0)'    },
    { pos: 0.85, colour: 'rgba(0,0,0,0.10)' },
    { pos: 1.00, colour: 'rgba(0,0,0,0.38)' },
  ],
};

// ─── Sidewalk Configuration ───────────────────────────────────────────────────

const SIDEWALK_STYLE = {
  colour:       'rgba(175,175,182,0.55)',
  curbColour:   'rgba(225,225,220,0.65)',
  strokeColour: 'rgba(160,160,180,0.12)',
  minWidthPx:   1.0,
  /** Sidewalks stay legible even where real data reports a very thin strip —
   *  a real pavement never visually disappears next to its road. */
  minDrawWidthPx: 2.2,
};

// ─── Crosswalk Configuration ──────────────────────────────────────────────────

const CROSSWALK_STYLE = {
  stripeColour:     'rgba(255,255,255,0.72)',
  stripeWidthM:     0.5,
  stripeGapM:       0.5,
  crosswalkWidthFr: 0.85,
};

// ─── Zoom Thresholds ──────────────────────────────────────────────────────────

const ZOOM_THRESHOLDS = {
  vehicleLabels: 3.5,
  laneMarkings:  0.4,
  centreLine:    0.3,
};

// ─── Scale Limits ─────────────────────────────────────────────────────────────

const MIN_SCALE = 0.05;
const MAX_SCALE = 50.0;

// ─── Bundled export ───────────────────────────────────────────────────────────

const RENDER_CONSTANTS = {
  ROAD_STYLE,
  VEHICLE_STYLE,
  VEHICLE_COLOUR_VARIANTS,
  BUILDING_STYLE,
  SIGNAL_STYLE,
  SIDEWALK_STYLE,
  CROSSWALK_STYLE,
  TERRAIN_STYLE,
  VIGNETTE_STYLE,
  ZOOM_THRESHOLDS,
  MIN_SCALE,
  MAX_SCALE,
};

window.RENDER_CONSTANTS  = RENDER_CONSTANTS;
window.ROAD_STYLE        = ROAD_STYLE;
window.VEHICLE_STYLE     = VEHICLE_STYLE;
window.VEHICLE_COLOUR_VARIANTS = VEHICLE_COLOUR_VARIANTS;
window.BUILDING_STYLE    = BUILDING_STYLE;
window.SIGNAL_STYLE      = SIGNAL_STYLE;
window.SIDEWALK_STYLE    = SIDEWALK_STYLE;
window.CROSSWALK_STYLE   = CROSSWALK_STYLE;
window.TERRAIN_STYLE     = TERRAIN_STYLE;
window.VIGNETTE_STYLE    = VIGNETTE_STYLE;
window.ZOOM_THRESHOLDS   = ZOOM_THRESHOLDS;
window.MIN_SCALE         = MIN_SCALE;
window.MAX_SCALE         = MAX_SCALE;

console.info('[RenderConstants] loaded');