"""
Natural language prompt parsing.

Two roles:

1. `parse()` / `parse_command()` — the original keyword extraction, still
   used by the legacy /api/spawn endpoint.
2. `to_scenario_request()` — the DETERMINISTIC FALLBACK for the AI scenario
   interpreter (see src/ai/scenario_interpreter.py). It produces the same
   validated `ScenarioRequest` object the AI path produces, so the
   application keeps working end to end with no AI provider configured.
   The AI produces better interpretations of unusual phrasing; this
   guarantees the feature is never a single point of failure.
"""

import re


class PromptParser:
    """
    Parses natural language prompts into simulation configuration.
    Extracts vehicle count, types, and other parameters from text.
    """

    def __init__(self):
        """Initialize prompt parser"""
        self.default_config = {
            "vehicles": 5,
            "pedestrians": 0,
            "scenario": "light"
        }

    def parse(self, prompt):
        """
        Parse a natural language prompt.

        Args:
            prompt: User input string

        Returns:
            Configuration dictionary
        """
        config = self.default_config.copy()
        prompt_lower = prompt.lower()

        # Extract vehicle count
        vehicle_patterns = [
            r'(\d+)\s*(?:vehicles?|cars?|auto)',
            r'(?:spawn|add|create)\s*(?:up to\s*)?(\d+)',
            r'(\d+)\s*vehicles?'
        ]

        for pattern in vehicle_patterns:
            match = re.search(pattern, prompt_lower)
            if match:
                count = int(match.group(1))
                config['vehicles'] = max(1, min(count, 100))  # Clamp between 1-100
                break

        # Detect scenario keywords
        scenario_keywords = {
            'light':    ['light', 'empty', 'few', 'minimal'],
            'moderate': ['medium', 'normal', 'moderate', 'average'],
            'heavy':    ['heavy', 'congestion', 'busy', 'lots'],
            'rush':     ['rush', 'peak', 'hour', 'crowded']
        }

        for scenario, keywords in scenario_keywords.items():
            if any(kw in prompt_lower for kw in keywords):
                config['scenario'] = scenario
                break

        # Pedestrian detection
        if 'pedestrian' in prompt_lower or 'person' in prompt_lower:
            pedestrian_match = re.search(r'(\d+)\s*pedestrian', prompt_lower)
            if pedestrian_match:
                config['pedestrians'] = int(pedestrian_match.group(1))
            else:
                config['pedestrians'] = 5

        # ── Phase 11: Emergency vehicle type detection ─────────────────────
        # Recognises prompts such as:
        #   "spawn 1 emergency"
        #   "spawn emergency vehicle"
        #   "spawn 3 emergency vehicles"
        #   "add an emergency car"
        #
        # Detection is keyword-only: if the word 'emergency' appears anywhere
        # in the prompt we treat the entire batch as emergency vehicles.
        # This keeps the logic deterministic and avoids ambiguous mixed spawns.
        #
        # vehicle_type is intentionally NOT in default_config so that ordinary
        # spawns never carry a vehicle_type key — spawn_agents() falls back to
        # 'car' via config.get('vehicle_type', 'car') as before.
        if 'emergency' in prompt_lower:
            config['vehicle_type'] = 'emergency'
            # If the count was not captured by the existing patterns above,
            # default to 1 — a single emergency vehicle is the common case.
            # The existing patterns already handle "spawn 3 emergency vehicles"
            # via the r'(\d+)\s*vehicles?' pattern, so this only fires when
            # no digit was found at all (e.g. "spawn emergency vehicle").
            if config['vehicles'] == self.default_config['vehicles']:
                config['vehicles'] = 1
        # ── end Phase 11 ───────────────────────────────────────────────────

        return config

    def parse_command(self, prompt):
        """
        Parse control commands from prompt.

        Args:
            prompt: User input string

        Returns:
            Tuple of (config_dict, command_string or None)
        """
        prompt_lower = prompt.lower()

        commands = {
            'start': ['start', 'begin', 'go', 'run'],
            'pause': ['pause', 'stop', 'halt'],
            'reset': ['reset', 'clear', 'restart'],
            'spawn': ['spawn', 'add', 'create', 'send']
        }

        command = None
        for cmd, keywords in commands.items():
            if any(kw in prompt_lower for kw in keywords):
                command = cmd
                break

        config = self.parse(prompt)
        return config, command

    # ------------------------------------------------------------------ #
    # DETERMINISTIC FALLBACK FOR THE AI SCENARIO INTERPRETER              #
    # ------------------------------------------------------------------ #

    #: Density keyword -> (density, vehicles, pedestrians). Values are the
    #: same populations the predefined scenarios use (see
    #: ScenarioManager.scenarios), so a prompt-driven "heavy traffic" and the
    #: "heavy" preset produce comparable situations.
    # Counts are scaled to THIS network, which carries 10.8 lane-km of road.
    # They were previously absolute figures that made the ladder incoherent
    # against the running simulation: the application opens at 70 vehicles,
    # so "create heavy traffic" (40) visibly REMOVED half the traffic. Each
    # step below is now a real density on this map -- one vehicle per 720 m
    # of lane at light, per 240 m at moderate, per 155 m at heavy, per 115 m
    # at extreme -- and "heavy" matches the opening scene rather than
    # undercutting it.
    DENSITY_KEYWORDS = (
        (('gridlock', 'extreme', 'jammed', 'standstill'), 'extreme', 95, 50),
        (('rush hour', 'rush-hour', 'peak', 'packed', 'crowded'), 'heavy', 80, 45),
        (('heavy', 'congest', 'busy', 'dense', 'lots of'), 'heavy', 70, 40),
        (('light', 'quiet', 'empty', 'minimal', 'few', 'sparse'), 'light', 15, 10),
        (('moderate', 'normal', 'average', 'medium', 'usual'), 'moderate', 45, 25),
    )

    EMERGENCY_KEYWORDS = (
        (('ambulance', 'paramedic', 'medic'), 'ambulance'),
        (('fire engine', 'fire truck', 'firetruck', 'fire brigade', 'fire'), 'fire'),
        (('police', 'squad car', 'patrol'), 'police'),
    )

    #: Phrases that mean "somewhere on the map". Matched against the map's
    #: own location list downstream (RoadNetwork.resolve_location), so an
    #: unknown place is reported rather than silently redirected.
    LOCATION_PATTERNS = (
        r'\b(?:at|near|around|through|on|by|to)\s+(?:the\s+)?'
        r'([a-zäöå][a-zäöå\s\-]{2,40}?)'
        r'(?=\s+(?:and|then|with|so|to|for|make|while)\b|[.,;!?]|$)',
    )

    GENERIC_LOCATIONS = (
        'central intersection', 'main intersection', 'central junction',
        'main junction', 'city centre', 'city center', 'downtown',
        'main square', 'town centre', 'town center',
    )

    # Weather words -> the Weather enum. Checked in order, so a prompt
    # naming two conditions takes the first. Recorded only; see
    # to_scenario_request for why it is parsed at all.
    WEATHER_KEYWORDS = (
        (('rain', 'rainy', 'raining', 'wet', 'downpour', 'drizzle'), 'rain'),
        (('snow', 'snowy', 'snowing', 'sleet', 'blizzard'), 'snow'),
        (('fog', 'foggy', 'mist', 'misty', 'haze'), 'fog'),
    )

    def to_scenario_request(self, prompt):
        """
        Build a validated `ScenarioRequest` from `prompt` using keyword rules
        only — no model, no network, fully deterministic.

        This is what runs when no AI provider is configured or the AI path
        fails, and it goes through the identical schema validation, so the
        rest of the pipeline cannot tell the two apart.
        """
        from .ai.schemas import (
            EmergencyType, RequestedEvent, ScenarioRequest, ScenarioType,
            TrafficDensity, Weather,
        )

        text = (prompt or '').lower().strip()

        density, vehicles, pedestrians = 'moderate', 45, 25
        for keywords, name, veh, peds in self.DENSITY_KEYWORDS:
            if any(kw in text for kw in keywords):
                density, vehicles, pedestrians = name, veh, peds
                break

        # Explicit numbers always win over a density keyword.
        vehicle_match = re.search(
            r'(\d+)\s*(?:more\s+)?(?:vehicles?|cars?|trucks?|buses|autos?)', text)
        if vehicle_match:
            vehicles = int(vehicle_match.group(1))
        ped_match = re.search(
            r'(\d+)\s*(?:more\s+)?(?:pedestrians?|people|persons?|walkers?)', text)
        if ped_match:
            pedestrians = int(ped_match.group(1))

        emergency = False
        emergency_type = 'ambulance'
        for keywords, kind in self.EMERGENCY_KEYWORDS:
            if any(kw in text for kw in keywords):
                emergency, emergency_type = True, kind
                break
        if not emergency and 'emergency' in text:
            emergency = True

        events = []
        if emergency:
            events.append(RequestedEvent.EMERGENCY_DISPATCH)
        if any(kw in text for kw in ('yield', 'give way', 'make way', 'pull over',
                                     'move aside', 'clear the way')):
            events.append(RequestedEvent.VEHICLE_YIELDING)
        if any(kw in text for kw in ('signal priority', 'preempt', 'green light',
                                     'traffic light', 'lights change', 'signal')):
            events.append(RequestedEvent.SIGNAL_PRIORITY)
        if any(kw in text for kw in ('cross', 'crossing', 'crosswalk', 'zebra',
                                     'pedestrian')):
            events.append(RequestedEvent.PEDESTRIAN_CROSSING)

        if emergency:
            scenario_type = ScenarioType.EMERGENCY_RESPONSE
        elif density == 'extreme':
            scenario_type = ScenarioType.CONGESTION
        elif density == 'heavy':
            scenario_type = ScenarioType.HEAVY_TRAFFIC
        elif RequestedEvent.PEDESTRIAN_CROSSING in events and pedestrians >= vehicles:
            scenario_type = ScenarioType.PEDESTRIAN_HEAVY
        elif any(kw in text for kw in ('clear', 'empty the', 'remove all')):
            scenario_type = ScenarioType.CLEAR
        else:
            scenario_type = ScenarioType.NORMAL_TRAFFIC

        clear_existing = any(kw in text for kw in (
            'reset', 'clear the map', 'start over', 'only a', 'only an',
            'just a', 'just an', 'remove all',
        ))

        # Weather is RECORDED, never simulated -- nothing in this engine
        # models grip, visibility or braking distance, and ScenarioManager
        # emits a warning saying so whenever this is not `clear`.
        #
        # It is still parsed, because dropping it silently was worse than
        # either alternative: asked for "a rainy rush hour", the interpreter
        # returned weather=clear, and the UI then showed a scenario that had
        # quietly discarded a word the person had used. Recording it and
        # labelling it "requested, not simulated" is the honest handling;
        # pretending not to have heard it is not.
        weather = 'clear'
        for keywords, name in self.WEATHER_KEYWORDS:
            if any(kw in text for kw in keywords):
                weather = name
                break

        return ScenarioRequest(
            scenario_type=scenario_type,
            traffic_density=TrafficDensity(density),
            vehicle_count=max(0, min(vehicles, 120)),
            pedestrian_count=max(0, min(pedestrians, 80)),
            emergency_vehicle=emergency,
            emergency_type=EmergencyType(emergency_type),
            location=self._extract_location(text),
            weather=Weather(weather),
            requested_events=events,
            clear_existing=clear_existing,
        )

    def _extract_location(self, text):
        """
        Pull a place name out of the prompt, or None.

        Generic phrases ("the central intersection") are recognised first
        because they are by far the most common; otherwise a prepositional
        phrase is captured and left for RoadNetwork.resolve_location to
        accept or reject against the real map.
        """
        for phrase in self.GENERIC_LOCATIONS:
            if phrase in text:
                return phrase

        for pattern in self.LOCATION_PATTERNS:
            match = re.search(pattern, text)
            if not match:
                continue
            candidate = match.group(1).strip()
            # Reject captures that are clearly not places — these are the
            # words that follow "at/near/through" in ordinary sentences.
            if candidate in ('the', 'a', 'an', 'once', 'least', 'all',
                             'speed', 'night', 'day'):
                continue
            if len(candidate) < 3:
                continue
            return candidate
        return None
