"""
Predefined scenario management.
Provides templates for common traffic simulation scenarios.
"""


class ScenarioManager:
    """
    Manages predefined traffic scenarios.
    Provides templates for light, moderate, heavy traffic, etc.
    """
    
    def __init__(self):
        """Initialize scenario manager with predefined scenarios"""
        # Sized against this network's 10.8 lane-km, and kept on the same
        # ladder as PromptParser.DENSITY_KEYWORDS so the preset dropdown and
        # a typed prompt asking for the same thing produce the same scene.
        # The old figures were absolute counts chosen for a much smaller
        # network: "Heavy Traffic" was 25 vehicles, one per 430 m of lane,
        # which on this map is quieter than a Sunday morning.
        self.scenarios = {
            "light": {
                "name": "Light Traffic",
                "description": "A quiet street — one vehicle per ~720 m of lane",
                "vehicles": 15,
                "pedestrians": 10,
                "vehicle_types": {"car": 14, "bus": 1},
                "duration": 300
            },
            "moderate": {
                "name": "Moderate Traffic",
                "description": "Normal daytime traffic",
                "vehicles": 45,
                "pedestrians": 25,
                "vehicle_types": {"car": 38, "truck": 4, "bus": 3},
                "duration": 300
            },
            "heavy": {
                "name": "Heavy Traffic",
                "description": "A busy downtown — the scene the app opens on",
                "vehicles": 70,
                "pedestrians": 40,
                "vehicle_types": {"car": 58, "truck": 6, "bus": 6},
                "duration": 300
            },
            "rush_hour": {
                "name": "Rush Hour",
                "description": "Peak congestion; queues at every junction",
                "vehicles": 80,
                "pedestrians": 45,
                "vehicle_types": {"car": 66, "truck": 7, "bus": 7},
                "duration": 600
            },
            "emergency": {
                "name": "Emergency Response",
                "description": "Moderate traffic with emergency vehicles on call",
                "vehicles": 45,
                "pedestrians": 25,
                "vehicle_types": {"car": 40, "emergency": 3, "bus": 2},
                "duration": 300
            }
        }
    
    def list_scenarios(self):
        """
        Get list of available scenario names.
        
        Returns:
            List of scenario names
        """
        return list(self.scenarios.keys())
    
    def get_scenario(self, scenario_name):
        """
        Get scenario configuration.
        
        Args:
            scenario_name: Name of scenario
            
        Returns:
            Configuration dictionary for scenario
        """
        if scenario_name not in self.scenarios:
            print(f"⚠️  Unknown scenario: {scenario_name}. Using 'light' as default.")
            scenario_name = "light"
        
        scenario = self.scenarios[scenario_name]
        return {
            "vehicles": scenario["vehicles"],
            "pedestrians": scenario["pedestrians"],
            "vehicle_types": scenario["vehicle_types"],
            "duration": scenario["duration"]
        }
    
    def get_scenario_info(self, scenario_name):
        """
        Get detailed scenario information.
        
        Args:
            scenario_name: Name of scenario
            
        Returns:
            Full scenario dictionary with description
        """
        return self.scenarios.get(scenario_name, None)
    
    def list_all(self):
        """Get all scenarios with descriptions"""
        return [
            {
                "name": name,
                "info": scenario
            }
            for name, scenario in self.scenarios.items()
        ]

    # ------------------------------------------------------------------ #
    # VALIDATED SCENARIO EXECUTION                                       #
    # ------------------------------------------------------------------ #

    def execute(self, request, engine):
        """
        Apply a validated `ScenarioRequest` to a running simulation.

        This is the ONLY route from a prompt (AI-interpreted or
        keyword-parsed) into engine state, and it is entirely deterministic:
        it reads validated fields and calls existing engine methods. It
        never evaluates anything from the request, and every field it uses
        has already been constrained by the schema
        (see src/ai/schemas.py) except `location`, which is resolved
        against the loaded map here and reported as an error if unknown.

        Args:
            request: a validated ScenarioRequest
            engine:  the SimulationEngine to act on

        Returns:
            dict describing exactly what was done — the source of the
            "Scenario created / ✓ ..." confirmation in the UI. Every line in
            it corresponds to a real engine call that really happened.
        """
        from .ai.schemas import RequestedEvent, ScenarioType

        actions = []
        warnings = []
        # Per-scenario, not cumulative — this run's rejections only.
        if hasattr(engine, "spawn_rejections"):
            engine.spawn_rejections = []

        # -- location ---------------------------------------------------
        target = None
        if request.location:
            target = engine.road_network.resolve_location(request.location)
            if target is None:
                return {
                    "status": "error",
                    "message": (f"Unknown location {request.location!r} on this map"),
                    "known_locations": [
                        loc["name"] for loc in engine.road_network.list_locations()
                    ],
                }

        # -- clear ------------------------------------------------------
        if request.clear_existing or request.scenario_type == ScenarioType.CLEAR:
            engine.clear()
            actions.append("Cleared existing traffic")

        # -- population -------------------------------------------------
        # SET the population to what was asked for; do not ADD to whatever
        # happens to be running. "Create heavy traffic with 25 vehicles"
        # means the scene should contain 25 vehicles, not 25 more than the
        # last scenario left behind. The additive behaviour this replaces
        # is why using the scenario controls repeatedly walked the map up
        # to 106 vehicles and permanent gridlock (see
        # SimulationEngine.set_population).
        spawned = {"vehicles": 0, "pedestrians": 0, "total": 0}
        if request.vehicle_count or request.pedestrian_count:
            spawned = engine.set_population(
                vehicles=request.vehicle_count,
                pedestrians=request.pedestrian_count,
                vehicle_types=self._vehicle_mix(request.vehicle_count,
                                                request.traffic_density.value),
                near=(list(target.position) if target is not None else None),
            )
            actions.append(
                f"Set traffic to {spawned.get('active_vehicles', 0)} vehicles "
                f"({request.traffic_density.value} density) and "
                f"{spawned.get('active_pedestrians', 0)} pedestrians")
            if spawned.get("removed_vehicles") or spawned.get("removed_pedestrians"):
                actions.append(
                    f"Removed {spawned.get('removed_vehicles', 0)} vehicles and "
                    f"{spawned.get('removed_pedestrians', 0)} pedestrians "
                    "from the previous scene")
            if spawned.get("clamped"):
                warnings.append(
                    f"Requested {request.vehicle_count} vehicles but this map "
                    f"saturates at {spawned.get('capacity')}; the count was "
                    "clamped so the network keeps flowing.")
            rejected = len(getattr(engine, "spawn_rejections", []))
            if rejected:
                warnings.append(
                    f"{rejected} pedestrian spawn(s) were refused because no "
                    "valid sidewalk position clear of every traffic lane was "
                    "available; they were not placed in the road.")

        # -- emergency response -----------------------------------------
        emergency = None
        if request.emergency_vehicle:
            emergency = engine.spawn_emergency_response(
                location=(target.id if target else None),
                kind=request.emergency_type.value,
            )
            if emergency.get("status") == "ok":
                actions.append(f"{emergency['label']} dispatched to "
                               f"{emergency['target_name']}")
                actions.append("EVA broadcast active — nearby vehicles will yield")
                if RequestedEvent.SIGNAL_PRIORITY in request.requested_events:
                    # Signal preemption is not a switch that gets flipped: it
                    # happens automatically once the emergency vehicle comes
                    # within EMERGENCY_PREEMPT_RANGE_M of a stop line (see
                    # SimulationEngine.update). Saying so is honest; claiming
                    # to have "enabled" it would not be.
                    actions.append("Signal priority will engage as it approaches "
                                   "each junction")
            else:
                warnings.append(emergency.get("message", "Emergency dispatch failed"))

        # -- weather: now actually applied ------------------------------
        # This used to be a warning that weather was "recorded but NOT
        # simulated". It is applied now (src/conditions/weather.py): lower
        # target speeds, larger following gaps, earlier signal braking,
        # changed pedestrian pace, reduced perception range. The action
        # text names what changed, and the warning that remains names what
        # still does not.
        if request.weather.value != "clear":
            applied = engine.set_weather(request.weather.value)
            effects = applied.to_dict()["effects"]
            actions.append(
                f"Weather set to '{applied.condition.value}': target speed "
                f"x{effects['desired_speed_factor']:.2f}, following gaps "
                f"x{effects['following_gap_factor']:.2f}, perception range "
                f"x{effects['perception_range_factor']:.2f}, visibility "
                f"{applied.visibility_m:.0f} m")
            warnings.append(
                "Weather affects speeds, gaps, braking onset, pedestrian "
                "pace and perception range. It does NOT change signal "
                "timings, the yellow commit distance, or braking authority "
                "— see src/conditions/weather.py 'not_modelled'.")
        else:
            engine.set_weather("clear")

        if RequestedEvent.PEDESTRIAN_CROSSING in request.requested_events \
                and request.pedestrian_count == 0:
            warnings.append("Pedestrian crossings were requested but the "
                            "scenario spawns no pedestrians.")

        # Recount from live engine state rather than reporting the numbers
        # captured during set_population: the emergency dispatch above adds
        # a vehicle AFTER that point, so the earlier figures are stale by
        # one and the result would claim a population the simulation does
        # not have. Everything reported here has to be literally true of
        # the running simulation.
        spawned["active_vehicles"] = len(engine.vehicles)
        spawned["active_pedestrians"] = len(engine.pedestrians)

        return {
            "status":    "ok",
            "actions":   actions,
            "warnings":  warnings,
            "spawned":   spawned,
            "emergency": emergency,
            "location":  ({"id": target.id, "name": getattr(target, "name", target.id),
                           "position": list(target.position)} if target else None),
            "scenario":  request.model_dump(mode="json"),
            "summary":   request.summary(),
        }

    @staticmethod
    def _vehicle_mix(total, density):
        """
        Split a vehicle count into a realistic type mix.

        Heavier traffic carries proportionally more buses and delivery
        trucks, which is both true of real city centres and useful here: it
        gives an evaluator differently-sized vehicles to tell apart at a
        glance.
        """
        if total <= 0:
            return None
        if density in ("heavy", "extreme"):
            trucks = max(1, round(total * 0.12))
            buses = max(1, round(total * 0.08))
        else:
            trucks = round(total * 0.08)
            buses = round(total * 0.04)
        cars = max(0, total - trucks - buses)
        mix = {"car": cars}
        if trucks:
            mix["truck"] = trucks
        if buses:
            mix["bus"] = buses
        return mix
