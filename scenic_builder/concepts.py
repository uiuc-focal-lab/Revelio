from __future__ import annotations

from typing import Any, Dict, List

from scenic_builder.unified_scene_system import (
    BlueprintChoiceMixin,
    Concept,
    CountBoundMixin,
    HeadingSpec,
    IRBuilder,
    Range,
    RelSpec,
)


class WeatherPreset(Concept):
    """Set CARLA builtin weather preset directly (e.g., 'ClearNoon', ...)."""

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        preset: str = self.params.get("preset", "ClearNoon")
        b.modify_entity("ego", attrs={"weather_preset": preset})
        return b.finalize()


class WeatherTime(Concept):
    """Set logical weather + time_of_day used by ScenicEmitter's weather mapping."""

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        weather: str = self.params.get("weather", "clear")
        tod: str = self.params.get("time_of_day", self.params.get("time", "day"))
        b.modify_entity("ego", attrs={"weather": weather, "time_of_day": tod})
        return b.finalize()


class StopSignAheadSimple(CountBoundMixin, Concept):
    """Place a StopSign ahead of ego by a Distance range (currently disabled)."""

    def preconditions(self, ir) -> bool:
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(25, 40))
        stop = b.new_entity("StopSign", token="stop", tags={"stop_sign"})
        b.set_rel(
            stop,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


## Batch concepts intentionally omitted — prefer single-entity concepts with clear preconditions


class ConeAhead(BlueprintChoiceMixin, CountBoundMixin, Concept):
    """Place a single cone ahead of ego. Independent blueprint selection per instance."""

    # No slot so multiple instances can be added; preconditions gate the max count
    MAX_CONES = 3

    def preconditions(self, ir) -> bool:
        return self.under_max(ir, self.MAX_CONES, tag="cone")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self.params.get("distance", Range(10, 12))
        # Allow caller to override token; otherwise generate based on count
        token = self.params.get("token", "cone")
        self.available_blueprints = [
            "static.prop.constructioncone",
            "static.prop.trafficcone01",
            "static.prop.trafficcone02",
        ]
        bp = (
            self.pick_blueprint(default_choices=self.available_blueprints)
            or self.available_blueprints[0]
        )
        cone = b.new_entity("Prop", token=token, blueprint=bp, tags={"cone"})
        b.set_rel(cone, RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}))
        return b.finalize()


class PedestrianAheadSimple(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        d: Range = self.params.get("distance", Range(8.0, 15.0))
        ped = b.new_entity("Pedestrian", token="ped")
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": d}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class PedestrianRightOfEgo(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        d: Range = self.params.get("distance", Range(3.0, 5.0))
        ped = b.new_entity("Pedestrian", token="pedR")
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="right_of", params={"distance": d}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class EmergencyVehicleAheadSimple(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(40, 70))
        ev = b.new_entity(
            "Car",
            token="ev",
            blueprint="vehicle.ford.ambulance",
            attrs={"lights": "on"},
            tags={"emergency"},
        )
        b.set_rel(
            ev,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class EmergencyVehicleOnShoulder(Concept):
    """Place an emergency vehicle with lights on the right shoulder."""

    slot = "roadside/emergency_vehicle"

    def preconditions(self, ir) -> bool:
        for entity in ir.entities.values():
            if "emergency_shoulder" in entity.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(22, 35))
        lateral: Range = self.params.get("lateral_offset", Range(3.5, 4.8))
        token = self.params.get("token", "ev_shoulder")
        ev = b.new_entity(
            "Car",
            token=token,
            blueprint="vehicle.ford.ambulance",
            attrs={"lights": "on", "hazards": "on"},
            tags={"emergency", "emergency_shoulder"},
        )
        b.set_rel(
            ev,
            RelSpec(
                anchor="ego",
                op="offset_by",
                params={"dx": lateral, "dy": dist},
            ),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()

class EgoIsAmbulance(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        b.modify_entity("ego", attrs={"lights": "on"})
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["Ego vehicle behaves as an ambulance (lights on)."]


class TrafficSignalRed(CountBoundMixin, BlueprintChoiceMixin, Concept):
    def preconditions(self, ir) -> bool:
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(20, 35))
        bp = self.pick_blueprint(default="static.prop.trafficlight")
        sig = b.new_entity("TrafficSignalRed", token="tred", blueprint=bp)
        b.set_rel(
            sig,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class TrafficSignalYellow(CountBoundMixin, BlueprintChoiceMixin, Concept):
    def preconditions(self, ir) -> bool:
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(20, 35))
        bp = self.pick_blueprint(default="static.prop.trafficlight")
        sig = b.new_entity("TrafficSignalYellow", token="tyel", blueprint=bp)
        b.set_rel(
            sig,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class TrafficSignalGreen(CountBoundMixin, BlueprintChoiceMixin, Concept):
    def preconditions(self, ir) -> bool:
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(20, 35))
        bp = self.pick_blueprint(default="static.prop.trafficlight")
        sig = b.new_entity("TrafficSignalGreen", token="tgrn", blueprint=bp)
        b.set_rel(
            sig,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class ObstructionAheadSimple(Concept):
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(10, 18))
        box = b.new_entity(
            "ObstructionBox",
            token="obs",
            blueprint="static.prop.container",
            tags={"obstruction"},
        )
        b.set_rel(box, RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}))
        return b.finalize()


class FallenCargoAhead(Concept):
    """Place a pallet-style debris item directly ahead of the ego."""

    slot = "hazard/debris"

    def preconditions(self, ir) -> bool:
        for entity in ir.entities.values():
            if "debris" in entity.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(18, 28))
        pallet = b.new_entity(
            "Prop",
            token=self.params.get("token", "debris"),
            blueprint=self.params.get("blueprint", "static.prop.streetbarrier"),
            attrs={"obstruction_level": "lane"},
            tags={"debris", "obstruction"},
        )
        b.set_rel(
            pallet,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()

class RemoveEntities(Concept):
    """Generic removal concept.

    Params:
      - tag: remove entities with this tag
      - cls: remove entities of this class
      - id: remove a specific entity id
      - created_by: remove entities created by a concept id
      - count: maximum number to remove (default 1)
    """

    def preconditions(self, ir) -> bool:
        # Allow removal when at least one match exists
        tag = self.params.get("tag")
        cls = self.params.get("cls")
        eid = self.params.get("id")
        cby = self.params.get("created_by")
        for e in ir.entities.values():
            if eid and e.id != eid:
                continue
            if cls and e.cls != cls:
                continue
            if tag and tag not in e.tags:
                continue
            if cby and e.created_by != cby:
                continue
            return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        tag = self.params.get("tag")
        cls = self.params.get("cls")
        eid = self.params.get("id")
        cby = self.params.get("created_by")
        count = int(self.params.get("count", 1))
        removed = 0
        for e in list(ir.entities.values()):
            if eid and e.id != eid:
                continue
            if cls and e.cls != cls:
                continue
            if tag and tag not in e.tags:
                continue
            if cby and e.created_by != cby:
                continue
            b.remove_entity(e.id)
            removed += 1
            if removed >= count:
                break
        return b.finalize()
