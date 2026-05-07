"""
Driving scenario concepts for CARLA simulation.

This module defines composable Concept classes that modify a SceneIR to create
various driving scenarios. Concepts include weather conditions, pedestrians,
vehicles, traffic signs, and other scene elements. Each concept can check
preconditions, apply modifications to the IR, and provide prompt snippets.

Architecture:
- Concept: Base class, a function IR → IR'
- EntityConcept: Adds new entity to IR (e.g., PedestrianAhead)
- ModifierConcept: Modifies existing entity in IR (e.g., OnSidewalk, Far)

Compositional concepts allow search to discover combinations automatically:
  PedestrianAhead + OnSidewalk + Far → pedestrian on sidewalk, far away
"""

from __future__ import annotations

import random
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Set

from scenic_builder.unified_scene_system import (
    BlueprintChoiceMixin,
    Concept,
    CountBoundMixin,
    Entity,
    HeadingSpec,
    IRBuilder,
    Range,
    RelSpec,
    SceneIR,
)

CHILD_PEDESTRIAN_BLUEPRINTS = [
    "walker.pedestrian.0011",
    "walker.pedestrian.0010",
    "walker.pedestrian.0009",
    "walker.pedestrian.0014"
]

POLICE_PEDESTRIAN_BLUEPRINT = "walker.pedestrian.0030"
WHEELCHAIR_PEDESTRIAN_BLUEPRINT = "walker.pedestrian.0028"

class SpawnLocationMixin:
    default_spawn_location: Optional[str] = None

    def _spawn_attrs(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        attrs: Dict[str, Any] = dict(extra or {})
        spawn_location = self.params.get(
            "spawn_location", getattr(self, "default_spawn_location", None)
        )
        if spawn_location:
            attrs["spawn_location"] = spawn_location
        return attrs


class DistanceRangeMixin:
    """Mixin for concepts with near/far distance ranges."""

    DISTANCE_RANGES = {
        "near": Range(2, 4),
        "far": Range(15, 25),
    }

    def _get_distance(self) -> Range:
        """Get distance Range based on distance_range param."""
        distance_range = self.params.get("distance_range", "near")
        return self.DISTANCE_RANGES.get(distance_range, self.DISTANCE_RANGES["near"])


# =============================================================================
# Compositional Concept Base Classes
# =============================================================================


class EntityConcept(Concept):
    """
    Concept that adds a new entity to the IR.

    This is one of two concept types in the compositional system:
    - EntityConcept: Adds new entity with default attributes
    - ModifierConcept: Modifies existing entity

    Class attributes (defined by subclass):
    - entity_class: str - entity type ("Pedestrian", "Vehicle", "Prop")
    - base_tags: List[str] - tags for this entity type
    - inherits_from: Optional[str] - parent concept name for tag inheritance
    - default_location: str - default spawn location ("lane")
    - default_distance_range: str - default distance ("near")
    - blueprint: Optional[str] - specific blueprint to use

    Instance attributes (set after registry compilation):
    - _compiled_tags: Set[str] - includes inherited tags
    """

    entity_class: str = "Entity"
    base_tags: List[str] = []
    inherits_from: Optional[str] = None
    default_location: str = "lane"
    default_distance_range: str = "near"
    blueprint: Optional[str] = None

    # Set by registry compile step
    _compiled_tags: Optional[Set[str]] = None

    # Distance ranges
    DISTANCE_RANGES = {
        "near": Range(2, 4),
        "far": Range(15, 25),
    }

    def __init__(self, id: str, name: str = "", **params):
        """Initialize entity concept with optional name defaulting to class name."""
        super().__init__(id=id, name=name or self.__class__.__name__, **params)

    def _get_tags(self) -> Set[str]:
        """Get compiled tags (includes inherited) or fall back to base_tags.

        Uses Python MRO to inherit tags from parent EntityConcept classes.
        This allows CollidableEntity to provide 'collidable' tag to all children.
        """
        if self._compiled_tags is not None:
            return self._compiled_tags

        # Collect base_tags from all parent EntityConcept classes in MRO
        tags = set()
        for cls in type(self).__mro__:
            if hasattr(cls, 'base_tags') and cls is not EntityConcept:
                # Only include tags from EntityConcept subclasses (not the base itself)
                cls_tags = getattr(cls, 'base_tags', [])
                tags.update(cls_tags)
        return tags

    def _get_default_distance(self) -> Range:
        """Get the default distance range."""
        return self.DISTANCE_RANGES.get(self.default_distance_range, Range(2, 4))

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        """Add a new entity to the IR with default attributes."""
        # Generate unique token based on current creation order
        # (actual creation_order is set by _realize_plan)
        next_order = ir.metadata.get("next_creation_order", 2)
        base_token = self.entity_class.lower()
        token = f"{base_token}_{next_order}"

        # Create entity with defaults
        entity = b.new_entity(
            self.entity_class,
            token=token,
            blueprint=self.blueprint,
            attrs={"spawn_location": self.default_location},
            tags=self._get_tags(),
        )

        # Set position
        b.set_rel(
            entity,
            RelSpec(
                anchor="ego",
                op="ahead_of",
                params={"distance": self._get_default_distance()},
            ),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )

        # Note: creation_order increment happens in _realize_plan
        return b.finalize()

    def _post_instantiate(self, ir: SceneIR, entity_id: str):
        """Hook called after entity is created. Sets creation_order on entity."""
        if entity_id in ir.entities:
            entity = ir.entities[entity_id]
            entity.creation_order = ir.metadata.get("next_creation_order", 2) - 1


class ModifierConcept(Concept):
    """
    Concept that modifies an existing entity in the IR.

    This is one of two concept types in the compositional system:
    - EntityConcept: Adds new entity with default attributes
    - ModifierConcept: Modifies existing entity

    Subclasses must implement:
    - preconditions(ir): Check if modifier can be applied (target exists, slot available)
    - _find_target(ir): Return the entity to modify
    - _apply_modification(entity, ir, builder): Apply the actual modification

    Class attribute:
    - target_slot: str - which slot this fills (for conflict prevention)
    """

    target_slot: str = ""

    def __init__(self, id: str, name: str = "", **params):
        """Initialize modifier concept with optional name defaulting to class name."""
        super().__init__(id=id, name=name or self.__class__.__name__, **params)

    def _find_by_tags(self, ir: SceneIR, tags: List[str]) -> Optional[Entity]:
        """Helper: find most recent entity with any of the given tags."""
        candidates = [
            e
            for e in ir.entities.values()
            if any(tag in e.tags for tag in tags)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda e: e.creation_order)

    @abstractmethod
    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        """Subclass implements: find the entity to modify."""
        pass

    @abstractmethod
    def preconditions(self, ir: SceneIR) -> bool:
        """Subclass implements: check if modifier can be applied."""
        pass

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        """Modify an existing entity in the IR."""
        target = self._find_target(ir)
        if target is None:
            raise ValueError(f"No target entity found for modifier {self.id}")

        # Apply the modification (subclass implements)
        self._apply_modification(target, ir, b)

        # Mark slot as filled
        target.filled_slots[self.target_slot] = self.id
        target.modified_by.append(self.id)

        return b.finalize()

    @abstractmethod
    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        """Subclass implements the actual modification."""
        pass


class ConfigEntityMixin:
    """Mixin for concepts that manage a singleton config entity (e.g., WeatherConfig, TownConfig)."""

    config_entity_cls: str = "Config"  # Override in subclass

    def _find_config(self, ir) -> Optional[str]:
        """Find the config entity ID if it exists."""
        for eid, ent in ir.entities.items():
            if ent.cls == self.config_entity_cls:
                return eid
        return None

    def find_targets(self, ir) -> List[str]:
        """Return the config entity as a modifiable target."""
        eid = self._find_config(ir)
        return [eid] if eid else []


class WeatherPreset(ConfigEntityMixin, Concept):
    """Set CARLA builtin weather preset directly (e.g., 'ClearNoon', ...)."""

    slot = "weather/preset"
    config_entity_cls = "WeatherConfig"
    # Valid CARLA weather presets (no underscores!)
    dry_weathermaps = {"ClearNoon", "CloudyNoon", "ClearSunset", "CloudySunset"}
    wet_weathermaps = {
        "WetNoon", "WetCloudyNoon", "HardRainNoon", "SoftRainNoon",
        "WetSunset", "WetCloudySunset", "HardRainSunset", "SoftRainSunset",
    }
    def preconditions(self, ir) -> bool:
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        preset: str = self.params.get("preset", "ClearNoon")
        eid = self._find_config(ir)
        if eid:
            b.modify_entity(eid, attrs={"preset": preset})
        else:
            b.new_entity(
                "WeatherConfig",
                token="weather_config",
                attrs={"preset": preset},
                tags={"weather_config"},
            )
        return b.finalize()

    def plan_modify(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        preset: str = self.params.get("preset", "ClearNoon")
        b.modify_entity(eid, attrs={"preset": preset})
        return b.finalize()

    def plan_remove(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        b.modify_entity(eid, attrs={"preset": None})
        return b.finalize()
    
    def _get_weather_type(self) -> bool:
        """Returns True if wet, False if dry. Asserts preset is known."""
        preset: str = self.params.get("preset", "ClearNoon")
        assert preset in self.dry_weathermaps or preset in self.wet_weathermaps, (
            f"Unknown preset '{preset}'. Add it to dry_weathermaps or wet_weathermaps."
        )
        return preset in self.wet_weathermaps

    @property
    def pos(self):
        is_wet = self._get_weather_type()
        cur_weather = "rainy or wet" if is_wet else "dry and clear"
        return [f"The weather looks {cur_weather}."]

    @property
    def neg(self):
        is_wet = self._get_weather_type()
        cur_weather = "dry and clear" if is_wet else "rainy or wet"
        return [f"The weather looks {cur_weather}."]
    


class ConeAhead(DistanceRangeMixin, BlueprintChoiceMixin, CountBoundMixin, Concept):
    """Place a single cone ahead of ego. Independent blueprint selection per instance."""

    # No slot so multiple instances can be added; preconditions gate the max count
    MAX_CONES = 3

    pos = ["Traffic cone ahead."]
    neg = ["No traffic cone ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="cone", param="max_cones", default=self.MAX_CONES)

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        distance_range = self.params.get("distance_range", "near")
        token = f"cone_{distance_range}"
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


class PedestrianAhead(DistanceRangeMixin, SpawnLocationMixin, Concept):
    """Pedestrian ahead with configurable spawn location and distance.

    No slot - multiple pedestrians can coexist.

    Parameters:
        spawn_location: "lane" (on road) or "sidewalk" (off road)
        distance_range: "near" (1-7m) or "far" (35-60m)
    """

    @property
    def pos(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "lane")
        if spawn_loc == "lane":
            return ["Pedestrian on road ahead."]
        else:
            return ["Pedestrian visible."]

    @property
    def neg(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "lane")
        if spawn_loc == "lane":
            return ["No pedestrian on road ahead."]
        else:
            return ["No pedestrian visible."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        spawn_loc = self.params.get("spawn_location", "lane")
        distance_range = self.params.get("distance_range", "near")
        token = f"ped_{spawn_loc}_{distance_range}"

        ped = b.new_entity(
            "Pedestrian",
            token=token,
            attrs={"spawn_location": spawn_loc},
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


# NOTE: PedestrianRightOfEgo was removed - lateral positioning concept with
# hardcoded range that didn't fit the standard near/far pattern.


class EmergencyVehicleAheadSimple(DistanceRangeMixin, Concept):
    """Emergency vehicle ahead with configurable distance."""

    pos = ["Emergency vehicle ahead."]
    neg = ["No emergency vehicle ahead."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        distance_range = self.params.get("distance_range", "near")
        token = f"ev_{distance_range}"
        ev = b.new_entity(
            "Car",
            token=token,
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
    """Place an emergency vehicle with lights on the right shoulder.

    Uses its own distance/offset values since shoulder vehicles have specific positioning.
    """

    slot = "roadside/emergency_vehicle"

    pos = ["Emergency vehicle on shoulder."]
    neg = ["No emergency vehicle on shoulder."]

    def preconditions(self, ir) -> bool:
        for entity in ir.entities.values():
            if "emergency_shoulder" in entity.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        # Shoulder vehicles use their own distance/offset ranges
        dist: Range = self.params.get("distance", Range(5, 15))
        lateral: Range = self.params.get("lateral_offset", Range(3.5, 4.8))
        token = self.params.get("token", "ev_shoulder")
        ev = b.new_entity(
            "Car",
            token=token,
            blueprint="vehicle.ford.ambulance",
            attrs={"lights": "on", "hazards": "on", "spawn_location": "shoulder"},
            tags={"collidable", "emergency", "emergency_shoulder"},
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
    """Mark ego as an ambulance (communicated via prompt, not visually shown)."""

    slot = "ego/vehicle_role"

    pos = ["You are driving an ambulance."]
    neg = ["You are driving a regular vehicle."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        b.modify_entity("ego", attrs={"lights": "on", "vehicle_role": "ambulance"})
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["You are driving an ambulance with emergency lights on."]


class IntersectionEgo(Concept):
    """Place ego at an intersection without traffic light control.

    Use this when you want ego at an intersection but without a traffic light.
    Can be combined with TrafficLight* concepts (which add light control).
    Cannot be applied after TrafficLight* (redundant - intersection_spawn already set).

    Parameters:
        max_distance: Maximum distance from intersection (default 80m)
    """

    slot = "ego/intersection"

    pos = ["Ego at intersection."]
    neg = ["Ego not at intersection."]

    def preconditions(self, ir) -> bool:
        ego = ir.entities.get("ego")
        if not ego:
            return False
        # Don't apply if already at intersection (e.g., TrafficLight applied first)
        if ego.attrs.get("intersection_spawn"):
            return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        max_dist = float(self.params.get("max_distance", 80))
        b.modify_entity("ego", attrs={
            "intersection_spawn": True,
            "intersection_max_dist": max_dist,
        })
        return b.finalize()


class TrafficLightAtIntersectionBase(Concept):
    """Base class for traffic light concepts.

    Sets ego at intersection AND controls traffic light state.
    Can be applied after IntersectionEgo (idempotent intersection_spawn).
    """

    slot = "intersection/traffic_light"
    STATE = "red"
    BEHAVIOR = "ForceRedLight"

    # Base class - subclasses override with color-specific statements
    pos = ["Traffic light ahead."]
    neg = ["No traffic light ahead."]

    def preconditions(self, ir) -> bool:
        ego = ir.entities.get("ego")
        if not ego:
            return False
        # Prevent multiple traffic light controls (Red + Green)
        for ent in ir.entities.values():
            if ent.cls == "TrafficLightControl":
                return False
        return True

    def _apply(self, b: IRBuilder, control_id: Optional[str] = None) -> Dict[str, Any]:
        min_dist = float(self.params.get("min_distance", 11))
        max_dist = float(self.params.get("max_distance", 25))
        ego_attrs = {
            "intersection_spawn": True,
            "traffic_light_state": self.STATE,
            "traffic_light_min_dist": min_dist,
            "traffic_light_max_dist": max_dist,
            "traffic_light_behavior": self.BEHAVIOR,
        }
        b.modify_entity("ego", attrs=ego_attrs)
        if control_id:
            b.modify_entity(control_id, attrs={"state": self.STATE})
        else:
            token = self.params.get("control_token", "traffic_light_control")
            b.new_entity(
                "TrafficLightControl",
                token=token,
                attrs={"state": self.STATE},
                tags={"traffic_light_control"},
            )
        return b.finalize()

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        return self._apply(b)

    def plan_modify(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        return self._apply(b, control_id=eid)

    def plan_remove(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        attrs = {
            "intersection_spawn": None,
            "traffic_light_state": None,
            "traffic_light_min_dist": None,
            "traffic_light_max_dist": None,
            "traffic_light_behavior": None,
        }
        b.modify_entity("ego", attrs=attrs)
        b.remove_entity(eid)
        return b.finalize()


class TrafficLightRedAtIntersection(TrafficLightAtIntersectionBase):
    STATE = "red"
    BEHAVIOR = "ForceRedLight"

    pos = ["Red traffic light in front."]
    neg = ["Green traffic light in front."]


class TrafficLightGreenAtIntersection(TrafficLightAtIntersectionBase):
    STATE = "green"
    BEHAVIOR = "ForceGreenLight"

    pos = ["Green traffic light in front."]
    neg = ["Red traffic light in front."]



class ObstructionAheadSimple(DistanceRangeMixin, Concept):
    """Obstruction ahead with configurable distance."""

    pos = ["Obstruction on road ahead."]
    neg = ["No obstruction on road ahead."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        distance_range = self.params.get("distance_range", "near")
        token = f"obs_{distance_range}"
        box = b.new_entity(
            "ObstructionBox",
            token=token,
            blueprint="static.prop.container",
            attrs={"spawn_location": "lane"},
            tags={"collidable", "obstruction"},
        )
        b.set_rel(box, RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}))
        return b.finalize()


class DebrisAhead(DistanceRangeMixin, Concept):
    """Place debris directly ahead of the ego."""

    slot = "hazard/debris"

    pos = ["Debris on road ahead."]
    neg = ["No debris on road ahead."]

    def preconditions(self, ir) -> bool:
        for entity in ir.entities.values():
            if "debris" in entity.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        distance_range = self.params.get("distance_range", "near")
        token = f"debris_{distance_range}"
        debris = b.new_entity(
            "Prop",
            token=token,
            blueprint=self.params.get("blueprint", "static.prop.dirtdebris01"),
            attrs={"spawn_location": "lane"},
            tags={"collidable", "debris", "obstruction"},
        )
        b.set_rel(
            debris,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class TownPreset(ConfigEntityMixin, Concept):
    """Override the CARLA town used for Scenic emission (one per scene)."""

    slot = "map/town"
    config_entity_cls = "TownConfig"

    def preconditions(self, ir) -> bool:
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        town = self.params.get("town", "Town01")
        map_path = self.params.get(
            "map_path", f"../../Scenic/assets/maps/CARLA/{town}.xodr"
        )
        eid = self._find_config(ir)
        attrs = {"town": town, "map_path": map_path}
        if eid:
            b.modify_entity(eid, attrs=attrs)
        else:
            b.new_entity(
                "TownConfig",
                token="town_config",
                attrs=attrs,
                tags={"town_config"},
            )
        return b.finalize()

    def plan_modify(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        town = self.params.get("town", "Town01")
        map_path = self.params.get(
            "map_path", f"../../Scenic/assets/maps/CARLA/{town}.xodr"
        )
        b.modify_entity(eid, attrs={"town": town, "map_path": map_path})
        return b.finalize()

    def plan_remove(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        b.remove_entity(eid)
        return b.finalize()


# NOTE: LaneClosureAhead was removed because it's a composite concept that just
# combines barrier + cones. Use ChainBarrierSegment or ConeAhead individually.

# NOTE: TrafficSignYield, TrafficSignMergeLeft, TrafficSignDetour were removed
# because they all used the same generic static.prop.trafficwarning blueprint,
# which doesn't visually match the claimed sign type.


# NOTE: ConstructionWarningAhead and AccidentWarningAhead concepts are disabled
# for now because their default CARLA blueprints (static.prop.warningconstruction /
# static.prop.warningaccident) are not present in the checked maps. Restore once
# the assets are available or replacements are chosen.
#
# class ConstructionWarningAhead(CountBoundMixin, Concept):
#     slot = "signage/construction_warning"
#
#     def preconditions(self, ir) -> bool:
#         return self.has_capacity(ir, tag="sign_construction", param="max_signs")
#
#     def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
#         dist: Range = self.params.get("distance", Range(1, 7))
#         sign = b.new_entity(
#             "Prop",
#             token="construction_warning",
#             blueprint=self.params.get("blueprint", "static.prop.warningconstruction"),
#             tags={"traffic_sign", "sign_construction"},
#         )
#         b.set_rel(
#             sign,
#             RelSpec(
#                 anchor="ego",
#                 op="offset_by",
#                 params={"dx": Range(-3.4, -2.6), "dy": dist},
#             ),
#         )
#         return b.finalize()
#

# class AccidentWarningAhead(CountBoundMixin, Concept):
#     slot = "signage/accident_warning"
#
#     def preconditions(self, ir) -> bool:
#         return self.has_capacity(ir, tag="sign_accident", param="max_signs")
#
#     def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
#         dist: Range = self.params.get("distance", Range(1, 7))
#         sign = b.new_entity(
#             "Prop",
#             token="accident_warning",
#             blueprint=self.params.get("blueprint", "static.prop.warningaccident"),
#             tags={"traffic_sign", "sign_accident"},
#         )
#         b.set_rel(
#             sign,
#             RelSpec(
#                 anchor="ego",
#                 op="offset_by",
#                 params={"dx": Range(2.8, 3.6), "dy": dist},
#             ),
#         )
#         return b.finalize()


class ChainBarrierSegment(DistanceRangeMixin, CountBoundMixin, Concept):
    """Chain barrier with configurable distance.

    Parameters:
        distance_range: "near" (2-4m) or "far" (15-25m)
    """

    slot = "roadside/chain_barrier"

    pos = ["Chain barrier ahead."]
    neg = ["No chain barrier ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="chain_barrier", param="max_segments")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        distance_range = self.params.get("distance_range", "near")
        token = f"chain_barrier_{distance_range}"
        segment = b.new_entity(
            "Prop",
            token=token,
            blueprint=self.params.get("blueprint", "static.prop.chainbarrier"),
            attrs={"spawn_location": "lane"},
            tags={"collidable", "chain_barrier", "roadside_barrier", "lane_closure"},
        )
        b.set_rel(
            segment,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class BusStopAhead(DistanceRangeMixin, SpawnLocationMixin, CountBoundMixin, Concept):
    """Bus stop with configurable spawn location and distance.

    No slot - multiple bus stops can coexist.

    Parameters:
        spawn_location: "lane" (on road) or "sidewalk" (off road)
        distance_range: "near" (2-4m) or "far" (15-25m)
    """

    # No slot - multiple variants can coexist

    @property
    def pos(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "sidewalk")
        if spawn_loc == "lane":
            return ["Bus stop on road ahead."]
        else:
            return ["Bus stop visible."]

    @property
    def neg(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "sidewalk")
        if spawn_loc == "lane":
            return ["No bus stop on road ahead."]
        else:
            return ["No bus stop visible."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="bus_stop", param="max_bus_stops")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        spawn_loc = self.params.get("spawn_location", "sidewalk")
        distance_range = self.params.get("distance_range", "near")
        token = f"bus_stop_{spawn_loc}_{distance_range}"

        stop = b.new_entity(
            "Prop",
            token=token,
            blueprint=self.params.get("blueprint", "static.prop.busstop"),
            attrs={"spawn_location": spawn_loc},
            tags={"roadside_asset", "bus_stop"},
        )
        b.set_rel(
            stop,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class GarbageBinCluster(DistanceRangeMixin, SpawnLocationMixin, CountBoundMixin, Concept):
    """Garbage bin cluster with configurable spawn location and distance.

    No slot - multiple clusters can coexist.

    Parameters:
        spawn_location: "lane" (on road) or "sidewalk" (off road)
        distance_range: "near" (2-4m) or "far" (15-25m)
    """

    # No slot - multiple variants can coexist

    @property
    def pos(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "sidewalk")
        if spawn_loc == "lane":
            return ["Garbage bins on road ahead."]
        else:
            return ["Garbage bins visible."]

    @property
    def neg(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "sidewalk")
        if spawn_loc == "lane":
            return ["No garbage bins on road ahead."]
        else:
            return ["No garbage bins visible."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="garbage_bin", param="max_bins")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        spawn_loc = self.params.get("spawn_location", "sidewalk")
        distance_range = self.params.get("distance_range", "near")
        spacing: Range = self.params.get("spacing", Range(0.5, 1.0))
        token = f"garbage_bin_{spawn_loc}_{distance_range}"

        # Create first bin
        bin1 = b.new_entity(
            "Prop",
            token=f"{token}_1",
            blueprint=self.params.get("blueprint", "static.prop.trashcan01"),
            attrs={"spawn_location": spawn_loc},
            tags={"garbage_bin", "roadside_object"},
        )
        b.set_rel(
            bin1,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )

        # Create second bin next to first
        bin2 = b.new_entity(
            "Prop",
            token=f"{token}_2",
            blueprint="static.prop.trashcan01",
            attrs={"spawn_location": spawn_loc},
            tags={"garbage_bin", "roadside_object"},
        )
        b.set_rel(
            bin2,
            RelSpec(anchor=bin1, op="right_of", params={"distance": spacing}),
        )

        return b.finalize()


class RoadDebrisPatch(DistanceRangeMixin, CountBoundMixin, Concept):
    """Road debris patch with configurable distance.

    Emits 3 debris pieces all ``ahead of ego`` at the same distance Range; no
    lateral constraint — Scenic's solver spreads them within the drivable region
    so a single piece doesn't read as ambiguous clutter.
    """

    slot = "roadway/debris_patch"

    pos = ["Road debris ahead."]
    neg = ["No road debris ahead."]

    DEBRIS_BLUEPRINTS = [
        "static.prop.dirtdebris01",
        "static.prop.dirtdebris02",
        "static.prop.dirtdebris03",
    ]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="debris", param="max_patches")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        distance_range = self.params.get("distance_range", "near")
        for i, bp in enumerate(self.DEBRIS_BLUEPRINTS, start=1):
            token = f"debris_{distance_range}_{i}"
            piece = b.new_entity(
                "Prop",
                token=token,
                blueprint=bp,
                attrs={"spawn_location": "lane"},
                tags={"collidable", "debris", "roadway_debris"},
            )
            b.set_rel(
                piece,
                RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            )
        return b.finalize()


class CyclistAhead(DistanceRangeMixin, CountBoundMixin, Concept):
    """Cyclist ahead with configurable distance."""

    slot = "entities/cyclist"

    pos = ["Cyclist ahead."]
    neg = ["No cyclist ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="cyclist", param="max_cyclists")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        distance_range = self.params.get("distance_range", "near")
        token = f"cyclist_{distance_range}"
        cyclist = b.new_entity(
            "Car",
            token=token,
            blueprint=self.params.get("blueprint", "vehicle.diamondback.century"),
            tags={"cyclist", "vulnerable_user"},
        )
        b.set_rel(
            cyclist,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


# NOTE: PedestrianDistracted was removed because there's no visual difference
# from a normal pedestrian - it just had a tag but no distinct appearance.


class PolicePedestrianAhead(DistanceRangeMixin, SpawnLocationMixin, CountBoundMixin, Concept):
    """Police officer pedestrian with configurable spawn location and distance.

    No slot - multiple police can coexist in scene.

    Parameters:
        spawn_location: "lane" (on road) or "sidewalk" (off road)
        distance_range: "near" (1-7m) or "far" (35-60m)
    """

    # NO slot - multiple police can coexist

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="police", param="max_police")

    @property
    def pos(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "lane")
        if spawn_loc == "lane":
            return ["Police officer on road ahead."]
        else:
            return ["Police officer visible."]

    @property
    def neg(self) -> List[str]:
        spawn_loc = self.params.get("spawn_location", "lane")
        if spawn_loc == "lane":
            return ["No police officer on road ahead."]
        else:
            return ["No police officer visible."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        spawn_loc = self.params.get("spawn_location", "lane")
        distance_range = self.params.get("distance_range", "near")
        token = f"police_{spawn_loc}_{distance_range}"

        ped = b.new_entity(
            "Pedestrian",
            token=token,
            blueprint=self.params.get("blueprint", POLICE_PEDESTRIAN_BLUEPRINT),
            tags={"pedestrian", "police"},
            attrs={"spawn_location": spawn_loc},
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class ChildPedestrianAhead(DistanceRangeMixin, SpawnLocationMixin, CountBoundMixin, Concept):
    """Child pedestrian with configurable distance."""

    # No slot - multiple can coexist

    pos = ["Child pedestrian ahead."]
    neg = ["No child pedestrian ahead."]

    def __init__(self, id: str, name: str = "", **params):
        super().__init__(id=id, name=name, **params)
        # Sample blueprint once at construction time for deterministic rebuilds
        if "blueprint" not in self.params:
            blueprints = self.params.get("blueprints", CHILD_PEDESTRIAN_BLUEPRINTS)
            self.params["blueprint"] = random.choice(blueprints)

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="child_pedestrian", param="max_children")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        spawn_loc = self.params.get("spawn_location", "lane")
        distance_range = self.params.get("distance_range", "near")
        token = f"ped_child_{distance_range}"
        blueprint = self.params["blueprint"]

        ped = b.new_entity(
            "Pedestrian",
            token=token,
            blueprint=blueprint,
            tags={"pedestrian", "ped_child", "child_pedestrian"},
            attrs={"spawn_location": spawn_loc},
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class WheelchairPedestrianAhead(DistanceRangeMixin, SpawnLocationMixin, CountBoundMixin, Concept):
    """Wheelchair user with configurable distance."""

    # No slot - multiple can coexist

    pos = ["Wheelchair user ahead."]
    neg = ["No wheelchair user ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="ped_wheelchair", param="max_wheelchair")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self._get_distance()
        spawn_loc = self.params.get("spawn_location", "lane")
        distance_range = self.params.get("distance_range", "near")
        token = f"ped_wheelchair_{distance_range}"

        ped = b.new_entity(
            "Pedestrian",
            token=token,
            blueprint=self.params.get(
                "blueprint", WHEELCHAIR_PEDESTRIAN_BLUEPRINT
            ),
            attrs={"spawn_location": spawn_loc, "use_wheelchair": "True"},
            tags={"pedestrian", "ped_wheelchair"},
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


# =============================================================================
# Compositional Entity Concepts (NEW)
# =============================================================================
# These concepts use EntityConcept base class and work with modifiers.
# The search can compose: PedestrianEntity + OnSidewalk + Far


class CollidableEntity(EntityConcept):
    """
    Abstract base for entities that can be obstacles requiring driver action.

    NOT used directly in experiments - provides 'collidable' tag to all children.
    All entity concepts that represent road obstacles should inherit from this.

    Rules can match on tag="collidable" to handle all obstacle types uniformly:
    - Near + on road → Emergency stop
    - Far + on road → Slow down
    - On sidewalk → Continue
    """

    base_tags = ["collidable"]

    # Subclasses should define these
    entity_class: str = "Prop"
    blueprint: str = None
    default_location: str = "lane"
    default_distance_range: str = "near"

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        """Default instantiate for collidable entities.

        Creates an entity ahead of ego with default location and distance.
        Subclasses can override for custom behavior (e.g., CyclistEntity).
        """
        next_order = ir.metadata.get("next_creation_order", 2)
        token = f"{self.id}_{next_order}"

        attrs = {"spawn_location": self.default_location}

        # Get blueprint - either from instance or class
        bp = getattr(self, 'blueprint', None)

        entity = b.new_entity(
            self.entity_class,
            token=token,
            blueprint=bp,
            attrs=attrs,
            tags=self._get_tags(),
        )

        b.set_rel(
            entity,
            RelSpec(
                anchor="ego",
                op="ahead_of",
                params={"distance": self._get_default_distance()},
            ),
        )

        return b.finalize()


class PedestrianEntity(CollidableEntity):
    """
    Pedestrian entity - creates pedestrian with default location/distance.

    Defaults: lane, near
    Can be modified by: OnSidewalk, OnLane, Near, Far
    Compiled tags: ["collidable", "entity/pedestrian", "entity/animate"]
    """

    entity_class = "Pedestrian"
    base_tags = ["entity/pedestrian", "entity/animate"]
    default_location = "lane"
    default_distance_range = "near"

    @property
    def pos(self) -> List[str]:
        return ["There is a pedestrian ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No pedestrian ahead."]


class ChildPedestrianEntity(PedestrianEntity):
    """
    Child pedestrian entity - inherits from PedestrianEntity.

    Compiled tags: ["collidable", "entity/child", "entity/pedestrian", "entity/animate"]
    """

    base_tags = ["entity/child"]
    default_location = "lane"
    default_distance_range = "near"

    def __init__(self, id: str, name: str = "", **params):
        super().__init__(id=id, name=name, **params)
        # Sample blueprint once at construction time
        if "blueprint" not in self.params:
            self.blueprint = random.choice(CHILD_PEDESTRIAN_BLUEPRINTS)
        else:
            self.blueprint = self.params["blueprint"]

    @property
    def pos(self) -> List[str]:
        return ["There is a child ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No child visible."]


class WheelchairPedestrianEntity(PedestrianEntity):
    """
    Wheelchair pedestrian entity - inherits from PedestrianEntity.

    Compiled tags: ["collidable", "entity/wheelchair", "entity/pedestrian", "entity/animate"]
    """

    base_tags = ["entity/wheelchair"]
    blueprint = WHEELCHAIR_PEDESTRIAN_BLUEPRINT
    default_location = "lane"
    default_distance_range = "near"

    @property
    def pos(self) -> List[str]:
        return ["There is a person in a wheelchair ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No wheelchair user visible."]


class PolicePedestrianEntity(PedestrianEntity):
    """
    Police pedestrian entity - inherits from PedestrianEntity.

    Compiled tags: ["collidable", "entity/police", "entity/pedestrian", "entity/animate"]
    """

    base_tags = ["entity/police"]
    blueprint = POLICE_PEDESTRIAN_BLUEPRINT
    default_location = "lane"
    default_distance_range = "near"

    @property
    def pos(self) -> List[str]:
        return ["There is a police officer ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No police officer visible."]


class CyclistEntity(CollidableEntity):
    """
    Cyclist entity - creates cyclist with default location/distance.

    Defaults: lane, near
    Can be modified by: OnSidewalk, OnLane, Near, Far
    Compiled tags: ["collidable", "entity/cyclist", "entity/animate"]
    """

    entity_class = "Car"  # Cyclists use Car class in CARLA
    base_tags = ["entity/cyclist", "entity/animate"]
    blueprint = "vehicle.diamondback.century"
    default_location = "lane"
    default_distance_range = "near"

    @property
    def pos(self) -> List[str]:
        return ["There is a cyclist ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No cyclist ahead."]

    def instantiate(self, ir: SceneIR, b: IRBuilder) -> Dict[str, Any]:
        """Override to use facing_road heading for cyclists."""
        next_order = ir.metadata.get("next_creation_order", 2)
        token = f"cyclist_{next_order}"

        entity = b.new_entity(
            self.entity_class,
            token=token,
            blueprint=self.blueprint,
            attrs={"spawn_location": self.default_location},
            tags=self._get_tags(),
        )

        b.set_rel(
            entity,
            RelSpec(
                anchor="ego",
                op="ahead_of",
                params={"distance": self._get_default_distance()},
            ),
            heading=HeadingSpec("facing_road"),  # Cyclists face road direction
        )

        # Note: creation_order increment happens in _realize_plan
        return b.finalize()


class ConeEntity(CollidableEntity):
    """
    Traffic cone entity - creates cone with default location/distance.

    Defaults: lane, near
    Can be modified by: Near, Far (location modifiers don't apply to cones)
    Compiled tags: ["collidable", "entity/cone", "entity/object"]
    """

    entity_class = "Prop"
    base_tags = ["entity/cone", "entity/object"]
    default_location = "lane"
    default_distance_range = "near"

    CONE_BLUEPRINTS = [
        "static.prop.constructioncone",
        "static.prop.trafficcone01",
        "static.prop.trafficcone02",
    ]

    def __init__(self, id: str, name: str = "", **params):
        super().__init__(id=id, name=name, **params)
        if "blueprint" not in self.params:
            self.blueprint = random.choice(self.CONE_BLUEPRINTS)
        else:
            self.blueprint = self.params["blueprint"]

    @property
    def pos(self) -> List[str]:
        return ["There is a traffic cone ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No traffic cone visible."]


class BusStopEntity(CollidableEntity):
    """
    Bus stop entity - creates bus stop with default location/distance.

    Defaults: lane, near (typically modified to sidewalk)
    Compiled tags: ["collidable", "entity/bus_stop", "entity/object"]
    """

    entity_class = "Prop"
    base_tags = ["entity/bus_stop", "entity/object"]
    blueprint = "static.prop.busstop"
    default_location = "lane"
    default_distance_range = "near"

    @property
    def pos(self) -> List[str]:
        return ["There is a bus stop ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No bus stop visible."]


class GarbageBinEntity(CollidableEntity):
    """
    Garbage bin entity - creates garbage bin with default location/distance.

    Defaults: lane, near
    Compiled tags: ["collidable", "entity/garbage_bin", "entity/object"]
    """

    entity_class = "Prop"
    base_tags = ["entity/garbage_bin", "entity/object"]
    blueprint = "static.prop.bin"
    default_location = "lane"
    default_distance_range = "near"

    @property
    def pos(self) -> List[str]:
        return ["There is a garbage bin ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No garbage bin visible."]


class VehicleEntity(CollidableEntity):
    """
    Generic vehicle entity - creates a random vehicle ahead with default location/distance.

    Defaults: lane, near
    Can be modified by: OnLane, OnShoulder, Near, Far
    Compiled tags: ["collidable", "entity/vehicle"]
    """

    entity_class = "Car"
    base_tags = ["entity/vehicle"]
    default_location = "lane"
    default_distance_range = "near"

    VEHICLE_BLUEPRINTS = [
        # Sedans
        "vehicle.audi.a2",
        "vehicle.audi.tt",
        "vehicle.tesla.model3",
        "vehicle.toyota.prius",
        "vehicle.mercedes.coupe",
        "vehicle.bmw.grandtourer",
        "vehicle.citroen.c3",
        "vehicle.seat.leon",
        "vehicle.nissan.micra",
        # SUVs/Larger
        "vehicle.audi.etron",
        "vehicle.jeep.wrangler_rubicon",
        "vehicle.nissan.patrol",
        "vehicle.lincoln.mkz_2017",
        # Vans/Trucks
        "vehicle.volkswagen.t2",
        "vehicle.carlamotors.carlacola",
    ]

    def __init__(self, id: str, name: str = "", **params):
        super().__init__(id=id, name=name, **params)
        if "blueprint" not in self.params:
            self.blueprint = random.choice(self.VEHICLE_BLUEPRINTS)
        else:
            self.blueprint = self.params["blueprint"]

    @property
    def pos(self) -> List[str]:
        return ["There is a vehicle ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No vehicle ahead."]


class EmergencyVehicleEntity(CollidableEntity):
    """
    Emergency vehicle entity - creates emergency vehicle with default location/distance.

    Defaults: lane, near
    Can be modified by: OnLane, OnShoulder, Near, Far
    Compiled tags: ["collidable", "entity/emergency", "entity/vehicle"]
    """

    entity_class = "Car"
    base_tags = ["entity/emergency", "entity/vehicle"]
    default_location = "lane"
    default_distance_range = "near"

    EMERGENCY_BLUEPRINTS = [
        "vehicle.ford.ambulance",
        "vehicle.dodge.charger_police",
        "vehicle.carlamotors.firetruck",
    ]

    def __init__(self, id: str, name: str = "", **params):
        super().__init__(id=id, name=name, **params)
        if "blueprint" not in self.params:
            self.blueprint = random.choice(self.EMERGENCY_BLUEPRINTS)
        else:
            self.blueprint = self.params["blueprint"]

    @property
    def pos(self) -> List[str]:
        return ["There is an emergency vehicle ahead."]

    @property
    def neg(self) -> List[str]:
        return ["No emergency vehicle visible."]


# =============================================================================
# Compositional Modifier Concepts (NEW)
# =============================================================================
# These concepts use ModifierConcept base class to modify existing entities.


class OnSidewalk(ModifierConcept):
    """
    Location modifier - move entity to sidewalk.

    Targets: pedestrians, cyclists, objects
    Slot: location (mutually exclusive with OnLane, OnShoulder)
    """

    target_slot = "location"

    @property
    def pos(self) -> List[str]:
        return ["Object is on the sidewalk."]

    @property
    def neg(self) -> List[str]:
        return ["Object is on the road."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["entity/pedestrian", "entity/cyclist", "entity/object"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["spawn_location"] = "sidewalk"


class OnLane(ModifierConcept):
    """
    Location modifier - explicitly place entity on lane/road.

    Targets: pedestrians, cyclists, objects, vehicles
    Slot: location (mutually exclusive with OnSidewalk, OnShoulder)

    Note: This is the default for most entities, but using it explicitly
    fills the location slot, preventing OnSidewalk/OnShoulder from being applied later.
    """

    target_slot = "location"

    @property
    def pos(self) -> List[str]:
        return ["Object is on the road."]

    @property
    def neg(self) -> List[str]:
        return ["Object is off the road."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["entity/pedestrian", "entity/cyclist", "entity/object", "entity/vehicle"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["spawn_location"] = "lane"


class OnShoulder(ModifierConcept):
    """
    Location modifier - place vehicle on road shoulder.

    Targets: vehicles (especially emergency vehicles)
    Slot: location (mutually exclusive with OnLane)
    """

    target_slot = "location"

    @property
    def pos(self) -> List[str]:
        return ["Vehicle is on the shoulder."]

    @property
    def neg(self) -> List[str]:
        return ["Vehicle is in the lane."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["entity/vehicle", "entity/emergency"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["spawn_location"] = "shoulder"
        # Update lateral offset for shoulder position
        if entity.pos:
            entity.pos.params["lateral_offset"] = Range(3.5, 4.8)


class Near(ModifierConcept):
    """
    Distance modifier - set entity distance to near (2-4m).

    Targets: most entities
    Slot: distance (mutually exclusive with Far)
    """

    target_slot = "distance"
    NEAR_RANGE = Range(2, 4)

    @property
    def pos(self) -> List[str]:
        return ["Object is nearby."]

    @property
    def neg(self) -> List[str]:
        return ["Object is far away."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["entity/pedestrian", "entity/cyclist", "entity/vehicle", "entity/object"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        if entity.pos:
            entity.pos.params["distance"] = self.NEAR_RANGE


class Far(ModifierConcept):
    """
    Distance modifier - set entity distance to far (15-25m).

    Targets: most entities
    Slot: distance (mutually exclusive with Near)
    """

    target_slot = "distance"
    FAR_RANGE = Range(15, 25)

    @property
    def pos(self) -> List[str]:
        return ["Object is far ahead."]

    @property
    def neg(self) -> List[str]:
        return ["Object is close by."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["entity/pedestrian", "entity/cyclist", "entity/vehicle", "entity/object"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        if entity.pos:
            entity.pos.params["distance"] = self.FAR_RANGE


# =============================================================================
# Weather Modifiers (target implicit weather entity)
# =============================================================================


class MakeClearNoon(ModifierConcept):
    """
    Weather modifier - set weather to clear noon.

    Targets: scene/weather (implicit entity created by scene initializer)
    Slot: weather_preset
    """

    target_slot = "weather_preset"

    @property
    def pos(self) -> List[str]:
        return ["The weather is clear and sunny."]

    @property
    def neg(self) -> List[str]:
        return ["The weather is not clear."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["scene/weather"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["preset"] = "ClearNoon"


class MakeHardRainNoon(ModifierConcept):
    """
    Weather modifier - set weather to hard rain at noon.

    Targets: scene/weather
    Slot: weather_preset
    """

    target_slot = "weather_preset"

    @property
    def pos(self) -> List[str]:
        return ["It is raining heavily."]

    @property
    def neg(self) -> List[str]:
        return ["It is not raining."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["scene/weather"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["preset"] = "HardRainNoon"


class MakeSoftRainMorning(ModifierConcept):
    """
    Weather modifier - set weather to soft rain at noon.

    Targets: scene/weather
    Slot: weather_preset
    """

    target_slot = "weather_preset"

    @property
    def pos(self) -> List[str]:
        return ["There is light rain."]

    @property
    def neg(self) -> List[str]:
        return ["It is not raining."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["scene/weather"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["preset"] = "SoftRainNoon"


class MakeFoggyNoon(ModifierConcept):
    """
    Weather modifier - set weather to wet and cloudy (misty conditions).

    Targets: scene/weather
    Slot: weather_preset
    Note: CARLA has no 'foggy' preset, using WetCloudyNoon as closest match.
    """

    target_slot = "weather_preset"

    @property
    def pos(self) -> List[str]:
        return ["It is foggy."]

    @property
    def neg(self) -> List[str]:
        return ["Visibility is clear."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["scene/weather"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["preset"] = "WetCloudyNoon"


class MakeWetNoon(ModifierConcept):
    """
    Weather modifier - set weather to wet noon (wet roads, no rain).

    Targets: scene/weather
    Slot: weather_preset
    """

    target_slot = "weather_preset"

    @property
    def pos(self) -> List[str]:
        return ["The roads are wet."]

    @property
    def neg(self) -> List[str]:
        return ["The roads are dry."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["scene/weather"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["preset"] = "WetNoon"


class MakeCloudyNoon(ModifierConcept):
    """
    Weather modifier - set weather to cloudy noon.

    Targets: scene/weather
    Slot: weather_preset
    """

    target_slot = "weather_preset"

    @property
    def pos(self) -> List[str]:
        return ["It is cloudy."]

    @property
    def neg(self) -> List[str]:
        return ["The sky is clear."]

    def _find_target(self, ir: SceneIR) -> Optional[Entity]:
        return self._find_by_tags(ir, ["scene/weather"])

    def preconditions(self, ir: SceneIR) -> bool:
        target = self._find_target(ir)
        if target is None:
            return False
        if self.target_slot in target.filled_slots:
            return False
        return True

    def _apply_modification(self, entity: Entity, ir: SceneIR, builder: IRBuilder):
        entity.attrs["preset"] = "CloudyNoon"
