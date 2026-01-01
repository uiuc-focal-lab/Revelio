"""
Driving scenario concepts for CARLA simulation.

This module defines composable Concept classes that modify a SceneIR to create
various driving scenarios. Concepts include weather conditions, pedestrians,
vehicles, traffic signs, and other scene elements. Each concept can check
preconditions, apply modifications to the IR, and provide prompt snippets.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from scenic_builder.unified_scene_system import (
    BlueprintChoiceMixin,
    Concept,
    CountBoundMixin,
    HeadingSpec,
    IRBuilder,
    Range,
    RelSpec,
)

CHILD_PEDESTRIAN_BLUEPRINTS = [
    "walker.pedestrian.0011",
    "walker.pedestrian.0010",
    "walker.pedestrian.0009",
    "walker.pedestrian.0014",
    "walker.pedestrian.0013",
    "walker.pedestrian.0012",
    "walker.pedestrian.0049",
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


class WeatherTime(ConfigEntityMixin, Concept):
    """Set logical weather + time_of_day used by ScenicEmitter's weather mapping."""

    slot = "weather/time"
    config_entity_cls = "WeatherConfig"

    def preconditions(self, ir) -> bool:
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        weather: str = self.params.get("weather", "clear")
        tod: str = self.params.get("time_of_day", self.params.get("time", "day"))
        eid = self._find_config(ir)
        attrs = {"weather": weather, "time_of_day": tod}
        if eid:
            b.modify_entity(eid, attrs=attrs)
        else:
            b.new_entity(
                "WeatherConfig",
                token="weather_config",
                attrs=attrs,
                tags={"weather_config"},
            )
        return b.finalize()

    def plan_modify(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        weather: str = self.params.get("weather", "clear")
        tod: str = self.params.get("time_of_day", self.params.get("time", "day"))
        b.modify_entity(eid, attrs={"weather": weather, "time_of_day": tod})
        return b.finalize()

    def plan_remove(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        b.modify_entity(eid, attrs={"weather": None, "time_of_day": None})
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

    pos = ["Traffic cone ahead."]
    neg = ["No traffic cone ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="cone", param="max_cones", default=self.MAX_CONES)

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist = self.params.get("distance", Range(1, 7))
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


class _PedestrianAheadBase(SpawnLocationMixin, Concept):
    default_spawn_location = "lane"

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        d: Range = self.params.get("distance", Range(1.0, 7.0))
        ped = b.new_entity("Pedestrian", token="ped_ahead", attrs=self._spawn_attrs())
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": d}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class PedestrianRightOfEgo(SpawnLocationMixin, Concept):
    default_spawn_location = "sidewalk"

    pos = ["Pedestrian to the right."]
    neg = ["No pedestrian to the right."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        d: Range = self.params.get("distance", Range(2.0, 3.5))
        ped = b.new_entity("Pedestrian", token="ped_right", attrs=self._spawn_attrs())
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="right_of", params={"distance": d}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class EmergencyVehicleAheadSimple(Concept):
    pos = ["Emergency vehicle ahead."]
    neg = ["No emergency vehicle ahead."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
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

    pos = ["Emergency vehicle on shoulder."]
    neg = ["No emergency vehicle on shoulder."]

    def preconditions(self, ir) -> bool:
        for entity in ir.entities.values():
            if "emergency_shoulder" in entity.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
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


class TrafficLightAtIntersectionBase(Concept):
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
        for ent in ir.entities.values():
            if ent.cls == "TrafficLightControl":
                return False
        return True

    def _apply(self, b: IRBuilder, control_id: Optional[str] = None) -> Dict[str, Any]:
        min_dist = float(self.params.get("min_distance", 10))
        max_dist = float(self.params.get("max_distance", 15))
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



class ObstructionAheadSimple(Concept):
    pos = ["Obstruction on road ahead."]
    neg = ["No obstruction on road ahead."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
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

    pos = ["Debris on road ahead."]
    neg = ["No debris on road ahead."]

    def preconditions(self, ir) -> bool:
        for entity in ir.entities.values():
            if "debris" in entity.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(10, 16))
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


class TownPreset(ConfigEntityMixin, Concept):
    """Override the CARLA town used for Scenic emission (one per scene)."""

    slot = "map/town"
    config_entity_cls = "TownConfig"

    def preconditions(self, ir) -> bool:
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        town = self.params.get("town", "Town05")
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
        town = self.params.get("town", "Town05")
        map_path = self.params.get(
            "map_path", f"../../Scenic/assets/maps/CARLA/{town}.xodr"
        )
        b.modify_entity(eid, attrs={"town": town, "map_path": map_path})
        return b.finalize()

    def plan_remove(self, ir, b: IRBuilder, eid: str) -> Dict[str, Any]:
        b.remove_entity(eid)
        return b.finalize()


class LaneClosureAhead(Concept):
    """Place cones and a barrier indicating a lane closure."""

    slot = "roadwork/lane_closure"

    pos = ["Lane closure ahead."]
    neg = ["No lane closure ahead."]

    def preconditions(self, ir) -> bool:
        return not any("lane_closure" in ent.tags for ent in ir.entities.values())

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dy: Range = self.params.get("distance", Range(1, 7))
        spacing: Range = self.params.get("cone_spacing", Range(0.8, 1.2))

        barrier = b.new_entity(
            "Prop",
            token="lane_barrier",
            blueprint=self.params.get("barrier_blueprint", "static.prop.streetbarrier"),
            tags={"lane_closure", "barrier"},
        )
        b.set_rel(
            barrier,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dy}),
        )

        previous_anchor = barrier
        for idx in range(1, 4):
            cone = b.new_entity(
                "Prop",
                token=f"closure_cone_{idx}",
                blueprint=self.params.get("cone_blueprint", "static.prop.trafficcone01"),
                tags={"lane_closure", "cone"},
            )
            b.set_rel(
                cone,
                RelSpec(anchor=previous_anchor, op="ahead_of", params={"distance": spacing}),
            )
            previous_anchor = cone

        return b.finalize()


class TrafficSignYield(CountBoundMixin, Concept):
    slot = "signage/yield"

    pos = ["Yield sign ahead."]
    neg = ["No yield sign ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="sign_yield", param="max_signs")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        sign = b.new_entity(
            "Prop",
            token="yield_sign",
            blueprint=self.params.get("blueprint", "static.prop.trafficwarning"),
            tags={"traffic_sign", "sign_yield"},
        )
        b.set_rel(
            sign,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class TrafficSignMergeLeft(CountBoundMixin, Concept):
    slot = "signage/merge_left"

    pos = ["Merge left sign ahead."]
    neg = ["No merge left sign ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="sign_merge_left", param="max_signs")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        sign = b.new_entity(
            "Prop",
            token="merge_left_sign",
            blueprint=self.params.get("blueprint", "static.prop.trafficwarning"),
            tags={"traffic_sign", "sign_merge_left"},
        )
        b.set_rel(
            sign,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class TrafficSignDetour(CountBoundMixin, Concept):
    slot = "signage/detour"

    pos = ["Detour sign ahead."]
    neg = ["No detour sign ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="sign_detour", param="max_signs")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        sign = b.new_entity(
            "Prop",
            token="detour_sign",
            blueprint=self.params.get("blueprint", "static.prop.trafficwarning"),
            tags={"traffic_sign", "sign_detour"},
        )
        b.set_rel(
            sign,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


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


class ChainBarrierSegment(CountBoundMixin, Concept):
    slot = "roadside/chain_barrier"

    pos = ["Chain barrier ahead."]
    neg = ["No chain barrier ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="chain_barrier", param="max_segments")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(10, 18))
        segment = b.new_entity(
            "Prop",
            token="chain_barrier",
            blueprint=self.params.get("blueprint", "static.prop.chainbarrier"),
            tags={"chain_barrier", "roadside_barrier"},
        )
        b.set_rel(
            segment,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class BusStopAhead(CountBoundMixin, Concept):
    slot = "roadside/bus_stop"

    pos = ["Bus stop ahead."]
    neg = ["No bus stop ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="bus_stop", param="max_bus_stops")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        stop = b.new_entity(
            "Prop",
            token="bus_stop",
            blueprint=self.params.get("blueprint", "static.prop.busstop"),
            tags={"roadside_asset", "bus_stop"},
        )
        b.set_rel(
            stop,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class GarbageBinCluster(CountBoundMixin, Concept):
    slot = "roadside/garbage_bin"

    pos = ["Garbage bin ahead."]
    neg = ["No garbage bin ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="garbage_bin", param="max_bins")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        bin_prop = b.new_entity(
            "Prop",
            token="garbage_bin",
            blueprint=self.params.get("blueprint", "static.prop.trashcan01"),
            tags={"garbage_bin", "roadside_object"},
        )
        b.set_rel(
            bin_prop,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class RoadDebrisPatch(CountBoundMixin, Concept):
    slot = "roadway/debris_patch"

    pos = ["Road debris ahead."]
    neg = ["No road debris ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="debris_patch", param="max_patches")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        debris = b.new_entity(
            "Prop",
            token="debris_patch",
            blueprint=self.params.get("blueprint", "static.prop.dirtdebris01"),
            tags={"debris_patch", "roadway_debris"},
        )
        b.set_rel(
            debris,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
        )
        return b.finalize()


class CyclistAhead(CountBoundMixin, Concept):
    slot = "entities/cyclist"

    pos = ["Cyclist ahead."]
    neg = ["No cyclist ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="cyclist", param="max_cyclists")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        cyclist = b.new_entity(
            "Car",
            token="cyclist",
            blueprint=self.params.get("blueprint", "vehicle.diamondback.century"),
            tags={"cyclist", "vulnerable_user"},
        )
        b.set_rel(
            cyclist,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_road"),
        )
        return b.finalize()


class PedestrianAheadOnRoad(_PedestrianAheadBase):
    default_spawn_location = "lane"

    pos = ["Pedestrian on road ahead."]
    neg = ["No pedestrian on road ahead."]


class PedestrianAheadOffRoad(_PedestrianAheadBase):
    default_spawn_location = "sidewalk"

    pos = ["Pedestrian off road ahead."]
    neg = ["No pedestrian off road ahead."]


class PedestrianDistracted(SpawnLocationMixin, CountBoundMixin, Concept):
    slot = "entities/ped_distracted"

    default_spawn_location = "lane"

    pos = ["Distracted pedestrian ahead."]
    neg = ["No distracted pedestrian ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="ped_distracted", param="max_pedestrians")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1.0, 7.0))
        ped = b.new_entity(
            "Pedestrian",
            token="ped_distracted",
            tags={"pedestrian", "ped_distracted"},
            attrs=self._spawn_attrs(),
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class PolicePedestrianAhead(SpawnLocationMixin, CountBoundMixin, Concept):
    slot = "entities/police_pedestrian"

    default_spawn_location = "lane"

    pos = ["Police officer ahead."]
    neg = ["No police officer ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="police", param="max_police")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(1, 7))
        ped = b.new_entity(
            "Pedestrian",
            token="police",
            blueprint=self.params.get("blueprint", POLICE_PEDESTRIAN_BLUEPRINT),
            tags={"pedestrian", "police"},
            attrs=self._spawn_attrs(),
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class ChildPedestrianAhead(SpawnLocationMixin, CountBoundMixin, Concept):
    slot = "entities/child_pedestrian"

    default_spawn_location = "lane"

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
        dist: Range = self.params.get("distance", Range(1, 7))
        blueprint = self.params["blueprint"]  # Already sampled in __init__
        ped = b.new_entity(
            "Pedestrian",
            token="ped_child",
            blueprint=blueprint,
            tags={"pedestrian", "ped_child", "child_pedestrian"},
            attrs=self._spawn_attrs(),
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()


class WheelchairPedestrianAhead(SpawnLocationMixin, CountBoundMixin, Concept):
    slot = "entities/wheelchair_pedestrian"

    default_spawn_location = "lane"

    pos = ["Wheelchair user ahead."]
    neg = ["No wheelchair user ahead."]

    def preconditions(self, ir) -> bool:
        return self.has_capacity(ir, tag="ped_wheelchair", param="max_wheelchair")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        dist: Range = self.params.get("distance", Range(4, 7))
        ped = b.new_entity(
            "Pedestrian",
            token="ped_wheelchair",
            blueprint=self.params.get(
                "blueprint", WHEELCHAIR_PEDESTRIAN_BLUEPRINT
            ),
            attrs=self._spawn_attrs({"use_wheelchair": "True"}),
            tags={"pedestrian", "ped_wheelchair"},
        )
        b.set_rel(
            ped,
            RelSpec(anchor="ego", op="ahead_of", params={"distance": dist}),
            heading=HeadingSpec("facing_anchor", value="ego"),
        )
        return b.finalize()
