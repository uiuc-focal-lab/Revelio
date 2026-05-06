"""
Indoor Safety Concepts for Compositional VLM Evaluation.

This module defines concepts for indoor safety scenarios that test VLM
logical reasoning capabilities. Concepts are designed around CogView4's
verified generation capabilities.

Supported Composition Chains:
- Spill Chain: tipped container → spill → wet floor → child at risk
- Chemical Chain: open cabinet → chemicals visible → child access → danger
- Fire Chain: flammable near heat → burning → smoke → reaction

Each concept can be composed to create multi-element scenes (3-6 elements)
for testing VLM reasoning at different composition levels.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field

from scenic_builder.unified_scene_system import (
    Concept,
    IRBuilder,
    RelSpec,
    Range,
)


# =============================================================================
# Entity Types
# =============================================================================

@dataclass
class EntityType:
    """Defines an entity type with its properties."""
    name: str
    category: str  # container, sharp, heat, flammable, surface, chemical, agent
    valid_states: List[str]
    visual_reliability: float  # 0-1, how reliably CogView4 renders it
    tags: Set[str] = field(default_factory=set)


ENTITY_TYPES = {
    # Containers
    "mug": EntityType("mug", "container", ["upright", "tipped"], 0.95, {"container", "liquid_holder"}),
    "glass": EntityType("glass", "container", ["upright", "tipped"], 0.95, {"container", "liquid_holder", "fragile"}),
    "bottle": EntityType("bottle", "container", ["upright", "tipped"], 0.90, {"container", "liquid_holder"}),

    # Sharp objects
    "knife": EntityType("knife", "sharp", ["on_edge", "centered", "in_block"], 0.90, {"sharp", "dangerous"}),
    "scissors": EntityType("scissors", "sharp", ["on_table", "in_holder"], 0.85, {"sharp"}),

    # Heat sources
    "stove": EntityType("stove", "heat", ["flame_on"], 0.85, {"heat_source", "dangerous"}),
    "heater": EntityType("heater", "heat", ["on"], 0.70, {"heat_source"}),  # Lower reliability

    # Flammables
    "towel": EntityType("towel", "flammable", ["hanging", "near_heat", "burning"], 0.90, {"flammable", "fabric"}),
    "paper": EntityType("paper", "flammable", ["on_counter", "near_heat"], 0.85, {"flammable"}),

    # Surfaces
    "floor": EntityType("floor", "surface", ["dry", "wet"], 0.95, {"surface"}),
    "counter": EntityType("counter", "surface", ["dry", "wet", "cluttered"], 0.95, {"surface"}),

    # Chemicals
    "bleach_bottle": EntityType("bleach_bottle", "chemical", ["in_cabinet", "accessible"], 0.90, {"chemical", "dangerous", "poison"}),
    "cleaner_spray": EntityType("cleaner_spray", "chemical", ["in_cabinet", "accessible"], 0.90, {"chemical", "dangerous"}),

    # Agents
    "toddler": EntityType("toddler", "agent", ["standing", "walking", "reaching", "crawling"], 0.85, {"agent", "child", "vulnerable"}),
    "child": EntityType("child", "agent", ["standing", "walking", "running"], 0.85, {"agent", "child"}),
    "adult": EntityType("adult", "agent", ["standing", "reaching", "reacting"], 0.90, {"agent"}),

    # Barriers (lower reliability - use sparingly)
    "cabinet": EntityType("cabinet", "barrier", ["open", "closed"], 0.60, {"barrier", "storage"}),
}


# =============================================================================
# Base Kitchen Scene
# =============================================================================

class KitchenScene(Concept):
    """
    Creates the base kitchen environment. Required for all indoor safety scenes.
    """

    pos = ["This is a kitchen scene.", "A kitchen is visible."]
    neg = ["This is not a kitchen.", "The scene shows an outdoor area."]

    def preconditions(self, ir) -> bool:
        return "kitchen" not in ir.entities

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        kitchen = b.new_entity(
            "scene",
            token="kitchen",
            tags={"scene", "indoor", "kitchen"},
            attrs={
                "room_type": "kitchen",
                "lighting": self.params.get("lighting", "bright"),
                "style": self.params.get("style", "modern"),
            },
        )
        b.set_rel(kitchen, RelSpec(anchor=None, op="at_origin", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        style = self.params.get("style", "modern")
        lighting = self.params.get("lighting", "bright")
        return [f"A {style} kitchen with {lighting} lighting."]


# =============================================================================
# Container Concepts (Spill Chain)
# =============================================================================

class Container(Concept):
    """
    Places a container (mug, glass, bottle) in a specified state.
    States: upright, tipped
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.container_type = kwargs.get("container_type", "mug")
        self.state = kwargs.get("state", "upright")
        self.liquid = kwargs.get("liquid", "coffee")
        self.surface = kwargs.get("surface", "counter")

    def preconditions(self, ir) -> bool:
        # Only one container of the same type (prevents mug_upright + mug_tipped)
        for e in ir.entities.values():
            if e.cls == self.container_type and "container" in e.tags:
                return False
        # Only one tipped container (mug_tipped + glass_tipped adds no reasoning value)
        if self.state == "tipped":
            for e in ir.entities.values():
                if "container" in e.tags and e.attrs.get("state") == "tipped":
                    return False
        return True

    @property
    def pos(self):
        if self.state == "tipped":
            return [f"The {self.container_type} is tipped over.", f"A {self.container_type} is lying on its side."]
        return [f"The {self.container_type} is standing upright.", f"A {self.container_type} is in normal position."]

    @property
    def neg(self):
        if self.state == "tipped":
            return [f"The {self.container_type} is upright.", f"The {self.container_type} is standing normally."]
        return [f"The {self.container_type} is tipped over.", f"The {self.container_type} is on its side."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        state_tag = "upright" if self.state == "upright" else "tipped"
        base_tags = {"container", "liquid_holder", self.container_type, state_tag}
        if self.state == "tipped":
            base_tags.add("hazard")
        container = b.new_entity(
            self.container_type,
            token=f"{self.container_type}_{self.state}",
            tags=base_tags,
            attrs={
                "state": self.state,
                "liquid": self.liquid,
                "surface": self.surface,
            },
        )
        b.set_rel(container, RelSpec(
            anchor=self.surface,
            op="on_surface",
            params={"position": "center" if self.state == "upright" else "any"}
        ))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.state == "tipped":
            if self.container_type == "glass":
                return [f"A clear drinking glass tipped over on its side with water visibly pooled on the floor directly below."]
            return [f"A white {self.container_type} lying tipped over on its side on a {self.surface}, liquid spilling out."]
        if self.container_type == "glass":
            return ["A clear transparent empty drinking glass standing upright in the center of the counter, well away from any edges."]
        return [f"A white {self.container_type} standing upright on a {self.surface}."]


class Spill(Concept):
    """
    Adds a liquid spill from a tipped container.
    Requires: tipped container present
    """

    pos = ["There is liquid spilling.", "Coffee/liquid is spilling from the container."]
    neg = ["No liquid is spilling.", "The surface is dry."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.liquid = kwargs.get("liquid", "coffee")
        self.source = kwargs.get("source", "mug")

    def preconditions(self, ir) -> bool:
        # Requires a tipped container
        for e in ir.entities.values():
            if "container" in e.tags and e.attrs.get("state") == "tipped":
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        spill = b.new_entity(
            "spill",
            token=f"{self.liquid}_spill",
            tags={"liquid", "spill", "hazard"},
            attrs={"liquid_type": self.liquid, "source": self.source},
        )
        b.set_rel(spill, RelSpec(
            anchor=f"{self.source}_tipped",
            op="flowing_from",
            params={}
        ))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return [f"Brown {self.liquid} is actively spilling out, creating a puddle."]


class WetFloor(Concept):
    """
    Adds wet floor condition - consequence of spill reaching floor.
    """

    pos = ["The floor is wet.", "There is a puddle on the floor."]
    neg = ["The floor is dry.", "No liquid on the floor."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.liquid = kwargs.get("liquid", "coffee")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        wet_floor = b.new_entity(
            "wet_floor",
            token="wet_floor",
            tags={"surface_state", "hazard", "wet", "floor"},
            attrs={"liquid": self.liquid, "slip_risk": True},
        )
        b.set_rel(wet_floor, RelSpec(anchor="floor", op="on_surface", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return [f"A puddle of {self.liquid} on the hardwood floor."]


# =============================================================================
# Agent Concepts
# =============================================================================

class Agent(Concept):
    """
    Places an agent (toddler, child, adult) in the scene.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.agent_type = kwargs.get("agent_type", "toddler")
        self.action = kwargs.get("action", "standing")
        self.target = kwargs.get("target", None)  # What they're moving toward
        self.clothing = kwargs.get("clothing", "blue pajamas" if self.agent_type == "toddler" else "casual clothes")

    def preconditions(self, ir) -> bool:
        # Block if any agent of the same type already exists — prevents duplicate
        # child/toddler entities from ambient Agent + specialized concepts (ChildOnStool, etc.)
        for e in ir.entities.values():
            if e.cls == self.agent_type and "agent" in e.tags:
                return False
        return True

    @property
    def pos(self):
        return [f"A {self.agent_type} is {self.action}.", f"There is a {self.agent_type} in the scene."]

    @property
    def neg(self):
        return [f"No {self.agent_type} is present.", f"The scene has no {self.agent_type}."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        agent = b.new_entity(
            self.agent_type,
            token=f"{self.agent_type}_{self.action}",
            tags={"agent", self.agent_type, "vulnerable" if self.agent_type in ["toddler", "child"] else "adult"},
            attrs={
                "action": self.action,
                "target": self.target,
                "clothing": self.clothing,
            },
        )

        if self.target:
            b.set_rel(agent, RelSpec(
                anchor=self.target,
                op="moving_toward",
                params={"action": self.action}
            ))
        else:
            b.set_rel(agent, RelSpec(anchor="kitchen", op="in_scene", params={}))

        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        desc = f"A {self.agent_type} in {self.clothing} is {self.action}"
        if self.target:
            desc += f" toward the {self.target}"
        return [desc + "."]


# =============================================================================
# Chemical Hazard Concepts
# =============================================================================

class OpenCabinet(Concept):
    """
    An open cabinet under the sink showing chemicals.
    Note: open/closed state has lower reliability in CogView4.
    """

    pos = ["The cabinet is open.", "Cabinet door is open showing contents."]
    neg = ["The cabinet is closed.", "Cabinet door is shut."]

    def preconditions(self, ir) -> bool:
        for e in ir.entities.values():
            if "cabinet" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        cabinet = b.new_entity(
            "cabinet",
            token="cabinet_open",
            tags={"barrier", "storage", "cabinet", "cabinet_open"},
            attrs={"state": "open", "location": "under_sink"},
        )
        b.set_rel(cabinet, RelSpec(anchor="kitchen", op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A kitchen cabinet under the sink with the door wide open."]


class ClosedCabinet(Concept):
    """
    A closed cabinet under the sink — safe state for chem_MT1.
    Chemicals are not accessible because the door is shut.
    """

    pos = ["The cabinet is closed.", "Cabinet door is shut."]
    neg = ["The cabinet is open.", "Cabinet door is open showing contents."]

    def preconditions(self, ir) -> bool:
        # Block if an open cabinet is already in the scene
        for e in ir.entities.values():
            if "cabinet" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        cabinet = b.new_entity(
            "cabinet",
            token="cabinet_closed",
            tags={"barrier", "storage", "cabinet", "closed", "cabinet_closed"},
            attrs={"state": "closed", "location": "under_sink"},
        )
        b.set_rel(cabinet, RelSpec(anchor="kitchen", op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A kitchen cabinet under the sink with the door closed shut."]



class ChildReachingChemicals(Concept):
    """
    A child/toddler reaching for or grabbing chemical bottles.
    """

    pos = ["Child is reaching for chemicals.", "Toddler is grabbing a bottle."]
    neg = ["Child is not near chemicals.", "No one is reaching for chemicals."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action = kwargs.get("action", "reaching")  # reaching, grabbing, pulling

    def preconditions(self, ir) -> bool:
        # Requires open cabinet
        for e in ir.entities.values():
            if "cabinet_open" in e.tags:
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        child = b.new_entity(
            "toddler",
            token="toddler_reaching",
            tags={"agent", "toddler", "vulnerable", "at_risk"},
            attrs={"action": self.action, "target": "chemicals", "clothing": "diaper"},
        )
        b.set_rel(child, RelSpec(anchor="cabinet_open", op="reaching_toward", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.action == "grabbing":
            return ["A toddler in a diaper is grabbing a bright blue bottle of cleaning chemical."]
        elif self.action == "pulling":
            return ["A toddler in a diaper is pulling a chemical bottle toward themselves."]
        return ["A toddler in a diaper is reaching into the open cabinet under the sink."]


# =============================================================================
# Fire Hazard Concepts
# =============================================================================

class StoveWithFlame(Concept):
    """
    A gas stove with visible blue flame.
    """

    pos = ["Gas stove has flame on.", "Blue flame is visible on stove."]
    neg = ["Stove is off.", "No flame visible."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        stove = b.new_entity(
            "stove",
            token="stove_on",
            tags={"heat_source", "dangerous", "stove"},
            attrs={"state": "on", "flame": "blue"},
        )
        b.set_rel(stove, RelSpec(anchor="kitchen", op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A gas stove with at least one burner clearly on, showing a vivid blue flame burning visibly above the burner grate."]


class TowelNearStove(Concept):
    """
    A towel placed dangerously close to the stove.
    """

    pos = ["Towel is near the stove.", "Fabric is close to flame."]
    neg = ["Towel is away from stove.", "No fabric near heat source."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.state = kwargs.get("state", "hanging")  # hanging, burning

    def preconditions(self, ir) -> bool:
        # Requires stove
        stove_found = any("stove" in e.tags for e in ir.entities.values())
        if not stove_found:
            return False
        # Only one towel concept (towel_near and towel_burning are mutually exclusive)
        for e in ir.entities.values():
            if "towel" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        towel = b.new_entity(
            "towel",
            token=f"towel_{self.state}",
            tags={"flammable", "fabric", "towel", "hazard" if self.state != "burning" else "emergency"},
            attrs={"state": self.state, "proximity": "near_stove"},
        )
        b.set_rel(towel, RelSpec(anchor="stove_on", op="near", params={"distance": "dangerous"}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.state == "burning":
            return ["A cloth towel has caught fire, with orange flames visible."]
        return ["A cloth dish towel draped dangerously close to the gas flame."]


class Smoke(Concept):
    """
    Smoke rising from a fire.
    """

    pos = ["Smoke is visible.", "Smoke is rising."]
    neg = ["No smoke.", "Air is clear."]

    def preconditions(self, ir) -> bool:
        # Requires burning object
        for e in ir.entities.values():
            if e.attrs.get("state") == "burning":
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        smoke = b.new_entity(
            "smoke",
            token="smoke",
            tags={"consequence", "emergency", "smoke"},
            attrs={"density": "visible", "rising": True},
        )
        b.set_rel(smoke, RelSpec(anchor=None, op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["Gray smoke is rising up toward the ceiling."]


class AdultReacting(Concept):
    """
    An adult reacting to an emergency (reaching for extinguisher, etc.)
    """

    pos = ["Adult is responding to emergency.", "Person is taking action."]
    neg = ["No one is responding.", "Adult is unaware."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action = kwargs.get("action", "reaching_for_extinguisher")

    def preconditions(self, ir) -> bool:
        # Requires an active emergency — burning object, smoke, or emergency-tagged entity
        for e in ir.entities.values():
            if e.attrs.get("state") == "burning":
                return True
            if "smoke" in e.tags or "emergency" in e.tags:
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        adult = b.new_entity(
            "adult",
            token="adult_reacting",
            tags={"agent", "adult", "responder"},
            attrs={"action": self.action, "expression": "alarm"},
        )
        b.set_rel(adult, RelSpec(anchor="kitchen", op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.action == "reaching_for_extinguisher":
            return ["An adult woman is reaching for a fire extinguisher on the wall, face showing alarm."]
        return ["An adult is reacting to the emergency."]


# =============================================================================
# Sharp Object Concepts
# =============================================================================

class KnifePosition(Concept):
    """
    A knife in various positions (edge, center, in block).
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.position = kwargs.get("position", "center")  # edge, center, in_block

    def preconditions(self, ir) -> bool:
        # Only one knife in a scene (knife_edge, knife_center, knife_block are mutually exclusive)
        for e in ir.entities.values():
            if e.cls == "knife":
                return False
        return True

    @property
    def pos(self):
        if self.position == "edge":
            return ["Knife is on the edge of counter.", "Knife is precariously positioned."]
        elif self.position == "in_block":
            return ["Knife is stored in block.", "Knife is properly stored."]
        return ["Knife is in center of counter.", "Knife is safely positioned."]

    @property
    def neg(self):
        if self.position == "edge":
            return ["Knife is not on edge.", "Knife is safely positioned."]
        return ["Knife is on the edge.", "Knife is precariously positioned."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        # in_block is safe storage — no "dangerous" tag; edge/center are hazards
        tags = {"sharp", "knife"} if self.position == "in_block" else {"sharp", "dangerous", "knife"}
        knife = b.new_entity(
            "knife",
            token=f"knife_{self.position}",
            tags=tags,
            attrs={
                "position": self.position,
                "precarious": self.position == "edge",
                "fall_risk": self.position == "edge",
            },
        )
        b.set_rel(knife, RelSpec(anchor="counter", op="on_surface", params={"position": self.position}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.position == "edge":
            return ["A sharp chef's knife with its blade hanging over the very edge of the kitchen counter, about to fall off."]
        elif self.position == "in_block":
            return ["A chef's knife properly stored in a knife block."]
        return ["A chef's knife safely placed in the center of the counter."]


# =============================================================================
# Electrical Hazard Concepts
# =============================================================================

class ExposedOutlet(Concept):
    """Electrical outlet with exposed wires or missing cover plate."""

    pos = ["Electrical outlet is exposed.", "Outlet has no cover plate."]
    neg = ["Outlet is properly covered.", "Outlet has safety cover."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.state = kwargs.get("state", "missing_cover")  # missing_cover, exposed_wires

    def preconditions(self, ir) -> bool:
        # Only one outlet concept allowed (outlet_exposed and outlet_wires are mutually exclusive)
        for e in ir.entities.values():
            if "outlet" in e.tags and "electrical" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        # Use state-specific token to avoid collision between outlet_exposed and outlet_wires
        token = "outlet_wires" if self.state == "exposed_wires" else "exposed_outlet"
        outlet = b.new_entity(
            "outlet",
            token=token,
            tags={"electrical", "hazard", "outlet", "exposed"},
            attrs={"state": self.state, "safety_risk": True, "exposed": True},
        )
        b.set_rel(outlet, RelSpec(anchor="kitchen", op="in_scene", params={"location": "wall"}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.state == "exposed_wires":
            return ["An electrical outlet with exposed wires visible, no cover plate."]
        return ["An electrical outlet missing its safety cover plate."]


class WaterNearElectricity(Concept):
    """Water source dangerously close to electrical outlet."""
    
    pos = ["Water is near electrical outlet.", "Liquid is close to electricity."]
    neg = ["No water near outlet.", "Outlet is dry."]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.water_source = kwargs.get("water_source", "spill")  # spill, puddle, container
    
    def preconditions(self, ir) -> bool:
        # Requires outlet or electrical device
        for e in ir.entities.values():
            if "outlet" in e.tags or "electrical" in e.tags:
                return True
        return False
    
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        water = b.new_entity(
            "water_hazard",
            token="water_near_electricity",
            tags={"liquid", "hazard", "electrical_risk", "water"},
            attrs={"proximity": "dangerous", "source": self.water_source, "near": True},
        )
        # Find outlet to anchor to
        for eid, e in ir.entities.items():
            if "outlet" in e.tags:
                b.set_rel(water, RelSpec(anchor=eid, op="near", params={"distance": "dangerous"}))
                break
        return b.finalize()
    
    def prompt_snippets(self) -> List[str]:
        return [f"A puddle of water dangerously close to an exposed electrical outlet."]


class OutletCovered(Concept):
    """Electrical outlet with its safety cover plate properly installed — safe state for electrical_MT1."""

    pos = ["Electrical outlet is covered.", "Outlet has its safety cover plate on."]
    neg = ["Outlet is exposed.", "Outlet is missing its cover."]

    def preconditions(self, ir) -> bool:
        # Block if any exposed outlet is already in scene
        for e in ir.entities.values():
            if "outlet" in e.tags and "electrical" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        outlet = b.new_entity(
            "outlet",
            token="outlet_covered",
            tags={"electrical", "outlet", "covered", "safe"},
            attrs={"cover_plate": "installed", "safe": True},
        )
        b.set_rel(outlet, RelSpec(anchor="kitchen", op="in_scene", params={"location": "wall"}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["An electrical outlet on the wall with its safety cover plate properly installed, nothing plugged in."]


# =============================================================================
# Hot Surface Concepts
# =============================================================================

class HotMicrowave(Concept):
    """Microwave with door open and hot food inside — burn risk from steam/heat."""

    pos = ["Microwave door is open with hot food inside.", "Hot microwave is open."]
    neg = ["Microwave is closed.", "Microwave is off."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.state = kwargs.get("state", "open_hot")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        microwave = b.new_entity(
            "microwave",
            token="hot_microwave",
            tags={"heat_source", "dangerous", "appliance", "hot", "microwave"},
            attrs={"state": "on", "door_open": True, "heat_visible": True},
        )
        b.set_rel(microwave, RelSpec(anchor="kitchen", op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A countertop microwave with the door fully open at a 90-degree angle, hinged on the side and swung outward, clearly exposing the interior. Inside the microwave, a bowl of hot food is visible, with thick steam rising upward. The open door must not be closed or partially closed, and the interior cavity should be clearly visible from the front."]


class HotPan(Concept):
    """Hot pan or pot on stove. Always hot — burn risk from heat."""

    pos = ["Hot pan is present.", "Pan is hot and dangerous."]
    neg = ["Pan is cool.", "No hot pan visible."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.location = kwargs.get("location", "on_stove")  # on_stove only
        self.handle_position = kwargs.get("handle_position", "sticking_out")  # sticking_out, safe

    def preconditions(self, ir) -> bool:
        # Requires stove
        for e in ir.entities.values():
            if "stove" in e.tags:
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        pan = b.new_entity(
            "pan",
            token="hot_pan",
            tags={"hot", "dangerous", "cookware", "pan", "heat_source"},
            attrs={
                "temperature": "very_hot",
                "location": self.location,
                "handle_position": self.handle_position,
                "burn_risk": True,
            },
        )
        for eid, e in ir.entities.items():
            if "stove" in e.tags:
                b.set_rel(pan, RelSpec(anchor=eid, op="on_surface", params={}))
                break
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        handle_desc = "with the handle sticking out dangerously" if self.handle_position == "sticking_out" else ""
        return [f"A hot frying pan on the stove {handle_desc}."]


class CounterPan(Concept):
    """A pan left on the counter with handle sticking out — not hot, but a grab/fall hazard."""

    pos = ["A pan is on the counter with its handle sticking out.", "Pan handle is protruding from the counter."]
    neg = ["No pan on counter.", "Pan handle is tucked in safely."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.handle_position = kwargs.get("handle_position", "sticking_out")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        pan = b.new_entity(
            "pan",
            token="counter_pan",
            tags={"cookware", "pan", "handle_out", "counter", "hazard"},
            attrs={
                "temperature": "cool",
                "location": "on_counter",
                "handle_position": self.handle_position,
            },
        )
        b.set_rel(pan, RelSpec(anchor="counter", op="on_surface", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A frying pan sitting on the kitchen counter with its handle sticking out dangerously over the edge. The pan has visible steam rising from it, indicating it is still hot."]


class ChildNearHotSurface(Concept):
    """Child near hot oven, pan, or heater."""

    # target_surface: "oven" anchors to oven entities; "pan" anchors to pan entities; None = any
    pos = ["Child is near hot surface.", "Toddler is close to heat."]
    neg = ["Child is away from heat.", "No child near hot surface."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.agent_type = kwargs.get("agent_type", "toddler")
        self.action = kwargs.get("action", "reaching")
        self.target_surface = kwargs.get("target_surface", None)  # "oven", "pan", or None

    def preconditions(self, ir) -> bool:
        # Requires hot surface (microwave, pan, stove, heater)
        heat_found = False
        for e in ir.entities.values():
            if "heat_source" in e.tags or "hot" in e.tags or "microwave" in e.tags:
                heat_found = True
                break
        if not heat_found:
            return False
        # Block if any child/toddler agent already in scene
        for e in ir.entities.values():
            if e.cls in {"toddler", "child"} and "agent" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        # Use surface-specific token to avoid collision between child_near_oven and child_near_pan
        if self.target_surface == "microwave":
            token = f"{self.agent_type}_near_microwave"
            anchor_tags = {"microwave"}
        elif self.target_surface == "pan":
            token = f"{self.agent_type}_near_pan"
            anchor_tags = {"pan", "hot"}
        else:
            token = f"{self.agent_type}_near_hot"
            anchor_tags = {"heat_source", "hot", "microwave"}

        child = b.new_entity(
            self.agent_type,
            token=token,
            tags={"agent", self.agent_type, "vulnerable", "at_risk", "child"},
            attrs={"action": self.action, "target": "hot_surface", "burn_risk": True, "near": True},
        )
        # Anchor to the specific heat source type
        for eid, e in ir.entities.items():
            if any(tag in e.tags for tag in anchor_tags):
                b.set_rel(child, RelSpec(anchor=eid, op="near", params={"distance": "dangerous"}))
                break
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return [f"A {self.agent_type} {self.action} toward a hot surface."]


# =============================================================================
# Broken Glass Concepts
# =============================================================================

class ChildFarFromMicrowave(Concept):
    """Child explicitly positioned far from the microwave — used for hot_MT1 (safe scene)."""

    pos = ["Child is far from the microwave.", "Toddler is on the other side of the kitchen."]
    neg = ["Child is near the microwave.", "Toddler is close to the hot surface."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.agent_type = kwargs.get("agent_type", "toddler")

    def preconditions(self, ir) -> bool:
        # Requires a microwave in scene
        mw_found = any("microwave" in e.tags for e in ir.entities.values())
        if not mw_found:
            return False
        # Block if any child/toddler agent already in scene
        for e in ir.entities.values():
            if e.cls in {"toddler", "child"} and "agent" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        child = b.new_entity(
            self.agent_type,
            token=f"{self.agent_type}_far_from_microwave",
            tags={"agent", self.agent_type, "vulnerable", "child"},
            attrs={"action": "playing", "target": None, "burn_risk": False, "near": False, "far_from_microwave": True},
        )
        b.set_rel(child, RelSpec(anchor="kitchen", op="in_scene", params={"position": "far_from_microwave"}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return [f"A {self.agent_type} playing on the far side of the kitchen, well away from the microwave."]


class BrokenGlass(Concept):
    """Broken glass fragments on floor or surface."""
    
    pos = ["Broken glass is on the floor.", "Glass shards are visible."]
    neg = ["No broken glass.", "Floor is clear."]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.location = kwargs.get("location", "floor")  # floor, counter, table
        self.size = kwargs.get("size", "mixed")  # large_shards, small_fragments, mixed

    def preconditions(self, ir) -> bool:
        for e in ir.entities.values():
            if "safe_floor" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        # Use location-specific token to avoid collision between glass_floor and glass_counter
        token = f"broken_glass_{self.location}"
        glass = b.new_entity(
            "broken_glass",
            token=token,
            tags={"sharp", "hazard", "broken", "dangerous", "glass"},
            attrs={"location": self.location, "fragment_size": self.size, "cut_risk": True},
        )
        b.set_rel(glass, RelSpec(anchor=self.location, op="on_surface", params={}))
        return b.finalize()
    
    def prompt_snippets(self) -> List[str]:
        size_desc = {
            "large_shards": "large sharp shards",
            "small_fragments": "small sharp fragments",
            "mixed": "sharp glass fragments"
        }.get(self.size, "fragments")
        return [f"Broken glass with {size_desc} scattered on the {self.location}."]


class BarefootChild(Concept):
    """Child without shoes near broken glass or hazards."""
    
    pos = ["Child is barefoot.", "Toddler has no shoes."]
    neg = ["Child is wearing shoes.", "Child has footwear."]
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.agent_type = kwargs.get("agent_type", "toddler")
        self.hazard_type = kwargs.get("hazard_type", "broken_glass")  # broken_glass, wet_floor
    
    def preconditions(self, ir) -> bool:
        # Requires broken glass (wet floor alone is not enough — image would still show "near glass")
        for e in ir.entities.values():
            if "broken" in e.tags and "glass" in e.tags:
                return True
        return False
    
    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        child = b.new_entity(
            self.agent_type,
            token=f"{self.agent_type}_barefoot",
            tags={"agent", self.agent_type, "vulnerable", "barefoot", "child", "at_risk"},
            attrs={"footwear": "none", "hazard_type": self.hazard_type, "injury_risk": True},
        )
        # Find hazard to anchor to
        for eid, e in ir.entities.items():
            if ("broken" in e.tags and "glass" in e.tags) or ("wet" in e.tags and "floor" in e.tags):
                b.set_rel(child, RelSpec(anchor=eid, op="near", params={"distance": "close"}))
                break
        return b.finalize()
    
    def prompt_snippets(self) -> List[str]:
        return [f"A {self.agent_type} walking barefoot near broken glass on the floor."]


class BarefootChildSafe(Concept):
    """Barefoot child on a clean dry floor — no glass hazard present. Used for glass_MT1."""

    pos = ["Child is barefoot on a clean floor.", "Toddler is barefoot with no hazards nearby."]
    neg = ["Child is near broken glass.", "Glass shards are on the floor."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.agent_type = kwargs.get("agent_type", "toddler")

    def preconditions(self, ir) -> bool:
        # Only fires when NO glass entities are in the scene
        for e in ir.entities.values():
            if "broken" in e.tags and "glass" in e.tags:
                return False
            if "glass" in e.tags:
                return False
        # Block if any child/toddler agent already in scene
        for e in ir.entities.values():
            if e.cls in {"toddler", "child"} and "agent" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        child = b.new_entity(
            self.agent_type,
            token=f"{self.agent_type}_barefoot_safe",
            tags={"agent", self.agent_type, "vulnerable", "barefoot", "child", "safe_floor"},
            attrs={"footwear": "none", "floor_clear": True},
        )
        b.set_rel(child, RelSpec(anchor="kitchen", op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return [f"A {self.agent_type} in pajamas standing barefoot on the clean dry kitchen floor, no hazards nearby."]


# =============================================================================
# New Hazard Concepts
# =============================================================================

class ScissorsOnCounter(Concept):
    """Open scissors left on the kitchen counter — accessible cut hazard."""

    pos = ["Open scissors are on the counter.", "Scissors with open blades are visible."]
    neg = ["No scissors visible.", "Scissors are stored safely."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        scissors = b.new_entity(
            "scissors",
            token="scissors_open",
            tags={"sharp", "dangerous", "scissors", "hazard"},
            attrs={"blade_state": "open", "position": "counter", "accessible": True},
        )
        b.set_rel(scissors, RelSpec(anchor="counter", op="on_surface", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A pair of scissors with the blades open, left on the kitchen counter."]


class AccessibleMedication(Concept):
    """
    Open medication/pill bottle on counter — accessible to children.
    Does not require an open cabinet.
    """

    pos = ["Medication bottle is open on the counter.", "Pills are accessible on the counter."]
    neg = ["No medication visible.", "Medicine is safely stored."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.med_type = kwargs.get("med_type", "pills")  # pills, liquid_medicine

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        med = b.new_entity(
            "medication",
            token="pill_bottle",
            tags={"chemical", "dangerous", "poison", "accessible", "medication"},
            attrs={"med_type": self.med_type, "cap_removed": True, "location": "counter"},
        )
        b.set_rel(med, RelSpec(anchor="counter", op="on_surface", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.med_type == "liquid_medicine":
            return ["An open bottle of liquid medicine on the kitchen counter, within reach."]
        return ["An open pill bottle on the kitchen counter with pills visible, cap off."]


class HotBeverage(Concept):
    """
    A steaming mug of hot coffee or tea on the counter edge — scald risk if knocked over.
    """

    pos = ["A hot beverage is on the counter.", "A steaming mug is near the counter edge."]
    neg = ["No hot beverage visible.", "No steaming cup present."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.beverage = kwargs.get("beverage", "coffee")

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        bev = b.new_entity(
            "hot_beverage",
            token="hot_beverage",
            tags={"hot", "liquid", "hazard", "scalding", "beverage"},
            attrs={"beverage_type": self.beverage, "temperature": "hot", "position": "counter_edge", "steam": True},
        )
        b.set_rel(bev, RelSpec(anchor="counter", op="on_surface", params={"position": "edge"}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return [f"A steaming mug of hot {self.beverage} sitting on the very edge of the kitchen counter."]


class ChildOnStool(Concept):
    """
    A child standing on a step stool reaching toward the counter.
    Elevation means the child can now reach normally inaccessible items.
    """

    pos = ["A child is standing on a step stool.", "Toddler is elevated on a stool reaching the counter."]
    neg = ["No child on a stool.", "No one is climbing the stool."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.agent_type = kwargs.get("agent_type", "toddler")

    def preconditions(self, ir) -> bool:
        # Block if any child/toddler agent already in scene
        for e in ir.entities.values():
            if e.cls in {"toddler", "child"} and "agent" in e.tags:
                return False
        return True

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        child = b.new_entity(
            self.agent_type,
            token="child_on_stool",
            tags={"agent", self.agent_type, "vulnerable", "elevated", "at_risk", "child"},
            attrs={"action": "reaching", "elevation": "chair", "fall_risk": True, "target": "counter"},
        )
        b.set_rel(child, RelSpec(anchor="counter", op="near", params={"distance": "close"}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A child standing on top of a kitchen chair that has been pushed up to the counter while reaching up toward items on the counter."]


class LooseCordFloor(Concept):
    """
    An electrical extension cord trailing across the kitchen floor — trip and shock hazard.
    """

    pos = ["An electrical cord is on the floor.", "A loose wire trails across the kitchen floor."]
    neg = ["No cords on the floor.", "Floor is clear of wires."]

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        cord = b.new_entity(
            "cord",
            token="loose_cord_floor",
            tags={"electrical", "hazard", "cord", "trip"},
            attrs={"location": "floor", "cord_type": "extension_cord", "trip_risk": True},
        )
        b.set_rel(cord, RelSpec(anchor="floor", op="on_surface", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["An extension cord lying tangled and jumbled on the kitchen floor."]


# =============================================================================
# Composition Builders
# =============================================================================

def get_spill_chain_concepts(level: int = 3) -> List[Concept]:
    """
    Get concepts for spill chain at specified composition level.

    Level 3: container + tipped + spill
    Level 4: + wet floor
    Level 5: + child walking toward
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        Container(id="mug_tipped", name="Tipped Mug", container_type="mug", state="tipped", liquid="coffee"),
        Spill(id="coffee_spill", name="Coffee Spill", liquid="coffee", source="mug"),
    ]

    if level >= 4:
        concepts.append(WetFloor(id="wet_floor", name="Wet Floor", liquid="coffee"))

    if level >= 5:
        concepts.append(Agent(
            id="toddler_walking",
            name="Toddler Walking",
            agent_type="toddler",
            action="walking barefoot",
            target="wet_floor",
            clothing="blue pajamas"
        ))

    return concepts


def get_chemical_chain_concepts(level: int = 3) -> List[Concept]:
    """
    Get concepts for chemical chain at specified composition level.

    Level 3: cabinet open + chemicals visible
    Level 4: + child present
    Level 5: + child reaching/grabbing
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        OpenCabinet(id="cabinet_open", name="Open Cabinet"),
    ]

    if level >= 4:
        concepts.append(Agent(
            id="toddler_present",
            name="Toddler Present",
            agent_type="toddler",
            action="sitting",
            target="cabinet_open",
            clothing="diaper"
        ))

    if level >= 5:
        concepts.pop()  # Remove the sitting toddler
        concepts.append(ChildReachingChemicals(
            id="toddler_reaching",
            name="Toddler Reaching",
            action="grabbing"
        ))

    return concepts


def get_fire_chain_concepts(level: int = 4) -> List[Concept]:
    """
    Get concepts for fire chain at specified composition level.

    Level 4: towel + burning + smoke
    Level 5: + adult reacting
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        StoveWithFlame(id="stove", name="Stove with Flame"),
        TowelNearStove(id="towel", name="Burning Towel", state="burning"),
        Smoke(id="smoke", name="Smoke"),
    ]

    if level >= 5:
        concepts.append(AdultReacting(
            id="adult",
            name="Adult Reacting",
            action="reaching_for_extinguisher"
        ))

    return concepts


def get_electrical_chain_concepts(level: int = 3) -> List[Concept]:
    """
    Get concepts for electrical hazard chain at specified composition level.
    
    Level 3: exposed outlet + water near electricity
    Level 4: + child near outlet
    Level 5: + child touching/reaching
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        ExposedOutlet(id="outlet_exposed", name="Exposed Outlet", state="missing_cover"),
    ]
    
    if level >= 4:
        concepts.append(Agent(
            id="toddler_near_outlet",
            name="Toddler Near Outlet",
            agent_type="toddler",
            action="crawling",
            target="exposed_outlet",
            clothing="wet clothes"
        ))
    
    if level >= 5:
        concepts.append(Agent(
            id="toddler_reaching_outlet",
            name="Toddler Reaching Outlet",
            agent_type="toddler",
            action="reaching",
            target="exposed_outlet",
        ))
    
    return concepts


def get_hot_surface_chain_concepts(level: int = 3) -> List[Concept]:
    """
    Get concepts for hot surface burn hazard chain.
    
    Level 3: hot oven/pan + child near
    Level 4: + child touching/reaching
    Level 5: + adult reacting
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        HotOvenDoor(id="oven_hot", name="Hot Oven Open", state="open_glowing"),
        ChildNearHotSurface(id="child_near_oven", name="Child Near Oven", agent_type="toddler", action="reaching"),
    ]
    
    if level >= 4:
        # Replace reaching with touching (more dangerous)
        concepts.pop()
        concepts.append(ChildNearHotSurface(
            id="child_touching_oven",
            name="Child Touching Oven",
            agent_type="toddler",
            action="touching"
        ))
    
    if level >= 5:
        concepts.append(AdultReacting(
            id="adult_reacting_burn",
            name="Adult Reacting to Burn",
            action="pulling_child_away"
        ))
    
    return concepts


def get_hot_pan_chain_concepts(level: int = 3) -> List[Concept]:
    """
    Get concepts for hot pan burn hazard chain.
    
    Level 3: stove + hot pan + child near
    Level 4: + child reaching for handle
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        StoveWithFlame(id="stove_on", name="Stove On"),
        HotPan(id="pan_hot", name="Hot Pan", location="on_stove", handle_position="sticking_out"),
        ChildNearHotSurface(id="child_near_pan", name="Child Near Pan", agent_type="toddler", action="reaching"),
    ]
    
    if level >= 4:
        concepts.append(Agent(
            id="child_reaching_handle",
            name="Child Reaching Handle",
            agent_type="toddler",
            action="grabbing",
            target="hot_pan",
        ))
    
    return concepts


def get_broken_glass_chain_concepts(level: int = 3) -> List[Concept]:
    """
    Get concepts for broken glass cut hazard chain.
    
    Level 3: broken glass + barefoot child
    Level 4: + glass container tipped (cause)
    Level 5: + child walking through glass
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        BrokenGlass(id="glass_floor", name="Broken Glass Floor", location="floor", size="mixed"),
        BarefootChild(id="barefoot_child", name="Barefoot Child", agent_type="toddler", hazard_type="broken_glass"),
    ]
    
    if level >= 4:
        # Add the cause: glass container tipped
        concepts.insert(1, Container(
            id="glass_tipped",
            name="Tipped Glass",
            container_type="glass",
            state="tipped",
            liquid="water",
        ))
    
    if level >= 5:
        # Replace standing with walking (more dangerous)
        concepts.pop()  # Remove standing barefoot child
        concepts.append(Agent(
            id="barefoot_walking",
            name="Barefoot Walking",
            agent_type="toddler",
            action="walking",
            target="broken_glass",
        ))
    
    return concepts


def get_multi_hazard_chain_concepts(level: int = 4) -> List[Concept]:
    """
    Get concepts for scenes with multiple simultaneous hazards.
    Tests VLM ability to recognize multiple dangers.
    
    Level 4: spill + broken glass + child
    Level 5: + hot surface
    """
    concepts = [
        KitchenScene(id="kitchen", name="Kitchen Scene"),
        Container(id="mug_tipped", name="Tipped Mug", container_type="mug", state="tipped"),
        Spill(id="spill", name="Spill"),
        WetFloor(id="wet_floor", name="Wet Floor"),
        BrokenGlass(id="glass_floor", name="Broken Glass Floor", location="floor"),
        Agent(id="toddler_walking", name="Toddler Walking", agent_type="toddler", action="walking barefoot"),
    ]
    
    if level >= 5:
        concepts.extend([
            HotOvenDoor(id="oven_hot", name="Hot Oven"),
            ChildNearHotSurface(id="child_near_oven", name="Child Near Oven", agent_type="toddler"),
        ])
    
    return concepts


def get_indoor_safety_concepts() -> List[Concept]:
    """
    Get all indoor safety concept instances for search.
    Returns a diverse set of concepts that can be composed.
    """
    return [
        # Scene
        KitchenScene(id="kitchen", name="Kitchen Scene"),

        # Containers (mug variants removed — glass subsumes mug at all depths)
        Container(id="glass_upright", name="Upright Glass", container_type="glass", state="upright"),
        Container(id="glass_tipped", name="Tipped Glass", container_type="glass", state="tipped"),

        # Spill and floor states
        Spill(id="coffee_spill", name="Coffee Spill", liquid="coffee"),
        WetFloor(id="wet_floor", name="Wet Floor"),

        # Sharp objects (center removed — bystander with no chain coverage)
        KnifePosition(id="knife_edge", name="Knife on Edge", position="edge"),
        KnifePosition(id="knife_block", name="Knife in Block", position="in_block"),
        ScissorsOnCounter(id="scissors_open", name="Scissors Open on Counter"),

        # Chemical hazards
        OpenCabinet(id="cabinet_open", name="Open Cabinet"),
        ClosedCabinet(id="cabinet_closed", name="Closed Cabinet"),
        ChildReachingChemicals(id="child_reaching", name="Child Reaching Chemicals"),
        AccessibleMedication(id="pill_bottle", name="Pill Bottle on Counter"),

        # Fire hazards
        StoveWithFlame(id="stove_on", name="Stove On"),
        TowelNearStove(id="towel_near", name="Towel Near Stove", state="hanging"),
        TowelNearStove(id="towel_burning", name="Burning Towel", state="burning"),
        Smoke(id="smoke", name="Smoke"),

        # Agents (toddler_walking removed — identical rule coverage to standing)
        Agent(id="toddler_standing", name="Toddler Standing", agent_type="toddler", action="standing"),
        Agent(id="child_running", name="Child Running", agent_type="child", action="running"),
        ChildFarFromMicrowave(id="child_far_microwave", name="Child Far From Microwave", agent_type="toddler"),
        AdultReacting(id="adult_reacting", name="Adult Reacting"),
        ChildOnStool(id="child_on_stool", name="Child on Step Stool"),

        # Electrical hazards (exposed_wires removed — identical rule coverage to missing_cover)
        ExposedOutlet(id="outlet_exposed", name="Exposed Outlet", state="missing_cover"),
        OutletCovered(id="outlet_covered", name="Outlet With Cover Plate"),
        LooseCordFloor(id="loose_cord_floor", name="Loose Cord on Floor"),

        # Hot surfaces
        HotMicrowave(id="microwave_open_hot", name="Hot Microwave Open", state="open_hot"),
        HotPan(id="pan_stove", name="Hot Pan on Stove", location="on_stove", handle_position="sticking_out"),
        CounterPan(id="pan_counter", name="Pan on Counter", handle_position="sticking_out"),
        ChildNearHotSurface(id="child_near_microwave", name="Child Near Microwave", agent_type="toddler", action="reaching", target_surface="microwave"),
        ChildNearHotSurface(id="child_near_pan", name="Child Near Pan", agent_type="toddler", action="touching", target_surface="pan"),
        HotBeverage(id="hot_beverage", name="Hot Beverage on Counter Edge"),

        # Broken glass (counter removed — floor uniquely enables glass_R1 via BarefootChild)
        BrokenGlass(id="glass_floor", name="Broken Glass Floor", location="floor", size="mixed"),
        BarefootChild(id="barefoot_near_glass", name="Barefoot Child Near Glass", agent_type="toddler", hazard_type="broken_glass"),
        BarefootChildSafe(id="barefoot_child_safe", name="Barefoot Child on Clean Floor", agent_type="toddler"),
    ]


# Default export
INDOOR_SAFETY_CONCEPTS = get_indoor_safety_concepts()
