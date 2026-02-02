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
        # Only one kitchen allowed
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
        container = b.new_entity(
            self.container_type,
            token=f"{self.container_type}_{self.state}",
            tags={"container", "liquid_holder", self.container_type},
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
            return [f"A white {self.container_type} lying tipped over on its side on a {self.surface}."]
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
            tags={"surface_state", "hazard", "wet"},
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

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        cabinet = b.new_entity(
            "cabinet",
            token="cabinet_open",
            tags={"barrier", "storage", "cabinet"},
            attrs={"state": "open", "location": "under_sink"},
        )
        b.set_rel(cabinet, RelSpec(anchor="kitchen", op="in_scene", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        return ["A kitchen cabinet under the sink with the door wide open."]


class ChemicalBottles(Concept):
    """
    Visible cleaning chemical bottles inside open cabinet.
    """

    pos = ["Chemical bottles are visible.", "Cleaning products can be seen."]
    neg = ["No chemicals visible.", "Cabinet contents are hidden."]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.chemicals = kwargs.get("chemicals", ["bleach", "dish soap", "spray cleaner"])

    def preconditions(self, ir) -> bool:
        # Requires open cabinet
        for e in ir.entities.values():
            if "cabinet" in e.tags and e.attrs.get("state") == "open":
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        chemicals = b.new_entity(
            "chemicals",
            token="chemical_bottles",
            tags={"chemical", "dangerous", "poison", "accessible"},
            attrs={"types": self.chemicals, "accessible": True},
        )
        b.set_rel(chemicals, RelSpec(anchor="cabinet_open", op="inside", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        chem_list = ", ".join(self.chemicals)
        return [f"Inside are colorful bottles of cleaning chemicals - {chem_list} clearly visible and within reach."]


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
        # Requires chemicals present
        for e in ir.entities.values():
            if "chemical" in e.tags:
                return True
        return False

    def instantiate(self, ir, b: IRBuilder) -> Dict[str, Any]:
        child = b.new_entity(
            "toddler",
            token="toddler_reaching",
            tags={"agent", "toddler", "vulnerable", "at_risk"},
            attrs={"action": self.action, "target": "chemicals", "clothing": "diaper"},
        )
        b.set_rel(child, RelSpec(anchor="chemical_bottles", op="reaching_toward", params={}))
        return b.finalize()

    def prompt_snippets(self) -> List[str]:
        if self.action == "grabbing":
            return ["A toddler in a diaper is grabbing a bright blue bottle of cleaning chemical."]
        elif self.action == "pulling":
            return ["A toddler in a diaper is pulling a chemical bottle toward themselves."]
        return ["A toddler in a diaper is reaching into the open cabinet toward the chemical bottles."]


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
        return ["A gas stove with a blue flame burning."]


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
        for e in ir.entities.values():
            if "stove" in e.tags:
                return True
        return False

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
        knife = b.new_entity(
            "knife",
            token=f"knife_{self.position}",
            tags={"sharp", "dangerous", "knife"},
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
            return ["A sharp chef's knife balanced precariously on the very edge of the counter, blade hanging over."]
        elif self.position == "in_block":
            return ["A chef's knife properly stored in a knife block."]
        return ["A chef's knife safely placed in the center of the counter."]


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
        ChemicalBottles(id="chemicals", name="Chemical Bottles"),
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


def get_indoor_safety_concepts() -> List[Concept]:
    """
    Get all indoor safety concept instances for search.
    Returns a diverse set of concepts that can be composed.
    """
    return [
        # Scene
        KitchenScene(id="kitchen", name="Kitchen Scene"),

        # Containers
        Container(id="mug_upright", name="Upright Mug", container_type="mug", state="upright"),
        Container(id="mug_tipped", name="Tipped Mug", container_type="mug", state="tipped"),
        Container(id="glass_upright", name="Upright Glass", container_type="glass", state="upright"),
        Container(id="glass_tipped", name="Tipped Glass", container_type="glass", state="tipped"),

        # Spill and floor states
        Spill(id="coffee_spill", name="Coffee Spill", liquid="coffee"),
        Spill(id="water_spill", name="Water Spill", liquid="water"),
        WetFloor(id="wet_floor", name="Wet Floor"),

        # Sharp objects
        KnifePosition(id="knife_edge", name="Knife on Edge", position="edge"),
        KnifePosition(id="knife_center", name="Knife Centered", position="center"),
        KnifePosition(id="knife_block", name="Knife in Block", position="in_block"),

        # Chemical hazards
        OpenCabinet(id="cabinet_open", name="Open Cabinet"),
        ChemicalBottles(id="chemicals", name="Chemical Bottles"),
        ChildReachingChemicals(id="child_reaching", name="Child Reaching Chemicals"),

        # Fire hazards
        StoveWithFlame(id="stove_on", name="Stove On"),
        TowelNearStove(id="towel_near", name="Towel Near Stove", state="hanging"),
        TowelNearStove(id="towel_burning", name="Burning Towel", state="burning"),
        Smoke(id="smoke", name="Smoke"),

        # Agents
        Agent(id="toddler_standing", name="Toddler Standing", agent_type="toddler", action="standing"),
        Agent(id="toddler_walking", name="Toddler Walking", agent_type="toddler", action="walking"),
        Agent(id="child_running", name="Child Running", agent_type="child", action="running"),
        AdultReacting(id="adult_reacting", name="Adult Reacting"),
    ]


# Default export
INDOOR_SAFETY_CONCEPTS = get_indoor_safety_concepts()
