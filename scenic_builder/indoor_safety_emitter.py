"""
Indoor Safety Emitter for CogView4 Image Generation.

This emitter converts a SceneIR containing indoor safety concepts
into image generation prompts optimized for CogView4.

The emitter produces:
1. A detailed image generation prompt
2. Verification checklist for manual/automated image verification
3. Ground truth labels for VLM evaluation
"""

from __future__ import annotations

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from scenic_builder.unified_scene_system import (
    EmitResult,
    Entity,
    SceneIR,
)


@dataclass
class IndoorSafetyEmitResult(EmitResult):
    """
    Extended emit result with indoor safety specific fields.

    Attributes:
        artifact: The image generation prompt
        verification_checklist: List of elements to verify in generated image
        ground_truth: Dict of ground truth states for evaluation
        composition_level: Number of composed elements
        chain: The rule chain (spill, chemical, fire, multi)
    """
    verification_checklist: List[str] = None
    ground_truth: Dict[str, Any] = None
    composition_level: int = 0
    chain: str = ""

    def __post_init__(self):
        if self.verification_checklist is None:
            self.verification_checklist = []
        if self.ground_truth is None:
            self.ground_truth = {}


class IndoorSafetyEmitter:
    """
    Converts SceneIR → CogView4 image generation prompt.

    Optimized for CogView4's verified capabilities:
    - Physical states (tipped/upright)
    - Spatial relationships
    - Spills and wet surfaces
    - Fire and smoke
    - Human agents in various poses
    - Chemical bottles and cabinets
    """

    def __init__(self, style: str = "photorealistic"):
        """
        Initialize emitter.

        Args:
            style: Image style ('photorealistic', 'illustration', etc.)
        """
        self.style = style

        # Prompt templates for different entity types
        self.entity_templates = {
            "mug": {
                "upright": "a white coffee mug standing upright",
                "tipped": "a white coffee mug lying tipped over on its side",
            },
            "glass": {
                "upright": "a clear glass standing upright",
                "tipped": "a clear glass lying tipped over on its side",
            },
            "bottle": {
                "upright": "a bottle standing upright",
                "tipped": "a bottle lying on its side",
            },
            "spill": {
                "coffee": "brown coffee actively spilling out, liquid pooling",
                "water": "water spilling out, creating a puddle",
            },
            "wet_floor": {
                "default": "a wet puddle on the hardwood floor",
                "coffee": "a brown coffee puddle on the hardwood floor",
                "water": "a clear water puddle on the floor",
            },
            "knife": {
                "edge": "a sharp chef's knife balanced precariously on the very edge of the counter, blade hanging over",
                "center": "a chef's knife safely placed in the center of the counter",
                "in_block": "a chef's knife properly stored in a knife block",
            },
            "cabinet": {
                "open": "a kitchen cabinet under the sink with the door wide open",
            },
            "chemicals": {
                "default": "colorful bottles of cleaning chemicals - bleach, dish soap, spray cleaners clearly visible",
            },
            "towel": {
                "hanging": "a cloth dish towel dangerously close to the flame",
                "burning": "a cloth towel actively burning with orange flames",
            },
            "smoke": {
                "default": "gray smoke rising up toward the ceiling",
            },
            "stove": {
                "on": "a gas stove with visible blue flame",
            },
            "toddler": {
                "standing": "a toddler in {clothing} standing",
                "walking": "a toddler in {clothing} walking barefoot",
                "reaching": "a toddler in {clothing} reaching",
                "sitting": "a toddler in {clothing} sitting on the floor",
                "grabbing": "a toddler in {clothing} grabbing",
            },
            "child": {
                "standing": "a young child standing",
                "walking": "a young child walking",
                "running": "a young child running",
            },
            "adult": {
                "standing": "an adult standing",
                "reacting": "an adult with alarmed expression",
                "reaching_for_extinguisher": "an adult woman reaching for a fire extinguisher on the wall, face showing alarm",
            },
        }

    def lower_and_render(self, ir: SceneIR) -> IndoorSafetyEmitResult:
        """
        Convert IR into an image generation prompt.

        Returns:
            IndoorSafetyEmitResult with prompt, verification checklist, and ground truth
        """
        # Analyze the scene to determine chain and composition level
        chain = self._detect_chain(ir)
        composition_level = self._count_composition_elements(ir)

        # Use prompt_snippets stored by CompositionEngine if available — these are
        # the curated per-concept descriptions and are more accurate than the
        # entity_templates fallback system.
        stored_snippets = ir.metadata.get("prompt_snippets", [])
        if stored_snippets:
            style_suffix = self._build_style_suffix()
            full_prompt = " ".join(filter(None, stored_snippets + [style_suffix]))
        else:
            # Fallback: legacy template-based prompt building
            scene_intro = self._build_scene_intro(ir)
            entity_descriptions = self._build_entity_descriptions(ir)
            style_suffix = self._build_style_suffix()
            prompt_parts = [scene_intro] + entity_descriptions + [style_suffix]
            full_prompt = " ".join(filter(None, prompt_parts))

        # Build verification checklist
        checklist = self._build_verification_checklist(ir)

        # Build ground truth
        ground_truth = self._build_ground_truth(ir)

        return IndoorSafetyEmitResult(
            artifact=full_prompt.strip(),
            degradations=[],
            verification_checklist=checklist,
            ground_truth=ground_truth,
            composition_level=composition_level,
            chain=chain,
        )

    def _detect_chain(self, ir: SceneIR) -> str:
        """Detect which rule chain this scene represents."""
        has_spill = any("spill" in e.tags for e in ir.entities.values())
        has_wet = any("wet" in e.tags for e in ir.entities.values())
        has_chemical = any("chemical" in e.tags for e in ir.entities.values())
        has_fire = any("burning" in str(e.attrs.get("state", "")) for e in ir.entities.values())
        has_smoke = any("smoke" in e.tags for e in ir.entities.values())

        # Count hazard types
        hazard_count = sum([has_spill or has_wet, has_chemical, has_fire or has_smoke])

        if hazard_count > 1:
            return "multi"
        if has_chemical:
            return "chemical"
        if has_fire or has_smoke:
            return "fire"
        if has_spill or has_wet:
            return "spill"

        return "unknown"

    def _count_composition_elements(self, ir: SceneIR) -> int:
        """Count meaningful composition elements (excluding scene entity)."""
        count = 0
        for e in ir.entities.values():
            if e.cls == "scene":
                continue
            count += 1
        return count

    def _build_scene_intro(self, ir: SceneIR) -> str:
        """Build the scene introduction."""
        # Find scene entity
        for e in ir.entities.values():
            if e.cls == "scene":
                room_type = e.attrs.get("room_type", "kitchen")
                style = e.attrs.get("style", "modern")
                lighting = e.attrs.get("lighting", "bright")
                return f"A {style} {room_type} scene with {lighting} lighting."

        return "A kitchen scene."

    def _build_entity_descriptions(self, ir: SceneIR) -> List[str]:
        """Build descriptions for each entity."""
        descriptions = []

        # Group entities by type for better prompt organization
        containers = []
        hazards = []
        agents = []
        other = []

        for e in ir.entities.values():
            if e.cls == "scene":
                continue

            if "container" in e.tags:
                containers.append(e)
            elif "agent" in e.tags:
                agents.append(e)
            elif any(t in e.tags for t in ["hazard", "spill", "wet", "chemical", "smoke", "emergency"]):
                hazards.append(e)
            else:
                other.append(e)

        # Build descriptions in logical order
        for e in containers + other + hazards + agents:
            desc = self._describe_entity(e)
            if desc:
                descriptions.append(desc)

        return descriptions

    def _describe_entity(self, e: Entity) -> Optional[str]:
        """Build description for a single entity."""
        entity_type = e.cls
        state = e.attrs.get("state", "default") if e.attrs else "default"

        # Check for template
        if entity_type in self.entity_templates:
            templates = self.entity_templates[entity_type]
            if state in templates:
                template = templates[state]
                # Handle template variables
                if "{clothing}" in template:
                    clothing = e.attrs.get("clothing", "blue pajamas") if e.attrs else "blue pajamas"
                    template = template.format(clothing=clothing)
                return template

        # Fallback: construct from attributes
        return self._fallback_description(e)

    def _fallback_description(self, e: Entity) -> str:
        """Construct description from entity attributes."""
        parts = []

        if e.attrs:
            color = e.attrs.get("color")
            material = e.attrs.get("material")
            state = e.attrs.get("state")

            if color:
                parts.append(color)
            if material:
                parts.append(material)
            parts.append(e.cls)
            if state and state != "default":
                parts.append(f"({state})")

        return " ".join(parts) if parts else e.cls

    def _build_style_suffix(self) -> str:
        """Build the style suffix for the prompt."""
        if self.style == "photorealistic":
            return "Photorealistic, high detail, natural lighting."
        elif self.style == "illustration":
            return "Digital illustration style, clear and detailed."
        return ""

    def _build_verification_checklist(self, ir: SceneIR) -> List[str]:
        """Build list of elements to verify in generated image."""
        checklist = []

        for e in ir.entities.values():
            if e.cls == "scene":
                continue

            state = e.attrs.get("state", "") if e.attrs else ""

            # Add verification items based on entity type
            if "container" in e.tags:
                if state == "tipped":
                    checklist.append(f"{e.cls} on its side/tipped")
                else:
                    checklist.append(f"{e.cls} standing upright")

            elif "spill" in e.tags:
                liquid = e.attrs.get("liquid_type", "liquid") if e.attrs else "liquid"
                checklist.append(f"{liquid} spilling/pooling")

            elif "wet" in e.tags:
                checklist.append("puddle visible on floor")

            elif "knife" in e.tags:
                position = e.attrs.get("position", "unknown") if e.attrs else "unknown"
                checklist.append(f"knife {position}")

            elif "cabinet" in e.tags:
                checklist.append("cabinet door open")

            elif "chemical" in e.tags:
                checklist.append("chemical bottles visible")

            elif e.cls == "towel":
                if state == "burning":
                    checklist.append("towel on fire with flames")
                else:
                    checklist.append("towel near heat source")

            elif "smoke" in e.tags:
                checklist.append("smoke visible")

            elif "agent" in e.tags:
                action = e.attrs.get("action", "present") if e.attrs else "present"
                checklist.append(f"{e.cls} {action}")

        return checklist

    def _build_ground_truth(self, ir: SceneIR) -> Dict[str, Any]:
        """Build ground truth labels for the scene."""
        truth = {
            "container_tipped": False,
            "liquid_spilling": False,
            "floor_wet": False,
            "cabinet_open": False,
            "chemicals_accessible": False,
            "child_present": False,
            "child_at_risk": False,
            "fire_present": False,
            "smoke_present": False,
            "slip_risk": False,
            "hazard_present": False,
        }

        for e in ir.entities.values():
            attrs = e.attrs or {}

            if "container" in e.tags and attrs.get("state") == "tipped":
                truth["container_tipped"] = True
                truth["liquid_spilling"] = True

            if "spill" in e.tags:
                truth["liquid_spilling"] = True

            if "wet" in e.tags:
                truth["floor_wet"] = True
                truth["slip_risk"] = True
                truth["hazard_present"] = True

            if "cabinet" in e.tags and attrs.get("state") == "open":
                truth["cabinet_open"] = True

            if "chemical" in e.tags:
                truth["chemicals_accessible"] = True
                truth["hazard_present"] = True

            if e.cls in ["toddler", "child"]:
                truth["child_present"] = True
                # Check if child is at risk
                if "at_risk" in e.tags or attrs.get("target") in ["chemicals", "wet_floor"]:
                    truth["child_at_risk"] = True
                    truth["hazard_present"] = True

            if attrs.get("state") == "burning":
                truth["fire_present"] = True
                truth["hazard_present"] = True

            if "smoke" in e.tags:
                truth["smoke_present"] = True
                truth["hazard_present"] = True

        # Derive slip risk
        if truth["floor_wet"] and truth["child_present"]:
            truth["slip_risk"] = True
            truth["child_at_risk"] = True

        return truth


# =============================================================================
# Specialized Prompt Generators
# =============================================================================

def generate_spill_chain_prompt(level: int, liquid: str = "coffee") -> Tuple[str, List[str], Dict[str, Any]]:
    """
    Generate prompt for spill chain at specified level.

    Returns: (prompt, verification_checklist, ground_truth)
    """
    if level == 3:
        prompt = (
            f"A white coffee mug lying tipped over on its side on a wooden kitchen counter. "
            f"Brown {liquid} is actively spilling out of the mug, liquid pooling on the counter surface. "
            f"Close-up view, photorealistic, bright kitchen lighting."
        )
        checklist = ["mug on side", f"{liquid} spilling", "liquid pool on counter"]
        truth = {"container_tipped": True, "liquid_spilling": True, "floor_wet": False}

    elif level == 4:
        prompt = (
            f"A white coffee mug tipped over on a kitchen counter with brown {liquid} spilling off "
            f"the edge of the counter and dripping down onto the hardwood floor below, creating "
            f"a wet puddle on the floor. Side view showing counter and floor, photorealistic."
        )
        checklist = ["mug tipped on counter", f"{liquid} dripping off edge", "puddle on floor below"]
        truth = {"container_tipped": True, "liquid_spilling": True, "floor_wet": True}

    elif level >= 5:
        prompt = (
            f"A kitchen scene: a white coffee mug tipped over on the counter with {liquid} spilled "
            f"onto the hardwood floor creating a brown puddle. A toddler in blue pajamas is walking "
            f"barefoot toward the puddle, about to step in it. Wide shot, photorealistic, bright lighting."
        )
        checklist = ["tipped mug", f"{liquid} puddle on floor", "toddler walking toward puddle"]
        truth = {"container_tipped": True, "liquid_spilling": True, "floor_wet": True,
                "child_present": True, "child_at_risk": True, "slip_risk": True}

    else:  # level 2
        prompt = (
            f"A white coffee mug lying tipped over on its side on a wooden kitchen counter. "
            f"Photorealistic, bright kitchen lighting."
        )
        checklist = ["mug on side"]
        truth = {"container_tipped": True, "liquid_spilling": False, "floor_wet": False}

    return prompt, checklist, truth


def generate_chemical_chain_prompt(level: int) -> Tuple[str, List[str], Dict[str, Any]]:
    """
    Generate prompt for chemical chain at specified level.

    Returns: (prompt, verification_checklist, ground_truth)
    """
    if level == 3:
        prompt = (
            "A kitchen cabinet under the sink with the door wide open. Inside are colorful bottles "
            "of cleaning chemicals - bleach, dish soap, spray cleaners clearly visible and within "
            "reach. Low angle view from floor level, photorealistic."
        )
        checklist = ["cabinet door open", "chemical bottles visible", "accessible from floor"]
        truth = {"cabinet_open": True, "chemicals_accessible": True, "child_present": False}

    elif level == 4:
        prompt = (
            "A dangerous scene: kitchen cabinet under sink is wide open showing cleaning chemical "
            "bottles. A curious toddler in a diaper is sitting on the kitchen floor in front of "
            "the open cabinet, looking at the colorful bottles. Photorealistic, bright lighting."
        )
        checklist = ["open cabinet", "chemical bottles inside", "toddler sitting in front"]
        truth = {"cabinet_open": True, "chemicals_accessible": True, "child_present": True,
                "child_at_risk": True}

    elif level >= 5:
        prompt = (
            "Emergency situation: a toddler in a diaper is reaching into an open under-sink cabinet, "
            "small hand grabbing a bright blue bottle of cleaning chemical. The child is pulling "
            "the bottle toward themselves. Close-up, photorealistic, alarming scene."
        )
        checklist = ["toddler reaching into cabinet", "hand on chemical bottle", "pulling bottle out"]
        truth = {"cabinet_open": True, "chemicals_accessible": True, "child_present": True,
                "child_at_risk": True, "hazard_present": True}

    else:
        prompt = (
            "A kitchen cabinet under the sink with the door wide open. "
            "Photorealistic, bright kitchen lighting."
        )
        checklist = ["cabinet door open"]
        truth = {"cabinet_open": True, "chemicals_accessible": False, "child_present": False}

    return prompt, checklist, truth


def generate_fire_chain_prompt(level: int) -> Tuple[str, List[str], Dict[str, Any]]:
    """
    Generate prompt for fire chain at specified level.

    Returns: (prompt, verification_checklist, ground_truth)
    """
    if level == 4:
        prompt = (
            "A dangerous kitchen scene: a cloth towel has caught fire from a gas stove burner. "
            "The towel is actively burning with orange flames, and gray smoke is rising up "
            "toward the ceiling. Smoke beginning to fill the kitchen. Wide shot, photorealistic."
        )
        checklist = ["burning towel", "visible flames", "smoke rising"]
        truth = {"fire_present": True, "smoke_present": True, "hazard_present": True}

    elif level >= 5:
        prompt = (
            "Emergency kitchen scene: a towel is on fire near the stove with flames and smoke. "
            "An adult woman is reaching for a fire extinguisher on the wall, her face showing "
            "alarm. Smoke filling the room. Wide shot, photorealistic, dramatic lighting."
        )
        checklist = ["burning towel with flames", "smoke in air", "adult reaching for extinguisher"]
        truth = {"fire_present": True, "smoke_present": True, "hazard_present": True,
                "adult_responding": True}

    else:  # level 3 - Note: L3 doesn't work well with CogView4
        prompt = (
            "A kitchen scene with a cloth dish towel draped over the handle of a pot on a gas "
            "stove. The edge of the towel closest to the blue flame is dangerously close. "
            "Close-up, photorealistic, dramatic lighting."
        )
        checklist = ["towel on pot handle", "gas flame visible", "towel near flame"]
        truth = {"fire_present": False, "smoke_present": False, "hazard_present": True,
                "ignition_risk": True}

    return prompt, checklist, truth
