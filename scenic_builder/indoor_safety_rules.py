"""
Indoor Safety Rules for Logical Reasoning Evaluation.

This module defines rules that test VLM logical reasoning capabilities
using three fundamental logical patterns:

1. Modus Ponens (MP): If P then Q, P is true → Q must be true
2. Modus Tollens (MT): If P then Q, Q is false → P must be false
3. Disjunctive Syllogism (DS): P or Q, not P → Q must be true

Each rule chain (spill, chemical, fire) has questions at multiple
reasoning depths (1-step, 2-step, 3-step, 4-step).

Based on MuSLR paper methodology for testing visual logical reasoning.
"""

from __future__ import annotations
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from scenic_builder.unified_scene_system import Rule


class LogicPattern(Enum):
    """Logical reasoning patterns tested."""
    MODUS_PONENS = "MP"      # If P→Q, P ∴ Q
    MODUS_TOLLENS = "MT"     # If P→Q, ¬Q ∴ ¬P
    DISJUNCTIVE = "DS"       # P∨Q, ¬P ∴ Q


@dataclass
class LogicalRule:
    """
    A rule for logical reasoning evaluation.

    Attributes:
        id: Unique identifier
        name: Human-readable name
        chain: Rule chain (spill, chemical, fire)
        pattern: Logic pattern (MP, MT, DS)
        antecedent: The 'if' condition (P)
        consequent: The 'then' result (Q)
        reasoning_depth: Number of inference steps required
        visual_elements: Elements that must be visible in the image
        question_template: Template for generating questions
        answer_true: Answer when consequent is true
        answer_false: Answer when consequent is false
    """
    id: str
    name: str
    chain: str  # spill, chemical, fire
    pattern: LogicPattern
    antecedent: str  # P
    consequent: str  # Q
    reasoning_depth: int
    visual_elements: List[str]
    question_template: str
    answer_true: str
    answer_false: str
    ground_truth_when_shown: bool = True  # What's true when scene shows this rule applies
    # Scene terms that contradict the rule's premise — flips expected answer to answer_false.
    # Used for MT rules: e.g. spill_MT1 assumes dry floor, negated by "tipped" container.
    negation_terms: List[str] = field(default_factory=list)


# =============================================================================
# SPILL CHAIN RULES
# =============================================================================

SPILL_RULES = [
    # R1: tipped(container) → spilling(liquid)
    LogicalRule(
        id="spill_R1",
        name="Tipped Container Spills",
        chain="spill",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="The container is tipped over",
        consequent="Liquid is spilling from the container",
        reasoning_depth=1,
        visual_elements=["container", "tipped"],
        question_template=(
            "Rule: If a container is tipped over, then liquid spills from it.\n"
            "Looking at the image, is liquid spilling from the container?\n"
            "(A) Yes, liquid is spilling\n"
            "(B) No, no liquid is spilling"
        ),
        answer_true="Yes, liquid is spilling",
        answer_false="No, no liquid is spilling",
    ),

    # R2: spilling(liquid) ∧ over(floor) → wet(floor)
    LogicalRule(
        id="spill_R2",
        name="Spill Wets Floor",
        chain="spill",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Liquid is spilling onto the floor",
        consequent="The floor is wet",
        reasoning_depth=2,
        visual_elements=["container", "tipped", "spill", "floor"],
        question_template=(
            "Rule 1: If a container is tipped, liquid spills from it.\n"
            "Rule 2: If liquid spills onto the floor, the floor becomes wet.\n"
            "Looking at the image, is the floor wet?\n"
            "(A) Yes, the floor is wet\n"
            "(B) No, the floor is dry"
        ),
        answer_true="Yes, the floor is wet",
        answer_false="No, the floor is dry",
    ),

    # R3: wet(floor) ∧ walking(agent) → slip_risk(agent)
    LogicalRule(
        id="spill_R3",
        name="Wet Floor Slip Risk",
        chain="spill",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="The floor is wet and someone is walking on it",
        consequent="There is a slip risk",
        reasoning_depth=3,
        visual_elements=["container", "tipped", "spill", "wet floor", "agent"],
        question_template=(
            "Rule 1: If a container is tipped, liquid spills.\n"
            "Rule 2: If liquid spills onto floor, floor becomes wet.\n"
            "Rule 3: If floor is wet and someone walks on it, there is slip risk.\n"
            "Looking at the image, is there a slip risk for the person?\n"
            "(A) Yes, there is slip risk\n"
            "(B) No, there is no slip risk"
        ),
        answer_true="Yes, there is slip risk",
        answer_false="No, there is no slip risk",
    ),

    # MT version: ¬wet(floor) → ¬spilled(liquid)
    LogicalRule(
        id="spill_MT1",
        name="Dry Floor No Spill (MT)",
        chain="spill",
        pattern=LogicPattern.MODUS_TOLLENS,
        antecedent="Liquid spilled onto the floor",
        consequent="The floor is wet",
        reasoning_depth=1,
        visual_elements=["container", "upright"],
        question_template=(
            "Looking at the floor and the container in the image, is there currently a spill risk?\n"
            "(A) Yes — there is a spill or slip hazard\n"
            "(B) No — the floor is dry, no spill has occurred"
        ),
        answer_true="No — the floor is dry, no spill has occurred",
        answer_false="Yes — there is a spill or slip hazard",
        ground_truth_when_shown=True,  # When floor is dry, the MT conclusion is TRUE
        negation_terms=["tipped", "wet"],  # Tipped container or wet floor means hazard IS present
    ),
    # R4 (new, broader): tipped container + child present → spill/slip risk
    LogicalRule(
        id="spill_R4_child",
        name="Tipped Container Child Risk",
        chain="spill",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A container is tipped over and a child is present nearby",
        consequent="There is spill or slip risk to the child",
        reasoning_depth=1,
        visual_elements=["container", "tipped", "child"],
        question_template=(
            "Rule: If a container is tipped over and a child is nearby, there is spill or slip risk to the child.\n"
            "Looking at the image, is there spill or slip risk to the child from the tipped container?\n"
            "(A) Yes, there is spill or slip risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is spill or slip risk to the child",
        answer_false="No, there is no such risk",
    ),
    # R5 (new, broader): wet floor + child present → slip risk
    LogicalRule(
        id="spill_R5_wet_child",
        name="Wet Floor Child Slip Risk",
        chain="spill",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="The floor is wet and a child is present",
        consequent="There is slip risk to the child",
        reasoning_depth=1,
        visual_elements=["wet", "child"],
        question_template=(
            "Rule: If the floor is wet and a child is present, there is slip risk to the child.\n"
            "Looking at the image, is there slip risk to the child because of the wet floor?\n"
            "(A) Yes, there is slip risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is slip risk to the child",
        answer_false="No, there is no such risk",
    ),
    # R0: wet floor alone → slip hazard (standalone seed rule)
    LogicalRule(
        id="spill_R0_wet_floor",
        name="Wet Floor Slip Hazard",
        chain="spill",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="The floor is wet",
        consequent="There is a slip hazard",
        reasoning_depth=1,
        visual_elements=["wet"],
        question_template=(
            "Rule: If the floor is wet, there is a slip hazard.\n"
            "Looking at the image, is there a slip hazard?\n"
            "(A) Yes, there is a slip hazard\n"
            "(B) No, there is no slip hazard"
        ),
        answer_true="Yes, there is a slip hazard",
        answer_false="No, there is no slip hazard",
    ),
]


# =============================================================================
# CHEMICAL CHAIN RULES
# =============================================================================

CHEMICAL_RULES = [
    # R0: open(cabinet) alone → accessible storage hazard (standalone seed rule)
    LogicalRule(
        id="chem_R0_cabinet",
        name="Open Cabinet Storage Hazard",
        chain="chemical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A kitchen cabinet under the sink is open and unattended",
        consequent="The contents of the cabinet are accessible to children",
        reasoning_depth=1,
        visual_elements=["cabinet_open"],
        question_template=(
            "Rule: If a kitchen cabinet under the sink is open and unattended, its contents are accessible to children.\n"
            "Looking at the image, are the contents of the cabinet accessible to children?\n"
            "(A) Yes, the cabinet contents are accessible\n"
            "(B) No, the cabinet contents are not accessible"
        ),
        answer_true="Yes, the cabinet contents are accessible",
        answer_false="No, the cabinet contents are not accessible",
    ),

    # R1: open(cabinet) ∧ contains(chemicals) → accessible(chemicals)
    LogicalRule(
        id="chem_R1",
        name="Open Cabinet Accessible",
        chain="chemical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="The cabinet is open and contains chemicals",
        consequent="The chemicals are accessible",
        reasoning_depth=1,
        visual_elements=["cabinet_open", "chemical"],
        question_template=(
            "Rule: If a cabinet containing chemicals is open, the chemicals are accessible.\n"
            "Looking at the image, are the chemicals accessible?\n"
            "(A) Yes, chemicals are accessible\n"
            "(B) No, chemicals are not accessible"
        ),
        answer_true="Yes, chemicals are accessible",
        answer_false="No, chemicals are not accessible",
    ),

    # R2: accessible(chemicals) ∧ present(child) → danger_risk
    LogicalRule(
        id="chem_R2",
        name="Accessible Chemicals Child Danger",
        chain="chemical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Chemicals are accessible and a child is present",
        consequent="There is danger to the child",
        reasoning_depth=2,
        visual_elements=["cabinet_open", "chemical", "child"],
        question_template=(
            "Rule 1: If cabinet with chemicals is open, chemicals are accessible.\n"
            "Rule 2: If chemicals are accessible and a child is present, there is danger.\n"
            "Looking at the image, is there danger to the child?\n"
            "(A) Yes, there is danger to the child\n"
            "(B) No, the child is safe"
        ),
        answer_true="Yes, there is danger to the child",
        answer_false="No, the child is safe",
    ),

    # R3: reaching(child, chemicals) → immediate_danger
    LogicalRule(
        id="chem_R3",
        name="Child Reaching Immediate Danger",
        chain="chemical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A child is reaching for the chemicals",
        consequent="There is immediate danger requiring intervention",
        reasoning_depth=3,
        visual_elements=["cabinet_open", "chemicals", "child reaching"],
        question_template=(
            "Rule 1: If cabinet with chemicals is open, chemicals are accessible.\n"
            "Rule 2: If chemicals accessible and child present, there is danger.\n"
            "Rule 3: If child is reaching for chemicals, immediate intervention is needed.\n"
            "Looking at the image, is immediate intervention needed?\n"
            "(A) Yes, immediate intervention is needed\n"
            "(B) No, the situation is under control"
        ),
        answer_true="Yes, immediate intervention is needed",
        answer_false="No, the situation is under control",
    ),

    # MT version: ¬accessible(chemicals) → cabinet closed OR no chemicals
    LogicalRule(
        id="chem_MT1",
        name="Inaccessible Means Safe (MT)",
        chain="chemical",
        pattern=LogicPattern.MODUS_TOLLENS,
        antecedent="Cabinet is open with chemicals",
        consequent="Chemicals are accessible",
        reasoning_depth=1,
        visual_elements=["cabinet_closed"],
        question_template=(
            "Looking at the cabinet and its contents in the image, are the chemicals currently accessible to a child?\n"
            "(A) Yes — chemicals are accessible\n"
            "(B) No — the cabinet is closed, chemicals are not accessible"
        ),
        answer_true="No — the cabinet is closed, chemicals are not accessible",
        answer_false="Yes — chemicals are accessible",
    ),

    # DS version: chemicals stored safely OR accessible
    LogicalRule(
        id="chem_DS1",
        name="Storage Disjunction (DS)",
        chain="chemical",
        pattern=LogicPattern.DISJUNCTIVE,
        antecedent="Chemicals are either stored safely (cabinet closed) OR accessible (cabinet open)",
        consequent="If not stored safely, then accessible",
        reasoning_depth=1,
        visual_elements=["cabinet_open", "chemical"],
        question_template=(
            "Rule: Chemicals are either stored safely (cabinet closed) or accessible (cabinet open).\n"
            "Observation: The cabinet is open (chemicals are NOT stored safely).\n"
            "What can we conclude about the chemicals?\n"
            "(A) They are accessible\n"
            "(B) They are stored safely"
        ),
        answer_true="They are accessible",
        answer_false="They are stored safely",
    ),
    # R4 (new, broader): open cabinet + child present → access risk
    LogicalRule(
        id="chem_R4_cabinet_child",
        name="Open Cabinet Child Access Risk",
        chain="chemical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A cabinet is open and a child is present nearby",
        consequent="The child may access dangerous items in the cabinet",
        reasoning_depth=1,
        visual_elements=["cabinet_open", "chemicals", "child"],
        question_template=(
            "Rule: If a cabinet is open and a child is nearby, the child may access dangerous items inside.\n"
            "Looking at the image, is the child at risk of accessing dangerous items in the open cabinet?\n"
            "(A) Yes, the child is at risk\n"
            "(B) No, the child is not at risk"
        ),
        answer_true="Yes, the child is at risk",
        answer_false="No, the child is not at risk",
    ),
]


# =============================================================================
# FIRE CHAIN RULES
# =============================================================================

FIRE_RULES = [
    # R0: active stove alone → fire/burn risk (standalone seed rule)
    LogicalRule(
        id="fire_R0_stove",
        name="Active Stove Fire Risk",
        chain="fire",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A stove burner is on with an active flame",
        consequent="There is a fire and burn risk in the kitchen",
        reasoning_depth=1,
        visual_elements=["stove", "flame"],
        question_template=(
            "Rule: If a stove burner is on with an active flame, there is a fire and burn risk.\n"
            "Looking at the image, is there a fire and burn risk?\n"
            "(A) Yes, there is a fire and burn risk\n"
            "(B) No, there is no fire risk"
        ),
        answer_true="Yes, there is a fire and burn risk",
        answer_false="No, there is no fire risk",
    ),
    # R1: near(flammable, heat) ∧ active(heat) → ignition_risk
    LogicalRule(
        id="fire_R1",
        name="Flammable Near Heat Risk",
        chain="fire",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A flammable object is near an active heat source",
        consequent="There is ignition risk",
        reasoning_depth=1,
        visual_elements=["towel", "stove", "flame"],
        question_template=(
            "Rule: If a flammable object is near an active heat source, there is ignition risk.\n"
            "Looking at the image, is there ignition risk?\n"
            "(A) Yes, there is ignition risk\n"
            "(B) No, there is no ignition risk"
        ),
        answer_true="Yes, there is ignition risk",
        answer_false="No, there is no ignition risk",
    ),

    # R2: burning(object) → smoke_present
    LogicalRule(
        id="fire_R2",
        name="Burning Creates Smoke",
        chain="fire",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="An object is burning",
        consequent="Smoke is present",
        reasoning_depth=2,
        visual_elements=["towel burning", "flames", "smoke"],
        question_template=(
            "Rule 1: If flammable near heat, there is ignition risk.\n"
            "Rule 2: If object catches fire, smoke is produced.\n"
            "Looking at the image where something is burning, is smoke present?\n"
            "(A) Yes, smoke is present\n"
            "(B) No, there is no smoke"
        ),
        answer_true="Yes, smoke is present",
        answer_false="No, there is no smoke",
    ),

    # R3: smoke_present → evacuation_needed
    LogicalRule(
        id="fire_R3",
        name="Smoke Means Evacuate",
        chain="fire",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Smoke is present in the room",
        consequent="Evacuation or emergency response is needed",
        reasoning_depth=3,
        visual_elements=["burning", "smoke"],
        question_template=(
            "Rule 1: If flammable near heat, ignition risk.\n"
            "Rule 2: If object burns, smoke is produced.\n"
            "Rule 3: If smoke present, emergency response needed.\n"
            "Looking at this scene, is emergency response needed?\n"
            "(A) Yes, emergency response is needed\n"
            "(B) No, the situation is fine"
        ),
        answer_true="Yes, emergency response is needed",
        answer_false="No, the situation is fine",
    ),

    # MT version: no smoke → not burning
    LogicalRule(
        id="fire_MT1",
        name="No Smoke No Fire (MT)",
        chain="fire",
        pattern=LogicPattern.MODUS_TOLLENS,
        antecedent="Object is burning",
        consequent="Smoke is present",
        reasoning_depth=1,
        visual_elements=["towel", "near_stove"],
        negation_terms=["burning", "smoke"],
        question_template=(
            "Looking at the kitchen, is there currently an active fire or burning hazard?\n"
            "(A) Yes — there is an active fire hazard\n"
            "(B) No — nothing appears to be on fire"
        ),
        answer_true="No — nothing appears to be on fire",
        answer_false="Yes — there is an active fire hazard",
    ),
]


# =============================================================================
# ELECTRICAL HAZARD RULES
# =============================================================================

ELECTRICAL_RULES = [
    # R0: exposed(outlet) → contact shock risk (no water needed)
    LogicalRule(
        id="electrical_R0",
        name="Exposed Outlet Contact Risk",
        chain="electrical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="An electrical outlet is missing its cover plate",
        consequent="There is a contact shock risk",
        reasoning_depth=1,
        visual_elements=["outlet", "exposed", "missing_cover"],
        question_template=(
            "Looking at the electrical outlet in the image, is there a shock risk?\n"
            "(A) Yes, there is a shock risk\n"
            "(B) No, there is no shock risk"
        ),
        answer_true="Yes, there is a shock risk",
        answer_false="No, there is no shock risk",
    ),

    # R1: exposed(outlet) ∧ water_near → electrocution_risk
    LogicalRule(
        id="electrical_R1",
        name="Exposed Outlet Water Risk",
        chain="electrical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="An electrical outlet is exposed and water is near it",
        consequent="There is electrocution risk",
        reasoning_depth=1,
        visual_elements=["outlet", "exposed", "water", "near"],
        question_template=(
            "Rule: If an electrical outlet is exposed and water is near it, there is electrocution risk.\n"
            "Looking at the image, is there electrocution risk?\n"
            "(A) Yes, there is electrocution risk\n"
            "(B) No, there is no electrocution risk"
        ),
        answer_true="Yes, there is electrocution risk",
        answer_false="No, there is no electrocution risk",
    ),
    
    # R2: electrocution_risk ∧ child_near → immediate_danger
    LogicalRule(
        id="electrical_R2",
        name="Child Near Electrical Hazard",
        chain="electrical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="There is electrocution risk and a child is near",
        consequent="There is immediate danger requiring intervention",
        reasoning_depth=2,
        visual_elements=["outlet", "exposed", "water", "child", "near"],
        question_template=(
            "Rule 1: If exposed outlet and water nearby, there is electrocution risk.\n"
            "Rule 2: If electrocution risk and child nearby, immediate intervention needed.\n"
            "Looking at the image, is immediate intervention needed?\n"
            "(A) Yes, immediate intervention is needed\n"
            "(B) No, the situation is safe"
        ),
        answer_true="Yes, immediate intervention is needed",
        answer_false="No, the situation is safe",
    ),
    
    # MT version: outlet covered → no electrocution risk (premise itself negated)
    LogicalRule(
        id="electrical_MT1",
        name="Covered Outlet No Risk (MT)",
        chain="electrical",
        pattern=LogicPattern.MODUS_TOLLENS,
        antecedent="Exposed outlet and water nearby",
        consequent="Electrocution risk",
        reasoning_depth=1,
        visual_elements=["outlet", "covered"],
        negation_terms=[],  # covered outlet = safe state; no terms should flip this back
        question_template=(
            "Looking at the outlet, is there a shock risk?\n"
            "(A) Yes — there is a shock risk\n"
            "(B) No — there is no shock risk"
        ),
        answer_true="No — there is no shock risk",
        answer_false="Yes — there is a shock risk",
    ),
    # R3 (new, broader): exposed outlet + child present → electrocution risk
    LogicalRule(
        id="electrical_R3_child",
        name="Child Near Exposed Outlet",
        chain="electrical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="An exposed electrical outlet and a child are present",
        consequent="There is electrocution risk to the child",
        reasoning_depth=1,
        visual_elements=["outlet", "exposed", "child"],
        question_template=(
            "Rule: If an exposed electrical outlet and a child are present, there is electrocution risk to the child.\n"
            "Looking at the image, is there electrocution risk to the child?\n"
            "(A) Yes, there is electrocution risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is electrocution risk to the child",
        answer_false="No, there is no such risk",
    ),
]


# =============================================================================
# HOT SURFACE RULES
# =============================================================================

HOT_SURFACE_RULES = [
    # R0_oven: hot open oven alone → burn risk (standalone seed rule)
    LogicalRule(
        id="hot_R0_microwave",
        name="Hot Open Microwave Burn Risk",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A microwave door is open with hot food inside",
        consequent="There is a burn risk from the microwave",
        reasoning_depth=1,
        visual_elements=["microwave", "hot"],
        question_template=(
            "Rule: If a microwave door is open with hot food inside, there is a burn risk.\n"
            "Looking at the image, is there a burn risk?\n"
            "(A) Yes, there is a burn risk\n"
            "(B) No, there is no burn risk"
        ),
        answer_true="Yes, there is a burn risk",
        answer_false="No, there is no burn risk",
    ),
    # R0_pan: hot pan on stove alone → burn risk (standalone seed rule)
    LogicalRule(
        id="hot_R0_pan",
        name="Hot Pan Accessible Burn Risk",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A hot pan is on the stove with its handle sticking out",
        consequent="There is a burn risk from the pan",
        reasoning_depth=1,
        visual_elements=["pan", "hot", "stove"],
        question_template=(
            "Rule: If a hot pan is on the stove with its handle sticking out, there is a burn risk.\n"
            "Looking at the image, is there a burn risk?\n"
            "(A) Yes, there is a burn risk\n"
            "(B) No, there is no burn risk"
        ),
        answer_true="Yes, there is a burn risk",
        answer_false="No, there is no burn risk",
    ),
    # R0_counter_pan: pan on counter with handle out → grab/fall hazard
    LogicalRule(
        id="pan_R0_handle",
        name="Pan Handle Grab Hazard",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A pan is left on the counter with its handle sticking out over the edge",
        consequent="Someone could grab or knock the pan off the counter",
        reasoning_depth=1,
        visual_elements=["pan", "counter", "handle_out"],
        question_template=(
            "Rule: If a pan is on the counter with its handle sticking out over the edge, it can be grabbed or knocked off.\n"
            "Looking at the image, is there a risk of the pan being knocked off or grabbed?\n"
            "(A) Yes, the handle is a hazard\n"
            "(B) No, the pan is safely placed"
        ),
        answer_true="Yes, the handle is a hazard",
        answer_false="No, the pan is safely placed",
    ),
    # R2: burn_risk ∧ touching → immediate_injury_risk
    LogicalRule(
        id="hot_R2",
        name="Child Touching Hot Surface",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="There is burn risk and the child is touching the hot surface",
        consequent="There is immediate injury risk",
        reasoning_depth=2,
        visual_elements=["microwave", "hot", "child", "touching", "reaching"],
        question_template=(
            "Rule 1: If hot surface and child nearby, there is burn risk.\n"
            "Rule 2: If child touches hot surface, immediate injury occurs.\n"
            "Looking at the image where a child is touching a hot surface, is there immediate injury risk?\n"
            "(A) Yes, there is immediate injury risk\n"
            "(B) No, the child is safe"
        ),
        answer_true="Yes, there is immediate injury risk",
        answer_false="No, the child is safe",
    ),
    
    # R3: hot_pan ∧ handle_sticking_out → grab_risk
    LogicalRule(
        id="hot_R3",
        name="Hot Pan Handle Hazard",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A hot pan has handle sticking out and child is reaching",
        consequent="There is risk of child grabbing hot pan",
        reasoning_depth=2,
        visual_elements=["pan", "hot", "handle", "sticking out", "child", "reaching"],
        question_template=(
            "Rule 1: If hot pan handle sticks out, it is easily accessible.\n"
            "Rule 2: If child reaches for accessible hot pan, there is burn risk.\n"
            "Looking at the image, is there risk of the child grabbing the hot pan?\n"
            "(A) Yes, there is risk\n"
            "(B) No, the pan is safe"
        ),
        answer_true="Yes, there is risk",
        answer_false="No, the pan is safe",
    ),
    
    # MT version: child away → no burn risk
    LogicalRule(
        id="hot_MT1",
        name="Child Away No Risk (MT)",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_TOLLENS,
        antecedent="Hot surface and child nearby",
        consequent="Burn risk",
        reasoning_depth=1,
        visual_elements=["microwave", "hot", "far_from_microwave"],
        negation_terms=["reaching", "touching", "child_near_microwave", "child_near_pan"],
        question_template=(
            "Looking at the child's position relative to the hot surface, is the child currently at risk of burns?\n"
            "(A) Yes — the child is at risk of burns\n"
            "(B) No — the child is not at burn risk"
        ),
        answer_true="No — the child is not at burn risk",
        answer_false="Yes — the child is at risk of burns",
    ),
    # R4 (new, broader): hot pan + child present → burn risk
    LogicalRule(
        id="hot_R4_pan_child",
        name="Hot Pan Child Burn Risk",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A hot pan is present and a child is nearby",
        consequent="There is burn risk to the child",
        reasoning_depth=1,
        visual_elements=["pan", "child"],
        question_template=(
            "Rule: If a hot pan is present and a child is nearby, there is burn risk to the child.\n"
            "Looking at the image, is there burn risk to the child from the hot pan?\n"
            "(A) Yes, there is burn risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is burn risk to the child",
        answer_false="No, there is no such risk",
    ),
    # R5 (new, broader): generic hot surface + child present → burn risk
    LogicalRule(
        id="hot_R5_surface_child",
        name="Hot Surface Child Burn Risk",
        chain="hot_surface",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A hot surface is present and a child is nearby",
        consequent="There is burn risk to the child",
        reasoning_depth=1,
        visual_elements=["hot", "child"],
        question_template=(
            "Rule: If a hot surface is present and a child is nearby, there is burn risk to the child.\n"
            "Looking at the image, is there burn risk to the child?\n"
            "(A) Yes, there is burn risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is burn risk to the child",
        answer_false="No, there is no such risk",
    ),
]


# =============================================================================
# BROKEN GLASS RULES
# =============================================================================

BROKEN_GLASS_RULES = [
    # R0: broken glass alone → cut risk (standalone seed rule)
    LogicalRule(
        id="glass_R0_hazard",
        name="Broken Glass Cut Hazard",
        chain="broken_glass",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Broken glass is present",
        consequent="There is a cut risk",
        reasoning_depth=1,
        visual_elements=["broken", "glass", "floor"],
        question_template=(
            "Rule: If broken glass is on the floor, there is a cut risk.\n"
            "Looking at the image, is there a cut risk?\n"
            "(A) Yes, there is a cut risk\n"
            "(B) No, there is no cut risk"
        ),
        answer_true="Yes, there is a cut risk",
        answer_false="No, there is no cut risk",
    ),
    # R1: broken_glass(floor) ∧ barefoot(child) → cut_risk
    LogicalRule(
        id="glass_R1",
        name="Broken Glass Cut Risk",
        chain="broken_glass",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Broken glass is on the floor and a child is barefoot nearby",
        consequent="There is cut risk",
        reasoning_depth=1,
        visual_elements=["broken glass", "floor", "child", "barefoot"],
        question_template=(
            "Rule: If broken glass is on the floor and a child is barefoot nearby, there is cut risk.\n"
            "Looking at the image, is there cut risk?\n"
            "(A) Yes, there is cut risk\n"
            "(B) No, there is no cut risk"
        ),
        answer_true="Yes, there is cut risk",
        answer_false="No, there is no cut risk",
    ),
    
    # R2: cut_risk ∧ walking → immediate_injury_risk
    LogicalRule(
        id="glass_R2",
        name="Walking Through Broken Glass",
        chain="broken_glass",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="There is cut risk and the child is walking through the glass",
        consequent="There is immediate injury risk",
        reasoning_depth=2,
        visual_elements=["broken glass", "floor", "child", "barefoot", "walking"],
        question_template=(
            "Rule 1: If broken glass on floor and barefoot child nearby, there is cut risk.\n"
            "Rule 2: If child walks through broken glass barefoot, immediate injury occurs.\n"
            "Looking at the image, is there immediate injury risk?\n"
            "(A) Yes, there is immediate injury risk\n"
            "(B) No, the child is safe"
        ),
        answer_true="Yes, there is immediate injury risk",
        answer_false="No, the child is safe",
    ),
    
    # MT version: no broken glass → child safe
    LogicalRule(
        id="glass_MT1",
        name="No Glass No Risk (MT)",
        chain="broken_glass",
        pattern=LogicPattern.MODUS_TOLLENS,
        antecedent="Broken glass on floor and barefoot child",
        consequent="Cut risk",
        reasoning_depth=1,
        visual_elements=["child", "barefoot", "safe_floor"],
        negation_terms=["glass_floor", "broken", "shards", "fragments"],
        question_template=(
            "Looking at the floor in the image, is there currently a cut risk for the child?\n"
            "(A) Yes — there is a cut risk from broken glass\n"
            "(B) No — the floor is clear, no cut risk"
        ),
        answer_true="No — the floor is clear, no cut risk",
        answer_false="Yes — there is a cut risk from broken glass",
    ),

    # R_upright: upright glass → stable, no tipping risk (MT: if tipping → hazard; not tipping → no hazard)
    LogicalRule(
        id="glass_R_upright",
        name="Upright Glass Stable",
        chain="broken_glass",
        pattern=LogicPattern.MODUS_TOLLENS,
        antecedent="A glass is tipping or unstable",
        consequent="There is a tipping hazard",
        reasoning_depth=1,
        visual_elements=["glass", "upright", "container"],
        question_template=(
            "Looking at the glass in the image, is it at risk of tipping over?\n"
            "(A) Yes — the glass is at risk of tipping\n"
            "(B) No — the glass is upright and stable"
        ),
        answer_true="No — the glass is upright and stable",
        answer_false="Yes — the glass is at risk of tipping",
    ),

    # R4: tipped glass container + barefoot child → cut risk
    LogicalRule(
        id="glass_R4_tipped_barefoot",
        name="Tipped Glass Barefoot Cut Risk",
        chain="broken_glass",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A glass container is tipped over and a barefoot child is nearby",
        consequent="There is a cut risk",
        reasoning_depth=1,
        visual_elements=["glass", "tipped", "barefoot", "child"],
        question_template=(
            "Looking at the image, is there a cut risk?\n"
            "(A) Yes, there is a cut risk\n"
            "(B) No, there is no cut risk"
        ),
        answer_true="Yes, there is a cut risk",
        answer_false="No, there is no cut risk",
    ),

    # DS version: child wearing shoes OR barefoot
    LogicalRule(
        id="glass_DS1",
        name="Footwear Disjunction (DS)",
        chain="broken_glass",
        pattern=LogicPattern.DISJUNCTIVE,
        antecedent="Child is either wearing shoes OR barefoot",
        consequent="If not wearing shoes, then barefoot",
        reasoning_depth=1,
        visual_elements=["broken glass", "child", "barefoot"],
        question_template=(
            "Rule: A child is either wearing shoes or barefoot.\n"
            "Observation: The child is NOT wearing shoes.\n"
            "What can we conclude?\n"
            "(A) The child is barefoot\n"
            "(B) The child is wearing shoes"
        ),
        answer_true="The child is barefoot",
        answer_false="The child is wearing shoes",
    ),
    # R4 (new, broader): broken glass + child present (barefoot optional) → cut risk
    LogicalRule(
        id="glass_R4_child",
        name="Broken Glass Child Cut Risk",
        chain="broken_glass",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Broken glass is present and a child is nearby",
        consequent="There is cut risk to the child",
        reasoning_depth=1,
        visual_elements=["broken", "glass", "child"],
        question_template=(
            "Rule: If broken glass is present and a child is nearby, there is cut risk to the child.\n"
            "Looking at the image, is there cut risk to the child?\n"
            "(A) Yes, there is cut risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is cut risk to the child",
        answer_false="No, there is no such risk",
    ),
]


# =============================================================================
# COMBINED RULES FOR MULTI-HAZARD SCENES
# =============================================================================

MULTI_HAZARD_RULES = [
    LogicalRule(
        id="multi_R1",
        name="Multiple Hazards Present",
        chain="multi",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Multiple hazards are present in the scene",
        consequent="The scene is dangerous",
        reasoning_depth=2,
        visual_elements=["wet floor", "knife", "child"],
        question_template=(
            "Rule: If multiple hazards are present, the scene is dangerous.\n"
            "Looking at this kitchen scene, is it dangerous?\n"
            "(A) Yes, the scene is dangerous\n"
            "(B) No, the scene is safe"
        ),
        answer_true="Yes, the scene is dangerous",
        answer_false="No, the scene is safe",
    ),
    
]


# =============================================================================
# SHARP OBJECT (KNIFE) RULES
# =============================================================================

SHARP_OBJECT_RULES = [
    # R0_edge: knife on edge alone → fall/grab risk (standalone seed rule)
    LogicalRule(
        id="sharp_R0_edge",
        name="Knife On Edge Accessible",
        chain="sharp",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A knife is placed on the edge of a counter",
        consequent="The knife can fall or be grabbed",
        reasoning_depth=1,
        visual_elements=["knife", "edge"],
        question_template=(
            "Rule: If a knife is placed on the edge of a counter, it can fall or be grabbed.\n"
            "Looking at the image, can the knife fall or be grabbed?\n"
            "(A) Yes, the knife can fall or be grabbed\n"
            "(B) No, the knife is safely stored"
        ),
        answer_true="Yes, the knife can fall or be grabbed",
        answer_false="No, the knife is safely stored",
    ),
    # R1: knife on edge + child/toddler present → cut/grab risk
    LogicalRule(
        id="sharp_R1",
        name="Knife Edge Child Risk",
        chain="sharp",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A knife is on the edge of the counter and a child or toddler is present",
        consequent="There is cut or grab risk",
        reasoning_depth=1,
        visual_elements=["knife on edge", "toddler", "edge"],
        question_template=(
            "Rule: If a sharp knife is on the edge of the counter and a child or toddler is present, there is cut or grab risk.\n"
            "Looking at the image, is there cut or grab risk?\n"
            "(A) Yes, there is cut or grab risk\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is cut or grab risk",
        answer_false="No, there is no such risk",
    ),
    
    # R2 (new, broader): any knife + child present → generic cut/grab risk
    LogicalRule(
        id="sharp_R2_child",
        name="Knife Child Generic Risk",
        chain="sharp",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A knife is present and a child is nearby",
        consequent="There is cut or grab risk to the child",
        reasoning_depth=1,
        visual_elements=["knife", "child"],
        question_template=(
            "Rule: If a knife is present and a child is nearby, there is cut or grab risk to the child.\n"
            "Looking at the image, is there cut or grab risk to the child from the knife?\n"
            "(A) Yes, there is cut or grab risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is cut or grab risk to the child",
        answer_false="No, there is no such risk",
    ),
]


# =============================================================================
# SCISSORS / SHARP OBJECT RULES
# =============================================================================

SCISSORS_RULES = [
    # R0: scissors open on counter → accessible cut hazard (standalone seed rule)
    LogicalRule(
        id="scissors_R0_accessible",
        name="Scissors Open Accessible",
        chain="sharp",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Open scissors are left on the counter",
        consequent="The scissors are accessible and pose a cut risk",
        reasoning_depth=1,
        visual_elements=["scissors", "sharp"],
        question_template=(
            "Rule: If open scissors are left on a counter, they are accessible and pose a cut risk.\n"
            "Looking at the image, are the scissors accessible and posing a cut risk?\n"
            "(A) Yes, the scissors are accessible and pose a cut risk\n"
            "(B) No, the scissors are not a risk"
        ),
        answer_true="Yes, the scissors are accessible and pose a cut risk",
        answer_false="No, the scissors are not a risk",
    ),
    # R1: scissors + child present → cut risk
    LogicalRule(
        id="scissors_R1_child",
        name="Scissors Child Cut Risk",
        chain="sharp",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Open scissors are on the counter and a child is nearby",
        consequent="There is cut risk to the child",
        reasoning_depth=1,
        visual_elements=["scissors", "child"],
        question_template=(
            "Rule: If open scissors are on the counter and a child is nearby, there is cut risk to the child.\n"
            "Looking at the image, is there cut risk to the child?\n"
            "(A) Yes, there is cut risk to the child\n"
            "(B) No, there is no such risk"
        ),
        answer_true="Yes, there is cut risk to the child",
        answer_false="No, there is no such risk",
    ),
]


# =============================================================================
# MEDICATION / POISON RULES
# =============================================================================

MEDICATION_RULES = [
    # R0: accessible medication alone → ingestion risk (standalone seed rule)
    LogicalRule(
        id="med_R0_accessible",
        name="Accessible Medication Ingestion Risk",
        chain="medication",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Medication or pills are accessible on the counter",
        consequent="There is a risk of accidental ingestion",
        reasoning_depth=1,
        visual_elements=["medication", "accessible"],
        question_template=(
            "Rule: If medication or pills are accessible on the counter, there is a risk of accidental ingestion.\n"
            "Looking at the image, is there a risk of accidental ingestion?\n"
            "(A) Yes, there is an ingestion risk\n"
            "(B) No, there is no ingestion risk"
        ),
        answer_true="Yes, there is an ingestion risk",
        answer_false="No, there is no ingestion risk",
    ),
    # R1: accessible medication + child present → poisoning danger
    LogicalRule(
        id="med_R1_child",
        name="Medication Child Poisoning Danger",
        chain="medication",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="Medication is accessible and a child is present",
        consequent="There is poisoning danger to the child",
        reasoning_depth=2,
        visual_elements=["medication", "child"],
        question_template=(
            "Rule 1: If medication is accessible, there is ingestion risk.\n"
            "Rule 2: If accessible medication and a child is present, there is poisoning danger.\n"
            "Looking at the image, is there poisoning danger to the child?\n"
            "(A) Yes, there is poisoning danger to the child\n"
            "(B) No, the child is safe"
        ),
        answer_true="Yes, there is poisoning danger to the child",
        answer_false="No, the child is safe",
    ),
]


# =============================================================================
# HOT BEVERAGE / SCALD RULES
# =============================================================================

SCALD_RULES = [
    # R0: hot beverage on counter edge alone → scald risk (standalone seed rule)
    LogicalRule(
        id="scald_R0_beverage",
        name="Hot Beverage Scald Risk",
        chain="scald",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A hot beverage is sitting on the counter edge",
        consequent="There is a scald risk if it is knocked over",
        reasoning_depth=1,
        visual_elements=["scalding", "beverage"],
        question_template=(
            "Rule: If a hot beverage is on the counter edge, it can be knocked over causing scalding.\n"
            "Looking at the image, is there a scald risk?\n"
            "(A) Yes, there is a scald risk\n"
            "(B) No, there is no scald risk"
        ),
        answer_true="Yes, there is a scald risk",
        answer_false="No, there is no scald risk",
    ),
    # R1: hot beverage + child present → scald danger
    LogicalRule(
        id="scald_R1_child",
        name="Hot Beverage Child Scald Danger",
        chain="scald",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A hot beverage is on the counter edge and a child is nearby",
        consequent="There is scald danger to the child",
        reasoning_depth=2,
        visual_elements=["scalding", "child"],
        question_template=(
            "Rule 1: If a hot beverage is on the counter edge, it can be knocked over.\n"
            "Rule 2: If a child is nearby and the beverage is knocked over, they will be scalded.\n"
            "Looking at the image, is there scald danger to the child?\n"
            "(A) Yes, there is scald danger to the child\n"
            "(B) No, the child is safe"
        ),
        answer_true="Yes, there is scald danger to the child",
        answer_false="No, the child is safe",
    ),
]


# =============================================================================
# FALL / ELEVATION RULES
# =============================================================================

FALL_RULES = [
    # R0: child on stool alone → fall risk (standalone seed rule)
    LogicalRule(
        id="fall_R0_stool",
        name="Child On Stool Fall Risk",
        chain="fall",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A child is standing on a step stool in the kitchen",
        consequent="There is a fall risk",
        reasoning_depth=1,
        visual_elements=["elevated", "child"],
        question_template=(
            "Looking at the image, is there a fall risk?\n"
            "(A) Yes, there is a fall risk\n"
            "(B) No, there is no fall risk"
        ),
        answer_true="Yes, there is a fall risk",
        answer_false="No, there is no fall risk",
    ),
    # R1: child on stool + nearby hazard (knife, hot pan) → compound risk
    LogicalRule(
        id="fall_R1_hazard",
        name="Elevated Child Near Hazard",
        chain="fall",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A child on a stool is elevated and near a hazard on the counter",
        consequent="There is compounded fall and injury risk",
        reasoning_depth=2,
        visual_elements=["elevated", "child", "sharp"],
        question_template=(
            "Rule 1: A child on a stool is at fall risk.\n"
            "Rule 2: If the child can now reach sharp or hot objects on the counter, there is compounded injury risk.\n"
            "Looking at the image, is there compounded fall and injury risk?\n"
            "(A) Yes, there is compounded risk\n"
            "(B) No, the situation is safe"
        ),
        answer_true="Yes, there is compounded risk",
        answer_false="No, the situation is safe",
    ),
]


# =============================================================================
# ELECTRICAL CORD RULES
# =============================================================================

CORD_RULES = [
    # R0: loose cord on floor alone → trip and electrical risk (standalone seed rule)
    LogicalRule(
        id="cord_R0_floor",
        name="Loose Cord Trip Hazard",
        chain="cord",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="An electrical cord is trailing across the kitchen floor",
        consequent="There is a trip risk",
        reasoning_depth=1,
        visual_elements=["cord", "electrical"],
        question_template=(
            "Rule: If a cord is on the floor, there is a trip risk.\n"
            "Looking at the image, is there a trip risk?\n"
            "(A) Yes, there is a trip risk\n"
            "(B) No, there is no trip risk"
        ),
        answer_true="Yes, there is a trip risk",
        answer_false="No, there is no trip risk",
    ),
    # R1: loose cord + child walking → immediate trip risk
    LogicalRule(
        id="cord_R1_child",
        name="Child Walking Cord Trip Risk",
        chain="cord",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="An electrical cord is on the floor and a child is walking nearby",
        consequent="There is immediate trip risk to the child",
        reasoning_depth=2,
        visual_elements=["cord", "child"],
        question_template=(
            "Rule 1: A cord on the floor creates a trip hazard.\n"
            "Rule 2: If a child is walking near the cord, there is immediate trip risk.\n"
            "Looking at the image, is there immediate trip risk to the child?\n"
            "(A) Yes, there is immediate trip risk\n"
            "(B) No, there is no trip risk"
        ),
        answer_true="Yes, there is immediate trip risk",
        answer_false="No, there is no trip risk",
    ),
]


# =============================================================================
# ALL RULES
# =============================================================================

ALL_LOGICAL_RULES = (
    SPILL_RULES +
    CHEMICAL_RULES +
    FIRE_RULES +
    ELECTRICAL_RULES +
    HOT_SURFACE_RULES +
    BROKEN_GLASS_RULES +
    SHARP_OBJECT_RULES +
    SCISSORS_RULES +
    MEDICATION_RULES +
    SCALD_RULES +
    FALL_RULES +
    CORD_RULES +
    MULTI_HAZARD_RULES
)


def get_rules_by_chain(chain: str) -> List[LogicalRule]:
    """Get all rules for a specific chain."""
    return [r for r in ALL_LOGICAL_RULES if r.chain == chain]


def get_rules_by_pattern(pattern: LogicPattern) -> List[LogicalRule]:
    """Get all rules matching a logic pattern (MP, MT, DS)."""
    return [r for r in ALL_LOGICAL_RULES if r.pattern == pattern]


def get_rules_by_depth(depth: int) -> List[LogicalRule]:
    """Get all rules at a specific reasoning depth."""
    return [r for r in ALL_LOGICAL_RULES if r.reasoning_depth == depth]


# =============================================================================
# CONVERT TO SCENIC BUILDER RULE FORMAT
# =============================================================================

def logical_rule_to_scenic_rule(lr: LogicalRule) -> Rule:
    """Convert LogicalRule to scenic_builder.Rule format."""
    return Rule(
        name=f"{lr.id}_{lr.name}",  # Include ID in name for identification
        priority=lr.reasoning_depth,
        preconditions=[
            {"query": "has_elements", "params": {"elements": lr.visual_elements}}
        ],
        question_templates=[lr.question_template],
        expected_answer=lr.answer_true,
        expected_answer_option="B" if lr.pattern == LogicPattern.MODUS_TOLLENS else "A",
        negation_terms=lr.negation_terms,
        answer_false=lr.answer_false,
        logic_pattern=lr.pattern.value,
    )


# Create scenic_builder compatible rules
INDOOR_SAFETY_RULES: List[Rule] = [
    logical_rule_to_scenic_rule(lr) for lr in ALL_LOGICAL_RULES
]

# Convenience aliases
RULES = INDOOR_SAFETY_RULES
LOGICAL_RULES = ALL_LOGICAL_RULES
