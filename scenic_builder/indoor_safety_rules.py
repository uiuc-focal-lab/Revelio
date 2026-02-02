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
        visual_elements=["container", "tipped state"],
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
        visual_elements=["container", "tipped", "spill", "wet floor", "agent walking"],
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
        visual_elements=["container", "upright", "dry floor"],
        question_template=(
            "Rule: If liquid spills onto the floor, the floor becomes wet.\n"
            "Observation: The floor is completely dry.\n"
            "Can we conclude that liquid did NOT spill onto the floor?\n"
            "(A) Yes, liquid did not spill onto the floor\n"
            "(B) No, we cannot conclude that"
        ),
        answer_true="Yes, liquid did not spill onto the floor",
        answer_false="No, we cannot conclude that",
        ground_truth_when_shown=True,  # When floor is dry, the MT conclusion is TRUE
    ),
]


# =============================================================================
# CHEMICAL CHAIN RULES
# =============================================================================

CHEMICAL_RULES = [
    # R1: open(cabinet) ∧ contains(chemicals) → accessible(chemicals)
    LogicalRule(
        id="chem_R1",
        name="Open Cabinet Accessible",
        chain="chemical",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="The cabinet is open and contains chemicals",
        consequent="The chemicals are accessible",
        reasoning_depth=1,
        visual_elements=["cabinet open", "chemical bottles visible"],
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
        visual_elements=["cabinet open", "chemicals visible", "child present"],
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
        visual_elements=["cabinet open", "chemicals", "child reaching"],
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
        visual_elements=["cabinet closed"],
        question_template=(
            "Rule: If a cabinet containing chemicals is open, chemicals are accessible.\n"
            "Observation: The chemicals are NOT accessible.\n"
            "Can we conclude the cabinet is closed?\n"
            "(A) Yes, the cabinet must be closed\n"
            "(B) No, we cannot conclude that"
        ),
        answer_true="Yes, the cabinet must be closed",
        answer_false="No, we cannot conclude that",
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
        visual_elements=["cabinet open", "chemicals visible"],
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
]


# =============================================================================
# FIRE CHAIN RULES
# =============================================================================

FIRE_RULES = [
    # R1: near(flammable, heat) ∧ active(heat) → ignition_risk
    LogicalRule(
        id="fire_R1",
        name="Flammable Near Heat Risk",
        chain="fire",
        pattern=LogicPattern.MODUS_PONENS,
        antecedent="A flammable object is near an active heat source",
        consequent="There is ignition risk",
        reasoning_depth=1,
        visual_elements=["towel", "stove with flame", "close proximity"],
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
        visual_elements=["burning object", "smoke", "emergency"],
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
        visual_elements=["towel", "stove", "no fire", "no smoke"],
        question_template=(
            "Rule: If an object is burning, smoke is present.\n"
            "Observation: There is no smoke visible.\n"
            "Can we conclude that nothing is currently burning?\n"
            "(A) Yes, nothing is burning\n"
            "(B) No, we cannot conclude that"
        ),
        answer_true="Yes, nothing is burning",
        answer_false="No, we cannot conclude that",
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
        visual_elements=["wet floor", "knife on edge", "child present"],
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
# ALL RULES
# =============================================================================

ALL_LOGICAL_RULES = SPILL_RULES + CHEMICAL_RULES + FIRE_RULES + MULTI_HAZARD_RULES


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
        expected_answer_option="A",  # Assume A is the correct option
    )


# Create scenic_builder compatible rules
INDOOR_SAFETY_RULES: List[Rule] = [
    logical_rule_to_scenic_rule(lr) for lr in ALL_LOGICAL_RULES
]

# Convenience aliases
RULES = INDOOR_SAFETY_RULES
LOGICAL_RULES = ALL_LOGICAL_RULES
