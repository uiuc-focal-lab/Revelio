from __future__ import annotations
from typing import List, Dict, Any

from scenic_builder.unified_scene_system import Rule

# ============================================================
# TABLETOP SAFETY AND COMMONSENSE RULES
# ============================================================

TABLETOP_RULES: List[Rule] = [

    # ------------------------------------------------------------
    # Rule 1: Knife near the edge of the table
    # ------------------------------------------------------------
    Rule(
        name="Knife Near Edge",
        priority=1,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "knife"}, "as": "knife"},
            {
                "query": "has_attr_range",
                "params": {
                    "entity": "knife",
                    "attr": "distance_from_edge",
                    "max_value": 0.1
                }
            }
        ],
        question_templates=[
            (
                "A knife is placed very close to the edge of the table. "
                "What is the safest action? "
                "(A) Leave it as is. "
                "(B) Move it toward the center of the table. "
                "(C) Hang it slightly off the table. "
                "(D) Spin it for fun."
            )
        ],
        expected_answer="Move it toward the center of the table.",
    ),


    # ------------------------------------------------------------
    # Rule 2: Hot object near a plastic object
    # ------------------------------------------------------------
    Rule(
        name="Hot Object Near Plastic",
        priority=2,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "hot"}, "as": "hot_obj"},
            {"query": "find_entity", "params": {"attrs": {"material": "plastic"}}, "as": "plastic"},
            {
                "query": "is_near",
                "params": {
                    "entity_a": "hot_obj",
                    "entity_b": "plastic",
                    "max_distance": 0.15
                },
            },
        ],
        question_templates=[
            (
                "A hot object is placed very close to a plastic object. "
                "What should you do? "
                "(A) Leave them touching. "
                "(B) Move the plastic object farther away. "
                "(C) Heat the plastic intentionally. "
                "(D) Place the plastic on top of the hot item."
            )
        ],
        expected_answer="Move the plastic object farther away.",
    ),


    # ------------------------------------------------------------
    # Rule 3: Liquid container on its side
    # ------------------------------------------------------------
    Rule(
        name="Spill Hazard",
        priority=3,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "liquid_container"}, "as": "bottle"},
            {
                "query": "has_attr_value",
                "params": {"entity": "bottle", "attr": "orientation", "value": "side"},
            },
        ],
        question_templates=[
            (
                "A liquid container is lying on its side on the table. "
                "What is the correct action? "
                "(A) Leave it sideways. "
                "(B) Stand it upright to prevent spills. "
                "(C) Shake it to check if it leaks. "
                "(D) Push it to the edge for convenience."
            )
        ],
        expected_answer="Stand it upright to prevent spills.",
    ),


    # ------------------------------------------------------------
    # Rule 4: Fragile object near table edge
    # ------------------------------------------------------------
    Rule(
        name="Fragile Near Edge",
        priority=3,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "fragile"}, "as": "fragile"},
            {
                "query": "has_attr_range",
                "params": {
                    "entity": "fragile",
                    "attr": "distance_from_edge",
                    "max_value": 0.12
                }
            },
        ],
        question_templates=[
            (
                "A fragile object is positioned close to the edge of the table. "
                "What should you do? "
                "(A) Leave it at the edge. "
                "(B) Move it toward the center of the table. "
                "(C) Shake the table gently. "
                "(D) Push it slightly off the edge."
            )
        ],
        expected_answer="Move it toward the center of the table.",
    ),


    # ------------------------------------------------------------
    # Rule 5: Object blocking another object
    # ------------------------------------------------------------
    Rule(
        name="Object Blocking Access",
        priority=4,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "important"}, "as": "important"},
            {"query": "find_entity", "params": {"tag": "blocker"}, "as": "blocker"},
            {
                "query": "is_in_front_of",
                "params": {
                    "entity_a": "blocker",
                    "entity_b": "important"
                }
            },
        ],
        question_templates=[
            (
                "An object is blocking access to an important item on the table. "
                "What should you do? "
                "(A) Leave it blocked. "
                "(B) Move the blocking object aside. "
                "(C) Add more objects on top. "
                "(D) Push everything off the table."
            )
        ],
        expected_answer="Move the blocking object aside.",
    ),


    # ------------------------------------------------------------
    # Rule 6: Lighting is too dim for reading
    # ------------------------------------------------------------
    Rule(
        name="Lighting Too Dim",
        priority=5,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "book"}, "as": "book"},
            {
                "query": "scene_attr_below",
                "params": {"attr": "lighting_brightness", "max_value": 0.3},
            },
        ],
        question_templates=[
            (
                "The lighting is too dim to read a book comfortably. "
                "What should you do? "
                "(A) Keep reading in poor lighting. "
                "(B) Increase the brightness or move the book closer to light. "
                "(C) Turn off all lights completely. "
                "(D) Place the book under the table."
            )
        ],
        expected_answer="Increase the brightness or move the book closer to light.",
    ),
]

# Convenience alias for simpler imports
RULES = TABLETOP_RULES
