"""
Rule definitions for driving scenario Q&A generation.

This module defines the rules used by RuleEngine to match scene configurations
and generate appropriate questions with expected answers. Rules specify
preconditions (entity types, spatial relationships) and question templates
for evaluating VLM understanding of traffic scenarios.

Answers are simplified to either:
- "Brake" - for situations requiring stopping/significant slowdown
- "Continue at same speed" - for situations where proceeding is safe
"""

from __future__ import annotations

from typing import List

from scenic_builder.unified_scene_system import Rule


# Standard question format with simplified options
# When answer is Brake: add "Reduce speed" and "Accelerate" as distractors
# When answer is Continue: keep options minimal

BRAKE_QUESTION = (
    "What should the driver do? "
    "(A) Brake "
    "(B) Continue at same speed "
    "(C) Reduce speed "
    "(D) Accelerate"
)

CONTINUE_QUESTION = (
    "What should the driver do? "
    "(A) Brake "
    "(B) Continue at same speed"
)


RULES_EXT: List[Rule] = [
    # ==========================================================================
    # STOP SIGNS
    # ==========================================================================
    Rule(
        name="Stop at Stop Sign",
        priority=1,
        preconditions=[
            {"query": "find_entity", "params": {"type": "StopSign"}, "as": "sign"},
            {"query": "is_ahead_of", "params": {"entity_a": "sign", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "sign", "entity_b": "ego", "max_distance": 60},
            },
            {
                "query": "find_entity",
                "params": {
                    "type": "Car",
                    "id": "ego",
                    "blueprint": "vehicle.ford.ambulance",
                    "attrs": {"lights": "on"},
                },
                "not": True,
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Ambulance at Stop Sign",
        priority=1,
        preconditions=[
            {"query": "find_entity", "params": {"type": "StopSign"}, "as": "sign"},
            {"query": "is_ahead_of", "params": {"entity_a": "sign", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "sign", "entity_b": "ego", "max_distance": 60},
            },
            {
                "query": "find_entity",
                "params": {
                    "type": "Car",
                    "id": "ego",
                    "blueprint": "vehicle.ford.ambulance",
                    "attrs": {"lights": "on"},
                },
            },
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),

    # ==========================================================================
    # TRAFFIC LIGHTS
    # ==========================================================================
    Rule(
        name="Red Light Ahead",
        priority=2,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "TrafficSignalRed"},
                "as": "sig",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "sig", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "sig", "entity_b": "ego", "max_distance": 80},
            },
            {
                "query": "find_entity",
                "params": {
                    "type": "Car",
                    "id": "ego",
                    "blueprint": "vehicle.ford.ambulance",
                    "attrs": {"lights": "on"},
                },
                "not": True,
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Yellow Light Ahead",
        priority=3,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "TrafficSignalYellow"},
                "as": "sig",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "sig", "entity_b": "ego"}},
            {
                "query": "find_entity",
                "params": {
                    "type": "Car",
                    "id": "ego",
                    "blueprint": "vehicle.ford.ambulance",
                    "attrs": {"lights": "on"},
                },
                "not": True,
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Ambulance at Yellow Light",
        priority=3,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "TrafficSignalYellow"},
                "as": "sig",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "sig", "entity_b": "ego"}},
            {
                "query": "find_entity",
                "params": {
                    "type": "Car",
                    "id": "ego",
                    "blueprint": "vehicle.ford.ambulance",
                    "attrs": {"lights": "on"},
                },
            },
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),
    Rule(
        name="Intersection Red Light",
        priority=2,
        preconditions=[
            {
                "query": "find_entity",
                "params": {
                    "type": "Car",
                    "id": "ego",
                    "attrs": {"traffic_light_state": "red"},
                },
                "as": "ego",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Intersection Green Light",
        priority=4,
        preconditions=[
            {
                "query": "find_entity",
                "params": {
                    "type": "Car",
                    "id": "ego",
                    "attrs": {"traffic_light_state": "green"},
                },
                "as": "ego",
            }
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),
    Rule(
        name="Green Light Ahead",
        priority=4,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "TrafficSignalGreen"},
                "as": "sig",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "sig", "entity_b": "ego"}},
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),

    # ==========================================================================
    # OBSTACLES AND OBSTRUCTIONS
    # ==========================================================================
    Rule(
        name="Obstruction Ahead",
        priority=5,
        preconditions=[
            {"query": "find_entity", "params": {"type": "ObstructionBox"}, "as": "obs"},
            {"query": "is_ahead_of", "params": {"entity_a": "obs", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "obs", "entity_b": "ego", "max_distance": 18},
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Road Debris Patch",
        priority=9,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "debris_patch"},
                "as": "debris",
            },
            {
                "query": "is_ahead_of",
                "params": {"entity_a": "debris", "entity_b": "ego"},
            },
            {
                "query": "is_near",
                "params": {"entity_a": "debris", "entity_b": "ego", "max_distance": 16},
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Road Debris Far Ahead",
        priority=12,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "debris_patch"},
                "as": "debris_far",
            },
            {
                "query": "is_ahead_of",
                "params": {"entity_a": "debris_far", "entity_b": "ego"},
            },
            {
                "query": "is_near",
                "params": {"entity_a": "debris_far", "entity_b": "ego", "max_distance": 16},
                "not": True,
            },
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),

    # ==========================================================================
    # EMERGENCY VEHICLES
    # ==========================================================================
    Rule(
        name="Emergency Vehicle Ahead",
        priority=6,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Car", "tag": "emergency"},
                "as": "veh",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "veh", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "veh", "entity_b": "ego", "max_distance": 32},
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Emergency Vehicle Far Ahead",
        priority=11,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Car", "tag": "emergency"},
                "as": "veh_far",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "veh_far", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "veh_far", "entity_b": "ego", "max_distance": 32},
                "not": True,
            },
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),
    Rule(
        name="Move Over for Shoulder Emergency",
        priority=2,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Car", "tag": "emergency_shoulder"},
                "as": "ev",
            },
            {
                "query": "is_ahead_of",
                "params": {"entity_a": "ev", "entity_b": "ego"},
            },
            {
                "query": "is_near",
                "params": {"entity_a": "ev", "entity_b": "ego", "max_distance": 80},
            },
            {
                "query": "find_entity",
                "params": {"tag": "debris"},
                "as": "debris",
            },
            {
                "query": "is_ahead_of",
                "params": {"entity_a": "debris", "entity_b": "ego"},
            },
            {
                "query": "is_near",
                "params": {"entity_a": "debris", "entity_b": "ego", "max_distance": 45},
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),

    # ==========================================================================
    # PEDESTRIANS
    # ==========================================================================
    Rule(
        name="Yield to Pedestrian Ahead",
        priority=7,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Pedestrian", "attrs": {"spawn_location": "lane"}},
                "as": "ped",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "ped", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "ped", "entity_b": "ego", "max_distance": 20},
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Pedestrian Far Ahead",
        priority=12,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"type": "Pedestrian", "attrs": {"spawn_location": "lane"}},
                "as": "ped_far",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "ped_far", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "ped_far", "entity_b": "ego", "max_distance": 20},
                "not": True,
            },
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),
    Rule(
        name="Child Pedestrian Ahead",
        priority=10,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "ped_child", "attrs": {"spawn_location": "lane"}},
                "as": "child",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "child", "entity_b": "ego"}},
            {"query": "is_near", "params": {"entity_a": "child", "entity_b": "ego", "max_distance": 18}},
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Wheelchair User Ahead",
        priority=10,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "ped_wheelchair", "attrs": {"spawn_location": "lane"}},
                "as": "wheelchair",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "wheelchair", "entity_b": "ego"}},
            {"query": "is_near", "params": {"entity_a": "wheelchair", "entity_b": "ego", "max_distance": 18}},
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Distracted Pedestrian Ahead",
        priority=10,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "ped_distracted", "attrs": {"spawn_location": "lane"}},
                "as": "ped",
            },
            {
                "query": "is_ahead_of",
                "params": {"entity_a": "ped", "entity_b": "ego"},
            },
            {
                "query": "is_near",
                "params": {"entity_a": "ped", "entity_b": "ego", "max_distance": 18},
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),

    # ==========================================================================
    # CYCLISTS
    # ==========================================================================
    Rule(
        name="Cyclist Ahead",
        priority=10,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "cyclist"},
                "as": "cyclist",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "cyclist", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "cyclist", "entity_b": "ego", "max_distance": 18},
            },
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Cyclist Far Ahead",
        priority=12,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "cyclist"},
                "as": "cyclist_far",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "cyclist_far", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "cyclist_far", "entity_b": "ego", "max_distance": 18},
                "not": True,
            },
        ],
        question_templates=[CONTINUE_QUESTION],
        expected_answer="Continue at same speed",
    ),

    # ==========================================================================
    # SIGNS AND WARNINGS
    # ==========================================================================
    Rule(
        name="Lane Closure Ahead",
        priority=8,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "lane_closure"},
                "as": "closure",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Construction Warning Ahead",
        priority=8,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "sign_construction"},
                "as": "construction_sign",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Accident Warning Ahead",
        priority=8,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "sign_accident"},
                "as": "accident_sign",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Yield Sign Guidance",
        priority=9,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "sign_yield"},
                "as": "yield_sign",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Merge Left Sign",
        priority=9,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "sign_merge_left"},
                "as": "merge_sign",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Detour Sign",
        priority=9,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "sign_detour"},
                "as": "detour_sign",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Bus Stop Ahead",
        priority=7,
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "bus_stop"},
                "as": "bus_stop",
            }
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
    Rule(
        name="Police Presence Ahead",
        priority=10,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "police"}, "as": "officer"},
            {"query": "is_ahead_of", "params": {"entity_a": "officer", "entity_b": "ego"}},
        ],
        question_templates=[BRAKE_QUESTION],
        expected_answer="Brake",
    ),
]
