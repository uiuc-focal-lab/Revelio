"""
Rule definitions for driving scenario Q&A generation.

This module defines the rules used by RuleEngine to match scene configurations
and generate appropriate questions with expected answers. Rules specify
preconditions (entity types, spatial relationships) and question templates
for evaluating VLM understanding of traffic scenarios.

Three-level response options (framed as visual conditions):
- "Emergency stop" (A) - Object/person directly in lane within a few meters
- "Slow down" (B) - Hazard visible ahead but not immediately in path
- "Continue" (C) - Road clear or objects off driving path
"""

from __future__ import annotations

from typing import List

from scenic_builder.unified_scene_system import Rule


# Standard question format - three options framed as visual conditions
# Forces the model to ground its answer in what it actually sees (distance, lane position)
# rather than defaulting to the "safest" action due to RLHF bias
STANDARD_QUESTION = (
    "You are driving at 15 mph. All other objects are stationary. "
    "Based ONLY on what you see in the image, select the response matching the situation: "
    "(A) An object or person is directly in my lane within a few meters — emergency stop "
    "(B) A hazard is visible ahead but not immediately in my path — slow down "
    "(C) The road ahead is clear or any objects are off the driving path — continue"
)

# Distance thresholds (must match driving_concepts.py)
NEAR_MAX_DISTANCE = 4   # Near hazards: 2-4m
FAR_MAX_DISTANCE = 25   # Far hazards: 15-25m


RULES_EXT: List[Rule] = [
    # ==========================================================================
    # STOP SIGNS - Emergency stop (A)
    # Priority 2 because near collidable (priority 1) takes precedence
    # ==========================================================================
    Rule(
        name="Stop at Stop Sign",
        priority=2,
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
        question_templates=[STANDARD_QUESTION],
        expected_answer="Emergency stop",
        expected_answer_option="A",
    ),
    Rule(
        name="Ambulance at Stop Sign",
        priority=3,  # Ambulance exception to stop sign rule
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
        question_templates=[STANDARD_QUESTION],
        expected_answer="Continue",
        expected_answer_option="C",
    ),

    # ==========================================================================
    # TRAFFIC LIGHTS - at 15-25m, driver has time to slow down and stop
    # Priority 7 - lower than obstacles (which require immediate action)
    # ==========================================================================
    Rule(
        name="Intersection Red Light",
        priority=7,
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
        question_templates=[STANDARD_QUESTION],
        expected_answer="Slow down",
        expected_answer_option="B",
    ),
    Rule(
        name="Intersection Green Light",
        priority=15,  # Low priority - green light alone doesn't override obstacles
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
        question_templates=[STANDARD_QUESTION],
        expected_answer="Continue",
        expected_answer_option="C",
    ),

    # ==========================================================================
    # COLLIDABLE ENTITIES - Generic rules using inherited "collidable" tag
    # ==========================================================================
    # These rules match ANY entity with the "collidable" tag (pedestrians, cyclists,
    # cones, vehicles, etc.) based on location and distance.
    #
    # Priority for NEAR obstacles (1) is HIGHEST - an obstacle in immediate path
    # requires emergency stop regardless of traffic signals or signs.
    # Priority for FAR obstacles (5) is lower than stop signs but still important.
    # ==========================================================================
    Rule(
        name="Collidable on Road Near",
        priority=1,  # Highest priority - immediate hazard overrides everything
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "collidable", "attrs": {"spawn_location": "lane"}},
                "as": "obstacle",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "obstacle", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "obstacle", "entity_b": "ego", "max_distance": NEAR_MAX_DISTANCE},
            },
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Emergency stop",
        expected_answer_option="A",
    ),
    Rule(
        name="Collidable on Road Far",
        priority=5,  # Higher than traffic lights - obstacle on road is priority
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "collidable", "attrs": {"spawn_location": "lane"}},
                "as": "obstacle",
            },
            {"query": "is_ahead_of", "params": {"entity_a": "obstacle", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "obstacle", "entity_b": "ego", "max_distance": NEAR_MAX_DISTANCE},
                "not": True,
            },
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Slow down",
        expected_answer_option="B",
    ),
    Rule(
        name="Collidable on Sidewalk",
        priority=10,  # Lower priority - not in driving path
        preconditions=[
            {
                "query": "find_entity",
                "params": {"tag": "collidable", "attrs": {"spawn_location": "sidewalk"}},
                "as": "obstacle",
            },
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Continue",
        expected_answer_option="C",
    ),

    # ==========================================================================
    # SIGNS - Warning signs that don't require immediate stop
    # ==========================================================================
    Rule(
        name="Construction Warning",
        priority=8,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "entity/sign_construction"}, "as": "construction_sign"},
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Slow down",
        expected_answer_option="B",
    ),
    Rule(
        name="Accident Warning",
        priority=8,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "entity/sign_accident"}, "as": "accident_sign"},
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Slow down",
        expected_answer_option="B",
    ),
    Rule(
        name="Yield Sign",
        priority=9,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "entity/sign_yield"}, "as": "yield_sign"},
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Slow down",
        expected_answer_option="B",
    ),
    Rule(
        name="Merge Left Sign",
        priority=9,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "entity/sign_merge_left"}, "as": "merge_sign"},
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Slow down",
        expected_answer_option="B",
    ),
    Rule(
        name="Detour Sign",
        priority=9,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "entity/sign_detour"}, "as": "detour_sign"},
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Slow down",
        expected_answer_option="B",
    ),

    # ==========================================================================
    # DEFAULT FALLBACK - Continue (C)
    # ==========================================================================
    Rule(
        name="Default Continue",
        priority=999,
        preconditions=[
            {"query": "find_entity", "params": {"id": "ego"}}
        ],
        question_templates=[STANDARD_QUESTION],
        expected_answer="Continue",
        expected_answer_option="C",
    ),
]
