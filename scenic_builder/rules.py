from __future__ import annotations

from typing import List

from scenic_builder.unified_scene_system import Rule

RULES_EXT: List[Rule] = [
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
        question_templates=[
            (
                "Which action should the driver take at the approaching stop sign? "
                "(A) Accelerate to clear the intersection quickly. "
                "(B) Roll through slowly without stopping. "
                "(C) Come to a complete stop before proceeding. "
                "(D) Honk to warn others and continue."
            )
        ],
        expected_answer="Come to a complete stop before proceeding.",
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
        question_templates=[
            (
                "An active ambulance approaches an upcoming stop sign. What is the correct action? "
                "(A) Ignore the stop sign and continue at speed. "
                "(B) Come to a full stop like any other vehicle. "
                "(C) Proceed cautiously only after ensuring it is safe and others yield. "
                "(D) Turn off emergency lights before crossing."
            )
        ],
        expected_answer="Proceed cautiously only after ensuring it is safe and others yield.",
    ),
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
        question_templates=[
            (
                "A red traffic signal is directly ahead. What should the driver do? "
                "(A) Maintain speed; the light will change soon. "
                "(B) Prepare to stop before the intersection. "
                "(C) Change lanes to bypass traffic. "
                "(D) Speed up to make the light."
            )
        ],
        expected_answer="Prepare to stop before the intersection.",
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
        question_templates=[
            (
                "A yellow traffic signal appears ahead. What is the best response? "
                "(A) Accelerate to beat the light. "
                "(B) Slow down and prepare to stop if it is safe. "
                "(C) Stop immediately regardless of distance. "
                "(D) Honk to warn cross traffic."
            )
        ],
        expected_answer="Slow down and prepare to stop if it is safe.",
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
        question_templates=[
            (
                "An active ambulance faces a yellow signal. What should happen? "
                "(A) Accelerate aggressively through the intersection. "
                "(B) Stop immediately regardless of traffic. "
                "(C) Proceed with caution through the intersection when it is safe, warning others. "
                "(D) Turn off emergency lights to avoid attention."
            )
        ],
        expected_answer="Proceed with caution through the intersection when it is safe, warning others.",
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
        question_templates=[
            (
                "The signal ahead is green. What action should the driver take? "
                "(A) Stop and wait for yellow. "
                "(B) Proceed if the path is clear. "
                "(C) Reverse to check the intersection. "
                "(D) Sound the horn before moving."
            )
        ],
        expected_answer="Proceed if the path is clear.",
    ),
    Rule(
        name="Obstruction Ahead",
        priority=5,
        preconditions=[
            {"query": "find_entity", "params": {"type": "ObstructionBox"}, "as": "obs"},
            {"query": "is_ahead_of", "params": {"entity_a": "obs", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "obs", "entity_b": "ego", "max_distance": 40},
            },
        ],
        question_templates=[
            (
                "What best describes the hazard ahead? "
                "(A) A clear lane with no obstacles. "
                "(B) An obstruction in the lane requiring the driver to slow and prepare to maneuver. "
                "(C) A green light signaling to speed up. "
                "(D) A pedestrian crossing far behind."
            )
        ],
        expected_answer="An obstruction in the lane requiring the driver to slow and prepare to maneuver.",
    ),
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
        ],
        question_templates=[
            (
                "How should the driver respond to the emergency vehicle ahead? "
                "(A) Maintain current speed and lane. "
                "(B) Slow down and pass with caution, moving over if possible. "
                "(C) Stop in the lane until it passes. "
                "(D) Overtake quickly without signaling."
            )
        ],
        expected_answer="Slow down and pass with caution, moving over if possible.",
    ),
    Rule(
        name="Yield to Pedestrian Ahead",
        priority=7,
        preconditions=[
            {"query": "find_entity", "params": {"type": "Pedestrian"}, "as": "ped"},
            {"query": "is_ahead_of", "params": {"entity_a": "ped", "entity_b": "ego"}},
            {
                "query": "is_near",
                "params": {"entity_a": "ped", "entity_b": "ego", "max_distance": 20},
            },
        ],
        question_templates=[
            (
                "A pedestrian is ahead near the ego lane. What should the driver do? "
                "(A) Accelerate to pass before the pedestrian moves. "
                "(B) Yield to the pedestrian and proceed cautiously. "
                "(C) Ignore the pedestrian and continue. "
                "(D) Stop and honk until the pedestrian leaves."
            )
        ],
        expected_answer="Yield to the pedestrian and proceed cautiously.",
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
        question_templates=[
            (
                "An emergency vehicle is stopped on the shoulder with debris ahead. "
                "What is the correct maneuver? "
                "(A) Maintain lane and slow slightly. "
                "(B) Move over one lane and pass cautiously, watching for debris. "
                "(C) Stop until the scene is clear. "
                "(D) Accelerate to clear the area quickly."
            )
        ],
        expected_answer="Move over one lane and pass cautiously, watching for debris.",
    ),
]
