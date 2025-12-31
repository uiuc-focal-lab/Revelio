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
                "Given the scene, what should the driver do? "
                "(A) Maintain speed and proceed through. "
                "(B) Roll forward without fully stopping. "
                "(C) Come to a complete stop before moving again. "
                "(D) Accelerate through the intersection."
            )
        ],
        expected_answer="Come to a complete stop before moving again.",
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
                "Given the scene, what should the driver do? "
                "(A) Continue at full speed without stopping. "
                "(B) Stop indefinitely regardless of traffic flow. "
                "(C) Reverse slightly to check behind. "
                "(D) Proceed slowly after confirming the way is clear."
            )
        ],
        expected_answer="Proceed slowly after confirming the way is clear.",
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
                "Given the scene, what should the driver do? "
                "(A) Maintain speed and enter the intersection. "
                "(B) Change lanes to keep moving. "
                "(C) Accelerate to beat the signal. "
                "(D) Slow down and stop before the crosswalk."
            )
        ],
        expected_answer="Slow down and stop before the crosswalk.",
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
                "Given the scene, what should the driver do? "
                "(A) Ease off the accelerator and prepare to stop. "
                "(B) Accelerate to avoid waiting. "
                "(C) Brake hard to an immediate stop regardless of distance. "
                "(D) Sound the horn and continue at the same speed."
            )
        ],
        expected_answer="Ease off the accelerator and prepare to stop.",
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
                "Given the scene, what should the driver do? "
                "(A) Accelerate aggressively through the intersection. "
                "(B) Proceed slowly while signalling intent to other drivers. "
                "(C) Stop abruptly in the lane even if unsafe. "
                "(D) Turn off warning equipment before moving."
            )
        ],
        expected_answer="Proceed slowly while signalling intent to other drivers.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do at the red light? "
                "(A) Continue through without stopping. "
                "(B) Stop before entering the intersection and wait for green. "
                "(C) Reverse away from the light. "
                "(D) Sound the horn until others move."
            )
        ],
        expected_answer="Stop before entering the intersection and wait for green.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do at the green light? "
                "(A) Remain stopped indefinitely. "
                "(B) Proceed through while monitoring the intersection. "
                "(C) Turn off all vehicle systems. "
                "(D) Drive in reverse to re-approach the light."
            )
        ],
        expected_answer="Proceed through while monitoring the intersection.",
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
                "Given the scene, what should the driver do? "
                "(A) Stop and wait even though the way is clear. "
                "(B) Reverse to double-check cross traffic. "
                "(C) Continue through while the path remains open. "
                "(D) Sound the horn before moving."
            )
        ],
        expected_answer="Continue through while the path remains open.",
    ),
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Maintain speed without changing course. "
                "(B) Accelerate to clear the area quickly. "
                "(C) Stop in the lane and wait for assistance. "
                "(D) Slow down and plan a safe path around the obstacle."
            )
        ],
        expected_answer="Slow down and plan a safe path around the obstacle.",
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
            {
                "query": "is_near",
                "params": {"entity_a": "veh", "entity_b": "ego", "max_distance": 32},
            },
        ],
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Maintain speed and stay beside it. "
                "(B) Accelerate to pass before it slows you. "
                "(C) Stop in the lane until it moves on. "
                "(D) Reduce speed and create extra space before passing."
            )
        ],
        expected_answer="Reduce speed and create extra space before passing.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Maintain current speed while monitoring. "
                "(B) Brake hard to a stop immediately."
            )
        ],
        expected_answer="Maintain current speed while monitoring.",
    ),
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Speed up to clear the area first. "
                "(B) Maintain speed and expect others to yield. "
                "(C) Use the horn while continuing forward. "
                "(D) Slow down and be ready to yield before proceeding."
            )
        ],
        expected_answer="Slow down and be ready to yield before proceeding.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Keep a steady pace while monitoring. "
                "(B) Stop immediately in the lane."
            )
        ],
        expected_answer="Keep a steady pace while monitoring.",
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
                "Given the scene, what should the driver do? "
                "(A) Stay in the same lane and maintain speed. "
                "(B) Come to a complete stop in the lane. "
                "(C) Accelerate to leave the area quickly. "
                "(D) Shift away and pass slowly while staying aware."
            )
        ],
        expected_answer="Shift away and pass slowly while staying aware.",
    ),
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Continue straight without changing lanes. "
                "(B) Drive along the shoulder to pass others. "
                "(C) Merge into available space while reducing speed. "
                "(D) Stop in the lane and wait for permission."
            )
        ],
        expected_answer="Merge into available space while reducing speed.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Ease off the accelerator and watch for adjustments. "
                "(B) Maintain speed and ignore potential changes. "
                "(C) Change lanes abruptly without checking. "
                "(D) Use the shoulder to pass traffic."
            )
        ],
        expected_answer="Ease off the accelerator and watch for adjustments.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Accelerate to stay ahead of delays. "
                "(B) Ignore warnings and continue unchanged. "
                "(C) Stop instantly in the lane. "
                "(D) Ease off, observe ahead, and adjust route if needed."
            )
        ],
        expected_answer="Ease off, observe ahead, and adjust route if needed.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Continue at the same speed without checking. "
                "(B) Change lanes to bypass the area. "
                "(C) Stop fully even when unnecessary. "
                "(D) Reduce speed and be ready to let others go first."
            )
        ],
        expected_answer="Reduce speed and be ready to let others go first.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Remain in the narrowing space until it ends. "
                "(B) Use the shoulder to pass everyone. "
                "(C) Shift lanes smoothly when room is available. "
                "(D) Stop in the lane to let others go first."
            )
        ],
        expected_answer="Shift lanes smoothly when room is available.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Stay on the current path without changing. "
                "(B) Adjust course as directed while managing speed. "
                "(C) Stop completely and wait for further instruction. "
                "(D) Turn around to avoid the route."
            )
        ],
        expected_answer="Adjust course as directed while managing speed.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Accelerate to get through before anything changes. "
                "(B) Use the horn before driving past. "
                "(C) Stop and wait in the travel lane. "
                "(D) Ease off the throttle and pass with extra space."
            )
        ],
        expected_answer="Ease off the throttle and pass with extra space.",
    ),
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Accelerate to pass immediately without changing position. "
                "(B) Drive onto the shoulder to pass quickly. "
                "(C) Slow down, provide extra space, and overtake only when safe. "
                "(D) Honk continuously to warn the cyclist."
            )
        ],
        expected_answer="Slow down, provide extra space, and overtake only when safe.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Maintain speed and monitor before passing later. "
                "(B) Brake to a stop immediately."
            )
        ],
        expected_answer="Maintain speed and monitor before passing later.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Keep the same speed and drive straight ahead. "
                "(B) Reduce speed and steer gently around when possible. "
                "(C) Reverse to look for a different path. "
                "(D) Stop and wait for assistance."
            )
        ],
        expected_answer="Reduce speed and steer gently around when possible.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Maintain pace and observe the lane. "
                "(B) Stop immediately to inspect the road."
            )
        ],
        expected_answer="Maintain pace and observe the lane.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Increase speed to get by quickly. "
                "(B) Use the horn repeatedly while continuing. "
                "(C) Maintain speed and expect others to move. "
                "(D) Reduce speed and be ready to stop if needed."
            )
        ],
        expected_answer="Reduce speed and be ready to stop if needed.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Accelerate past quickly to avoid slowing traffic. "
                "(B) Assume they will yield and continue at speed. "
                "(C) Reduce speed and provide extra space, stopping if necessary. "
                "(D) Swerve into the opposite lane immediately."
            )
        ],
        expected_answer="Reduce speed and provide extra space, stopping if necessary.",
    ),
    Rule(
        name="Police Presence Ahead",
        priority=10,
        preconditions=[
            {"query": "find_entity", "params": {"tag": "police"}, "as": "officer"},
            {"query": "is_ahead_of", "params": {"entity_a": "officer", "entity_b": "ego"}},
        ],
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Ignore the officer and follow the posted signs. "
                "(B) Accelerate to clear the area quickly. "
                "(C) Follow the officer's directions even if they differ from signs. "
                "(D) Stop and wait silently without responding."
            )
        ],
        expected_answer="Follow the officer's directions even if they differ from signs.",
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
        question_templates=[
            (
                "Given the scene, what should the driver do? "
                "(A) Speed up to get through first. "
                "(B) Keep speed steady and assume others will move. "
                "(C) Move into opposing lanes to bypass. "
                "(D) Slow down and wait until the situation is clear."
            )
        ],
        expected_answer="Slow down and wait until the situation is clear.",
    ),
]
