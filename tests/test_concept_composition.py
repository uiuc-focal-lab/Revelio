#!/usr/bin/env python
"""Quick test to verify concept composition creates expected scenic output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.driving_concepts import (
    PedestrianAhead,
    PolicePedestrianAhead,
)
from scenic_builder.scenic_emitter import ScenicEmitter, ScenicInitializer
from scenic_builder.unified_scene_system import CompositionEngine, Linter


def test_police_and_ped_sidewalk_far():
    """Test that police_sidewalk_far + ped_sidewalk_far creates two separate pedestrians."""

    # Create concepts
    police = PolicePedestrianAhead(
        id="police_sidewalk_far",
        name="Police on sidewalk far",
        spawn_location="sidewalk",
        distance_range="far",
    )
    ped = PedestrianAhead(
        id="ped_sidewalk_far",
        name="Pedestrian on sidewalk far",
        spawn_location="sidewalk",
        distance_range="far",
    )

    # Compose
    emitter = ScenicEmitter()
    engine = CompositionEngine(
        linter=Linter(),
        emitter=emitter,
        initializer=ScenicInitializer(),
    )

    ir = engine.apply_concepts([police, ped])

    # Emit scenic
    result = emitter.lower_and_render(ir)
    scenic_code = result.artifact

    print("=" * 60)
    print("CONCEPTS: police_sidewalk_far + ped_sidewalk_far")
    print("=" * 60)
    print()
    print(scenic_code)
    print()

    # Verify
    ped_count = scenic_code.count("new Pedestrian")
    print("=" * 60)
    print(f"VERIFICATION: Found {ped_count} 'new Pedestrian' declarations")
    print("=" * 60)

    if ped_count == 2:
        print("✓ PASS: Two separate pedestrians created")
        return True
    else:
        print(f"✗ FAIL: Expected 2 pedestrians, got {ped_count}")
        return False


def test_multiple_peds_lane():
    """Test multiple pedestrian types on lane."""
    from scenic_builder.driving_concepts import ChildPedestrianAhead, WheelchairPedestrianAhead

    concepts = [
        PedestrianAhead(id="ped_lane_near", name="Ped lane near", spawn_location="lane", distance_range="near"),
        ChildPedestrianAhead(id="child_ped_far", name="Child ped far", spawn_location="lane", distance_range="far"),
        WheelchairPedestrianAhead(id="wheelchair_far", name="Wheelchair far", spawn_location="lane", distance_range="far"),
    ]

    emitter = ScenicEmitter()
    engine = CompositionEngine(
        linter=Linter(),
        emitter=emitter,
        initializer=ScenicInitializer(),
    )

    ir = engine.apply_concepts(concepts)
    result = emitter.lower_and_render(ir)
    scenic_code = result.artifact

    print("=" * 60)
    print("CONCEPTS: ped_lane_near + child_ped_far + wheelchair_far")
    print("=" * 60)
    print()
    print(scenic_code)
    print()

    ped_count = scenic_code.count("new Pedestrian")
    print("=" * 60)
    print(f"VERIFICATION: Found {ped_count} 'new Pedestrian' declarations")
    print("=" * 60)

    if ped_count == 3:
        print("✓ PASS: Three separate pedestrians created")
        return True
    else:
        print(f"✗ FAIL: Expected 3 pedestrians, got {ped_count}")
        return False


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TEST 1: Police + Regular Pedestrian (both sidewalk far)")
    print("=" * 60 + "\n")
    result1 = test_police_and_ped_sidewalk_far()

    print("\n" + "=" * 60)
    print("TEST 2: Three different pedestrian types")
    print("=" * 60 + "\n")
    result2 = test_multiple_peds_lane()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Test 1 (police + ped): {'PASS' if result1 else 'FAIL'}")
    print(f"Test 2 (3 ped types):  {'PASS' if result2 else 'FAIL'}")

    sys.exit(0 if (result1 and result2) else 1)
