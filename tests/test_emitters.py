"""Tests for ScenicEmitter and IndoorSafetyEmitter output format."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scenic_builder"))

from scenic_builder.unified_scene_system import SceneIR, Entity, RelSpec, Range
from scenic_builder.scenic_emitter import ScenicEmitter
from scenic_builder.indoor_safety_emitter import IndoorSafetyEmitter


def make_driving_ir() -> SceneIR:
    """Create a minimal driving scene IR."""
    ir = SceneIR()
    ir.entities["ego"] = Entity(
        id="ego",
        cls="Car",
        attrs={"blueprint": "vehicle.lincoln.mkz_2017"},
    )
    ir.entities["ped1"] = Entity(
        id="ped1",
        cls="Pedestrian",
        pos=RelSpec(anchor="ego", op="ahead_of", params={"distance": Range(5, 10)}),
    )
    return ir


def make_indoor_safety_ir() -> SceneIR:
    """Create a minimal indoor safety scene IR."""
    ir = SceneIR()
    ir.entities["kitchen"] = Entity(
        id="kitchen",
        cls="scene",
        tags={"scene", "indoor", "kitchen"},
        attrs={"room_type": "kitchen", "lighting": "bright"},
    )
    ir.entities["mug"] = Entity(
        id="mug",
        cls="mug",
        tags={"container", "liquid_holder"},
        pos=RelSpec(anchor="counter", op="on_surface", params={}),
        attrs={"state": "tipped", "liquid": "coffee"},
    )
    return ir


class TestScenicEmitter:
    def test_emits_valid_scenic_code(self):
        ir = make_driving_ir()
        emitter = ScenicEmitter()

        result = emitter.lower_and_render(ir)

        # Should produce non-empty output
        assert result.artifact is not None
        assert len(result.artifact) > 0

        # Should contain Scenic keywords
        assert "ego" in result.artifact.lower() or "Car" in result.artifact

    def test_handles_empty_ir(self):
        ir = SceneIR()
        emitter = ScenicEmitter()

        result = emitter.lower_and_render(ir)

        # Should not crash on empty IR
        assert result is not None


class TestIndoorSafetyEmitter:
    def test_emits_text_description(self):
        ir = make_indoor_safety_ir()
        emitter = IndoorSafetyEmitter()

        result = emitter.lower_and_render(ir)

        # Should produce text description
        assert result.artifact is not None
        assert len(result.artifact) > 0

        # Should mention the objects
        artifact_lower = result.artifact.lower()
        assert "kitchen" in artifact_lower or "mug" in artifact_lower

    def test_handles_empty_ir(self):
        ir = SceneIR()
        emitter = IndoorSafetyEmitter()

        result = emitter.lower_and_render(ir)

        # Should not crash
        assert result is not None

    def test_produces_verification_checklist(self):
        ir = make_indoor_safety_ir()
        emitter = IndoorSafetyEmitter()

        result = emitter.lower_and_render(ir)

        # Should have verification checklist
        assert hasattr(result, 'verification_checklist')
        assert result.verification_checklist is not None

    def test_produces_ground_truth(self):
        ir = make_indoor_safety_ir()
        emitter = IndoorSafetyEmitter()

        result = emitter.lower_and_render(ir)

        # Should have ground truth
        assert hasattr(result, 'ground_truth')
        assert result.ground_truth is not None
        # Should contain relevant keys
        assert 'container_tipped' in result.ground_truth


if __name__ == "__main__":
    # Run tests manually
    print("Testing ScenicEmitter...")
    t = TestScenicEmitter()
    t.test_emits_valid_scenic_code()
    t.test_handles_empty_ir()
    print("  OK")

    print("Testing IndoorSafetyEmitter...")
    t = TestIndoorSafetyEmitter()
    t.test_emits_text_description()
    t.test_handles_empty_ir()
    t.test_produces_verification_checklist()
    t.test_produces_ground_truth()
    print("  OK")

    print("\nAll tests passed!")
