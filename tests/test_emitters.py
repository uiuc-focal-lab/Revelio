"""Tests for ScenicEmitter and TabletopEmitter output format."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scenic_builder"))

from scenic_builder.unified_scene_system import SceneIR, Entity, RelSpec, Range, CapabilitySet
from scenic_builder.scenic_emitter import ScenicEmitter
from scenic_builder.tabletop_emitter import TabletopEmitter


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


def make_tabletop_ir() -> SceneIR:
    """Create a minimal tabletop scene IR."""
    ir = SceneIR()
    ir.entities["table"] = Entity(
        id="table",
        cls="table",
        attrs={"color": "brown", "shape": "rectangular"},
    )
    ir.entities["cup1"] = Entity(
        id="cup1",
        cls="cup",
        pos=RelSpec(anchor="table", op="on_surface", params={}),
        attrs={"color": "red"},
    )
    return ir


class TestScenicEmitter:
    def test_emits_valid_scenic_code(self):
        ir = make_driving_ir()
        cap = CapabilitySet()
        emitter = ScenicEmitter(capabilities=cap)

        result = emitter.lower_and_render(ir)

        # Should produce non-empty output
        assert result.artifact is not None
        assert len(result.artifact) > 0

        # Should contain Scenic keywords
        assert "ego" in result.artifact.lower() or "Car" in result.artifact

    def test_handles_empty_ir(self):
        ir = SceneIR()
        cap = CapabilitySet()
        emitter = ScenicEmitter(capabilities=cap)

        result = emitter.lower_and_render(ir)

        # Should not crash on empty IR
        assert result is not None


class TestTabletopEmitter:
    def test_emits_text_description(self):
        ir = make_tabletop_ir()
        emitter = TabletopEmitter()

        result = emitter.lower_and_render(ir)

        # Should produce text description
        assert result.artifact is not None
        assert len(result.artifact) > 0

        # Should mention the objects
        artifact_lower = result.artifact.lower()
        assert "table" in artifact_lower or "cup" in artifact_lower

    def test_handles_empty_ir(self):
        ir = SceneIR()
        emitter = TabletopEmitter()

        result = emitter.lower_and_render(ir)

        # Should not crash
        assert result is not None


if __name__ == "__main__":
    # Run tests manually
    print("Testing ScenicEmitter...")
    t = TestScenicEmitter()
    t.test_emits_valid_scenic_code()
    t.test_handles_empty_ir()
    print("  OK")

    print("Testing TabletopEmitter...")
    t = TestTabletopEmitter()
    t.test_emits_text_description()
    t.test_handles_empty_ir()
    print("  OK")

    print("\nAll tests passed!")
