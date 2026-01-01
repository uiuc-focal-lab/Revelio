"""Tests for core SceneIR data structures."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scenic_builder"))

from scenic_builder.unified_scene_system import SceneIR, Entity, RelSpec, Range


class TestEntity:
    def test_entity_creation(self):
        entity = Entity(id="test1", cls="Car")
        assert entity.id == "test1"
        assert entity.cls == "Car"
        assert entity.attrs == {}
        assert entity.tags == set()

    def test_entity_with_attrs(self):
        entity = Entity(
            id="ped1",
            cls="Pedestrian",
            attrs={"speed": 1.5, "color": "red"},
            tags={"pedestrian", "npc"},
        )
        assert entity.attrs["speed"] == 1.5
        assert "pedestrian" in entity.tags


class TestSceneIR:
    def test_empty_ir(self):
        ir = SceneIR()
        assert len(ir.entities) == 0
        assert len(ir.constraints) == 0

    def test_add_entity(self):
        ir = SceneIR()
        entity = Entity(id="ego", cls="Car")
        ir.add_entity(entity)
        assert "ego" in ir.entities
        assert ir.entities["ego"].cls == "Car"

    def test_add_entity_with_pos(self):
        ir = SceneIR()
        ir.add_entity(Entity(id="ego", cls="Car"))

        rel = RelSpec(anchor="ego", op="ahead_of", params={"distance": 5})
        ir.add_entity(Entity(id="ped1", cls="Pedestrian", pos=rel))

        assert ir.entities["ped1"].pos.anchor == "ego"
        assert ir.entities["ped1"].pos.op == "ahead_of"


class TestRange:
    def test_range_creation(self):
        r = Range(1.0, 5.0)
        assert r.min == 1.0
        assert r.max == 5.0

    def test_range_invalid(self):
        try:
            Range(5.0, 1.0)  # min > max should raise
            assert False, "Should have raised ValueError"
        except ValueError:
            pass  # Expected


if __name__ == "__main__":
    # Run tests manually
    print("Testing Entity...")
    t = TestEntity()
    t.test_entity_creation()
    t.test_entity_with_attrs()
    print("  OK")

    print("Testing SceneIR...")
    t = TestSceneIR()
    t.test_empty_ir()
    t.test_add_entity()
    t.test_add_entity_with_pos()
    print("  OK")

    print("Testing Range...")
    t = TestRange()
    t.test_range_creation()
    t.test_range_invalid()
    print("  OK")

    print("\nAll tests passed!")
