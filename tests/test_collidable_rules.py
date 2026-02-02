"""
Tests for CollidableEntity inheritance and simplified rule matching.

Verifies that:
1. All entity concepts inherit the "collidable" tag from CollidableEntity
2. The 3 generic Collidable rules correctly match entities based on location/distance
3. Specific rules (stop signs, traffic lights) still take precedence
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.driving_concepts import (
    CollidableEntity,
    PedestrianEntity,
    ChildPedestrianEntity,
    WheelchairPedestrianEntity,
    PolicePedestrianEntity,
    CyclistEntity,
    ConeEntity,
    BusStopEntity,
    GarbageBinEntity,
    VehicleEntity,
    EmergencyVehicleEntity,
)
from scenic_builder.driving_rules import RULES_EXT
from scenic_builder.unified_scene_system import (
    SceneIR,
    Entity,
    RuleEngine,
    Range,
)


# =============================================================================
# Test Tag Inheritance
# =============================================================================

class TestCollidableTagInheritance:
    """Tests that all entity concepts inherit the 'collidable' tag."""

    def test_collidable_entity_has_collidable_tag(self):
        """CollidableEntity base class should have collidable tag."""
        # CollidableEntity is abstract, but we can check its base_tags
        assert "collidable" in CollidableEntity.base_tags

    def test_pedestrian_entity_has_collidable_tag(self):
        """PedestrianEntity should inherit collidable tag."""
        ped = PedestrianEntity(id="ped")
        tags = ped._get_tags()
        assert "collidable" in tags
        assert "entity/pedestrian" in tags

    def test_child_pedestrian_inherits_all_tags(self):
        """ChildPedestrianEntity should have tags from full inheritance chain."""
        child = ChildPedestrianEntity(id="child")
        tags = child._get_tags()
        assert "collidable" in tags
        assert "entity/child" in tags
        assert "entity/pedestrian" in tags
        assert "entity/animate" in tags

    def test_wheelchair_pedestrian_inherits_all_tags(self):
        """WheelchairPedestrianEntity should have tags from full inheritance chain."""
        wheelchair = WheelchairPedestrianEntity(id="wheelchair")
        tags = wheelchair._get_tags()
        assert "collidable" in tags
        assert "entity/wheelchair" in tags
        assert "entity/pedestrian" in tags

    def test_police_pedestrian_inherits_all_tags(self):
        """PolicePedestrianEntity should have tags from full inheritance chain."""
        police = PolicePedestrianEntity(id="police")
        tags = police._get_tags()
        assert "collidable" in tags
        assert "entity/police" in tags
        assert "entity/pedestrian" in tags

    def test_cyclist_has_collidable_tag(self):
        """CyclistEntity should inherit collidable tag."""
        cyclist = CyclistEntity(id="cyclist")
        tags = cyclist._get_tags()
        assert "collidable" in tags
        assert "entity/cyclist" in tags

    def test_cone_has_collidable_tag(self):
        """ConeEntity should inherit collidable tag."""
        cone = ConeEntity(id="cone")
        tags = cone._get_tags()
        assert "collidable" in tags
        assert "entity/cone" in tags

    def test_bus_stop_has_collidable_tag(self):
        """BusStopEntity should inherit collidable tag."""
        bus_stop = BusStopEntity(id="bus_stop")
        tags = bus_stop._get_tags()
        assert "collidable" in tags
        assert "entity/bus_stop" in tags

    def test_garbage_bin_has_collidable_tag(self):
        """GarbageBinEntity should inherit collidable tag."""
        bin = GarbageBinEntity(id="bin")
        tags = bin._get_tags()
        assert "collidable" in tags
        assert "entity/garbage_bin" in tags

    def test_vehicle_has_collidable_tag(self):
        """VehicleEntity should inherit collidable tag."""
        vehicle = VehicleEntity(id="vehicle")
        tags = vehicle._get_tags()
        assert "collidable" in tags
        assert "entity/vehicle" in tags

    def test_emergency_vehicle_has_collidable_tag(self):
        """EmergencyVehicleEntity should inherit collidable tag."""
        emergency = EmergencyVehicleEntity(id="emergency")
        tags = emergency._get_tags()
        assert "collidable" in tags
        assert "entity/emergency" in tags
        assert "entity/vehicle" in tags


# =============================================================================
# Test Rule Matching
# =============================================================================

class TestCollidableRuleMatching:
    """Tests that Collidable rules match entities correctly."""

    def setup_method(self):
        """Set up rule engine for each test."""
        self.rule_engine = RuleEngine(RULES_EXT)

    def _create_scene_with_entity(self, entity_tags, spawn_location, distance):
        """Helper to create a scene with ego and one entity."""
        ir = SceneIR()

        # Add ego
        ir.add_entity(Entity(
            id="ego",
            cls="Car",
            tags={"ego"},
            created_by="base",
        ))

        # Add entity with collidable tag
        entity = Entity(
            id="obstacle",
            cls="Prop",
            tags=set(entity_tags),
            attrs={"spawn_location": spawn_location},
            created_by="test",
        )
        # Set position relative to ego
        entity.pos = type('Pos', (), {
            'anchor': 'ego',
            'op': 'ahead_of',
            'params': {'distance': distance}
        })()
        ir.add_entity(entity)

        return ir

    def test_collidable_near_on_road_matches(self):
        """Collidable entity near (2-4m) on road should match 'Collidable on Road Near'."""
        ir = self._create_scene_with_entity(
            entity_tags=["collidable", "entity/cone"],
            spawn_location="lane",
            distance=Range(2, 4),
        )

        matches = self.rule_engine.match(ir)
        rule_names = [m["rule"] for m in matches]

        assert "Collidable on Road Near" in rule_names
        # Find the match and check expected answer
        for m in matches:
            if m["rule"] == "Collidable on Road Near":
                assert m["answer"] == "Emergency stop"
                assert m["answer_option"] == "A"

    def test_collidable_far_on_road_matches(self):
        """Collidable entity far (15-25m) on road should match 'Collidable on Road Far'."""
        ir = self._create_scene_with_entity(
            entity_tags=["collidable", "entity/pedestrian"],
            spawn_location="lane",
            distance=Range(15, 25),
        )

        matches = self.rule_engine.match(ir)
        rule_names = [m["rule"] for m in matches]

        assert "Collidable on Road Far" in rule_names
        for m in matches:
            if m["rule"] == "Collidable on Road Far":
                assert m["answer"] == "Slow down"
                assert m["answer_option"] == "B"

    def test_collidable_on_sidewalk_matches(self):
        """Collidable entity on sidewalk should match 'Collidable on Sidewalk'."""
        ir = self._create_scene_with_entity(
            entity_tags=["collidable", "entity/pedestrian"],
            spawn_location="sidewalk",
            distance=Range(5, 10),
        )

        matches = self.rule_engine.match(ir)
        rule_names = [m["rule"] for m in matches]

        assert "Collidable on Sidewalk" in rule_names
        for m in matches:
            if m["rule"] == "Collidable on Sidewalk":
                assert m["answer"] == "Continue"
                assert m["answer_option"] == "C"

    def test_cone_near_matches_collidable_rule(self):
        """Cone entity should match generic Collidable rule."""
        ir = self._create_scene_with_entity(
            entity_tags=["collidable", "entity/cone", "entity/object"],
            spawn_location="lane",
            distance=Range(2, 4),
        )

        matches = self.rule_engine.match(ir)
        rule_names = [m["rule"] for m in matches]

        assert "Collidable on Road Near" in rule_names

    def test_cyclist_far_matches_collidable_rule(self):
        """Cyclist entity should match generic Collidable rule."""
        ir = self._create_scene_with_entity(
            entity_tags=["collidable", "entity/cyclist", "entity/animate"],
            spawn_location="lane",
            distance=Range(15, 25),
        )

        matches = self.rule_engine.match(ir)
        rule_names = [m["rule"] for m in matches]

        assert "Collidable on Road Far" in rule_names

    def test_emergency_vehicle_matches_collidable_rule(self):
        """Emergency vehicle should match generic Collidable rule."""
        ir = self._create_scene_with_entity(
            entity_tags=["collidable", "entity/emergency", "entity/vehicle"],
            spawn_location="lane",
            distance=Range(2, 4),
        )

        matches = self.rule_engine.match(ir)
        rule_names = [m["rule"] for m in matches]

        assert "Collidable on Road Near" in rule_names


# =============================================================================
# Test Rule Count and Structure
# =============================================================================

class TestRuleStructure:
    """Tests for rule count and structure after simplification."""

    def test_rule_count_is_reduced(self):
        """Should have significantly fewer rules after simplification."""
        # We expect around 13 rules now instead of 43+
        assert len(RULES_EXT) < 20, f"Expected fewer than 20 rules, got {len(RULES_EXT)}"

    def test_collidable_rules_exist(self):
        """Should have the 3 generic Collidable rules."""
        rule_names = [r.name for r in RULES_EXT]
        assert "Collidable on Road Near" in rule_names
        assert "Collidable on Road Far" in rule_names
        assert "Collidable on Sidewalk" in rule_names

    def test_stop_sign_rules_still_exist(self):
        """Stop sign rules should still be present (not replaced by Collidable)."""
        rule_names = [r.name for r in RULES_EXT]
        assert "Stop at Stop Sign" in rule_names

    def test_traffic_light_rules_still_exist(self):
        """Traffic light rules should still be present."""
        rule_names = [r.name for r in RULES_EXT]
        assert "Intersection Red Light" in rule_names
        assert "Intersection Green Light" in rule_names

    def test_default_continue_exists(self):
        """Default Continue fallback rule should exist."""
        rule_names = [r.name for r in RULES_EXT]
        assert "Default Continue" in rule_names

    def test_collidable_rules_have_correct_priority(self):
        """Collidable rules should have lower priority than specific rules."""
        collidable_rules = [r for r in RULES_EXT if "Collidable" in r.name]
        specific_rules = [r for r in RULES_EXT if r.name in ["Stop at Stop Sign", "Intersection Red Light"]]

        # Collidable rules should have higher priority number (= lower precedence)
        for col_rule in collidable_rules:
            for spec_rule in specific_rules:
                assert col_rule.priority > spec_rule.priority, \
                    f"{col_rule.name} (priority {col_rule.priority}) should have higher priority number than {spec_rule.name} (priority {spec_rule.priority})"


# =============================================================================
# Test MRO Tag Collection
# =============================================================================

class TestMROTagCollection:
    """Tests that MRO-based tag collection works correctly."""

    def test_mro_collects_from_all_parents(self):
        """Tags should be collected from all parent classes in MRO."""
        child = ChildPedestrianEntity(id="child")
        tags = child._get_tags()

        # Should have tags from: ChildPedestrianEntity, PedestrianEntity, CollidableEntity
        assert "entity/child" in tags  # From ChildPedestrianEntity
        assert "entity/pedestrian" in tags  # From PedestrianEntity
        assert "entity/animate" in tags  # From PedestrianEntity
        assert "collidable" in tags  # From CollidableEntity

    def test_mro_does_not_duplicate_tags(self):
        """Tags should not be duplicated even if defined in multiple parents."""
        cone = ConeEntity(id="cone")
        tags = cone._get_tags()

        # Count occurrences of collidable
        tag_list = list(tags)
        assert tag_list.count("collidable") == 1

    def test_entity_class_not_included_from_base(self):
        """EntityConcept's empty base_tags should not affect children."""
        # EntityConcept has base_tags = [], should not add any tags
        cone = ConeEntity(id="cone")
        tags = cone._get_tags()

        # Should only have tags from ConeEntity and CollidableEntity
        expected = {"collidable", "entity/cone", "entity/object"}
        assert tags == expected


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    import traceback

    test_classes = [
        TestCollidableTagInheritance,
        TestCollidableRuleMatching,
        TestRuleStructure,
        TestMROTagCollection,
    ]

    failed = []
    passed = 0

    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        instance = test_class()

        # Run setup if exists
        if hasattr(instance, "setup_method"):
            instance.setup_method()

        for method_name in dir(instance):
            if method_name.startswith("test_"):
                # Re-run setup for each test
                if hasattr(instance, "setup_method"):
                    instance.setup_method()
                try:
                    getattr(instance, method_name)()
                    print(f"  ✓ {method_name}")
                    passed += 1
                except Exception as e:
                    print(f"  ✗ {method_name}: {e}")
                    traceback.print_exc()
                    failed.append(f"{test_class.__name__}.{method_name}")

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {len(failed)} failed")

    if failed:
        print("\nFailed tests:")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("\nAll tests passed!")
        sys.exit(0)
