"""Tests for representative Concept classes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "scenic_builder"))

from scenic_builder.unified_scene_system import SceneIR, Entity, IRBuilder, CompositionEngine, Linter
from scenic_builder.driving_concepts import (
    WeatherPreset,
    ConeAhead,
    PedestrianAhead,
    PedestrianEntity,
    EmergencyVehicleAheadSimple,
)
from scenic_builder.scenic_emitter import ScenicEmitter, ScenicInitializer


def make_base_ir() -> SceneIR:
    """Create a minimal IR with just an ego vehicle."""
    ir = SceneIR()
    ir.entities["ego"] = Entity(id="ego", cls="Car", attrs={"blueprint": "vehicle.lincoln.mkz_2017"})
    return ir


def make_engine() -> CompositionEngine:
    """Create a CompositionEngine for testing."""
    return CompositionEngine(
        emitter=ScenicEmitter(),
        linter=Linter(),
        initializer=ScenicInitializer(),
    )


class TestWeatherPreset:
    def test_preconditions_pass(self):
        ir = make_base_ir()
        concept = WeatherPreset(id="weather1", name="Clear Weather", preset="ClearNoon")
        assert concept.preconditions(ir) is True

    def test_instantiate_adds_weather_config(self):
        ir = make_base_ir()
        concept = WeatherPreset(id="weather1", name="Rainy", preset="MidRainyNoon")
        engine = make_engine()

        result = engine.apply_concept(concept, ir)

        # Should have succeeded
        assert result.success is True
        # Should have added a WeatherConfig entity
        weather_entities = [e for e in ir.entities.values() if e.cls == "WeatherConfig"]
        assert len(weather_entities) == 1
        assert weather_entities[0].attrs["preset"] == "MidRainyNoon"


class TestPedestrianAhead:
    def test_instantiate_adds_pedestrian(self):
        ir = make_base_ir()
        concept = PedestrianAhead(id="ped1", name="Pedestrian Ahead")
        engine = make_engine()

        result = engine.apply_concept(concept, ir)

        # Should have succeeded
        assert result.success is True
        # Should have added a pedestrian
        peds = [e for e in ir.entities.values() if e.cls == "Pedestrian"]
        assert len(peds) == 1


class TestPedestrianEntity:
    """Tests for the new compositional PedestrianEntity concept."""

    def test_instantiate_adds_pedestrian(self):
        ir = make_base_ir()
        # Initialize IR with scene initializer to get next_creation_order
        initializer = ScenicInitializer()
        initializer.initialize_base_ir(ir)

        concept = PedestrianEntity(id="comp_ped")
        engine = make_engine()

        result = engine.apply_concept(concept, ir)

        # Should have succeeded
        assert result.success is True
        # Should have added a pedestrian
        peds = [e for e in ir.entities.values() if e.cls == "Pedestrian"]
        assert len(peds) == 1
        # Should have default tags
        assert "entity/pedestrian" in peds[0].tags


class TestEmergencyVehicleAheadSimple:
    def test_instantiate_adds_emergency_vehicle(self):
        ir = make_base_ir()
        concept = EmergencyVehicleAheadSimple(id="ev1", name="Emergency Vehicle")
        engine = make_engine()

        result = engine.apply_concept(concept, ir)

        # Should have succeeded
        assert result.success is True
        # Should have added an emergency vehicle (Car with lights on)
        cars = [e for e in ir.entities.values() if e.cls == "Car" and "emergency" in e.tags]
        assert len(cars) == 1


class TestConeAhead:
    def test_preconditions_max_cones(self):
        ir = make_base_ir()
        # Add 3 cones (max)
        for i in range(3):
            ir.entities[f"cone{i}"] = Entity(id=f"cone{i}", cls="Prop", tags={"cone"})

        concept = ConeAhead(id="cone_new", name="New Cone")
        # Should fail preconditions - already at max
        assert concept.preconditions(ir) is False

    def test_preconditions_under_max(self):
        ir = make_base_ir()
        # Add 1 cone
        ir.entities["cone1"] = Entity(id="cone1", cls="Prop", tags={"cone"})

        concept = ConeAhead(id="cone_new", name="New Cone")
        assert concept.preconditions(ir) is True


if __name__ == "__main__":
    # Run tests manually
    print("Testing WeatherPreset...")
    t = TestWeatherPreset()
    t.test_preconditions_pass()
    t.test_instantiate_adds_weather_config()
    print("  OK")

    print("Testing PedestrianAhead...")
    t = TestPedestrianAhead()
    t.test_instantiate_adds_pedestrian()
    print("  OK")

    print("Testing PedestrianEntity (compositional)...")
    t = TestPedestrianEntity()
    t.test_instantiate_adds_pedestrian()
    print("  OK")

    print("Testing EmergencyVehicleAheadSimple...")
    t = TestEmergencyVehicleAheadSimple()
    t.test_instantiate_adds_emergency_vehicle()
    print("  OK")

    print("Testing ConeAhead...")
    t = TestConeAhead()
    t.test_preconditions_max_cones()
    t.test_preconditions_under_max()
    print("  OK")

    print("\nAll tests passed!")
