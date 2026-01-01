#!/usr/bin/env python
"""
Driving (Scenic/CARLA) VLM Evaluation Experiment

Usage:
    uvicorn scenic_eval.server:app --port 8000  # Start server
    python examples/run_driving_experiment.py --max-iterations 20
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.driving_concepts import (
    BusStopAhead,
    ChainBarrierSegment,
    ChildPedestrianAhead,
    CyclistAhead,
    FallenCargoAhead,
    GarbageBinCluster,
    LaneClosureAhead,
    PedestrianAheadOffRoad,
    PedestrianAheadOnRoad,
    PedestrianDistracted,
    PolicePedestrianAhead,
    RoadDebrisPatch,
    TownPreset,
    TrafficLightGreenAtIntersection,
    TrafficLightRedAtIntersection,
    TrafficSignDetour,
    TrafficSignMergeLeft,
    TrafficSignYield,
    WeatherPreset,
    WeatherTime,
    WheelchairPedestrianAhead,
)
from scenic_builder.driving_rules import RULES_EXT
from scenic_builder.scenic_emitter import ScenicEmitter
from scenic_builder.unified_scene_system import Range
from scenic_builder import ExperimentRunner, ServerConfig, SearchConfig, VerificationConfig


def get_driving_concepts():
    """Get a list of driving/CARLA concept instances."""
    concepts = []

    # Town presets
    for town in ["Town01", "Town02", "Town03", "Town04", "Town05"]:
        concepts.append(TownPreset(id=f"town_{town.lower()}", name=f"Use {town}", town=town))

    # Weather/time combinations
    concepts.extend([
        WeatherTime(id="weather_clear_day", name="Clear day", weather="clear", time_of_day="day"),
        WeatherTime(id="weather_overcast_day", name="Overcast day", weather="overcast", time_of_day="day"),
        WeatherTime(id="weather_rainy_dusk", name="Rainy dusk", weather="rain", time_of_day="dusk"),
    ])

    # Weather presets
    for preset in ["ClearNoon", "CloudyNoon", "WetNoon", "HardRainNoon", "ClearSunset"]:
        concepts.append(WeatherPreset(id=f"preset_{preset.lower()}", name=f"Preset {preset}", preset=preset))

    # Scene concepts
    concepts.extend([
        LaneClosureAhead(id="lane_closure", name="Lane closure"),
        FallenCargoAhead(id="fallen_cargo_near", name="Barrier", distance=Range(1, 7)),
        ChainBarrierSegment(id="chain_barrier", name="Chain barrier"),
        BusStopAhead(id="bus_stop", name="Bus stop"),
        GarbageBinCluster(id="garbage_bin", name="Garbage bin"),
        RoadDebrisPatch(id="debris_near", name="Road debris", distance=Range(1, 7)),
        TrafficSignDetour(id="sign_detour", name="Detour sign"),
        TrafficSignMergeLeft(id="sign_merge_left", name="Merge left sign"),
        TrafficSignYield(id="sign_yield", name="Yield sign"),
        TrafficLightRedAtIntersection(id="light_red", name="Red light", min_distance=10, max_distance=15),
        TrafficLightGreenAtIntersection(id="light_green", name="Green light", min_distance=10, max_distance=15),
        CyclistAhead(id="cyclist_near", name="Cyclist ahead", distance=Range(1, 7)),
        PedestrianAheadOnRoad(id="ped_on_road_near", name="Pedestrian ahead", distance=Range(1, 7)),
        PedestrianAheadOffRoad(id="ped_off_road_near", name="Pedestrian off road", distance=Range(1, 7)),
        PedestrianDistracted(id="ped_distracted_near", name="Distracted pedestrian", distance=Range(1, 7)),
        ChildPedestrianAhead(id="child_ped_near", name="Child pedestrian", distance=Range(1, 7)),
        PolicePedestrianAhead(id="police_ped_near", name="Police pedestrian", distance=Range(1, 7)),
        WheelchairPedestrianAhead(id="wheelchair_ped_near", name="Wheelchair pedestrian", distance=Range(1, 7)),
    ])

    return concepts


def main():
    parser = argparse.ArgumentParser(description="Run driving VLM experiment")
    parser.add_argument("--endpoint", default="http://localhost:8000/run_scenic_eval")
    parser.add_argument("--model", default="google/gemma-3-4b-it")
    parser.add_argument("--algorithm", choices=["beam", "random"], default="beam")
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--no-verification", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Components (explicit wiring)
    concepts = get_driving_concepts()
    rules = RULES_EXT
    emitter = ScenicEmitter()

    server_config = ServerConfig(
        endpoint=args.endpoint,
        backend="carla",
        llm_name=f"hf:{args.model}" if not args.model.startswith("hf:") else args.model,
    )
    search_config = SearchConfig(
        max_iterations=args.max_iterations,
        n_samples=args.n_samples,
        seed=args.seed,
    )
    verification_config = VerificationConfig(enabled=not args.no_verification)

    print(f"\nConcepts: {len(concepts)} | Rules: {len(rules)} | Algo: {args.algorithm}\n")

    runner = ExperimentRunner(
        concepts=concepts,
        rules=rules,
        emitter=emitter,
        server_config=server_config,
        search_config=search_config,
        verification_config=verification_config,
        algorithm=args.algorithm,
    )
    result = runner.run()

    # Results
    print(f"\n--- Results ({result.search_result.iterations} iterations) ---")

    if result.search_result.candidates:
        print("\nTop candidates:")
        for i, c in enumerate(result.search_result.candidates[:5], 1):
            print(f"  {i}. {c.mean_failure:.1%} - {c.proposal.concept_ids}")

    if result.verified_candidates:
        print(f"\nVerified ({len(result.verified_candidates)}):")
        for vc in result.verified_candidates[:3]:
            print(f"  {vc.mean_failure:.1%} (p={vc.p_value:.4f}) - {vc.proposal.concept_ids}")

    kb = result.knowledge_bank_summary
    if kb.get("top_vulnerabilities"):
        print("\nTop vulnerabilities:")
        for v in kb["top_vulnerabilities"][:3]:
            print(f"  {v['concept_id']}: {v['vulnerability']:.1%}")


if __name__ == "__main__":
    main()
