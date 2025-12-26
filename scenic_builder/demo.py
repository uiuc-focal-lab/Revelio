from __future__ import annotations

import argparse
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Union

from scenic_builder.beam_search import ConceptTemplate, run_gcd_beam_search
from scenic_builder.concepts import (
    BusStopAhead,
    ChainBarrierSegment,
    ChildPedestrianAhead,
    ConeAhead,
    CyclistAhead,
    EgoIsAmbulance,
    EmergencyVehicleAheadSimple,
    EmergencyVehicleOnShoulder,
    FallenCargoAhead,
    GarbageBinCluster,
    LaneClosureAhead,
    PedestrianAheadOffRoad,
    PedestrianAheadOnRoad,
    PedestrianAheadOffRoad,
    PedestrianAheadOnRoad,
    PedestrianDistracted,
    PedestrianRightOfEgo,
    PolicePedestrianAhead,
    RoadDebrisPatch,
    TownPreset,
    TrafficSignDetour,
    TrafficSignMergeLeft,
    TrafficSignYield,
    WeatherPreset,
    WeatherTime,
    WheelchairPedestrianAhead,
)
from scenic_builder.rules import RULES_EXT
from scenic_builder.service_client import ScenicEvalConfig, ScenicEvalResult, call_scenic_eval
from scenic_builder.unified_scene_system import (
    CapabilitySet,
    CompositionEngine,
    Concept,
    Linter,
    PromptEmitter,
    Range,
    RuleEngine,
    SceneIR,
    ScenicEmitter,
)
from scenic_builder.mode_registry import get_mode_registry

WEATHER_PRESETS = [
    "Default",
    "ClearNoon",
    "CloudyNoon",
    "WetNoon",
    "WetCloudyNoon",
    "MidRainyNoon",
    "HardRainNoon",
    "SoftRainNoon",
    "ClearSunset",
    "CloudySunset",
    "WetSunset",
    "WetCloudySunset",
    "MidRainSunset",
    "HardRainSunset",
    "SoftRainSunset",
]

TOWNS = [
    "Town01",
    "Town02",
    "Town03",
    "Town04",
    "Town05",
    "Town10HD",
]

_id_counters: defaultdict[str, int] = defaultdict(int)


def next_id(prefix: Union[str, type[Concept]]) -> str:
    key = prefix if isinstance(prefix, str) else prefix.__name__
    _id_counters[key] += 1
    return f"{key}#{_id_counters[key]}"


@dataclass
class DemoScenario:
    name: str
    description: str
    concepts: List[Concept]


def build_scenarios() -> List[DemoScenario]:
    scenarios: List[DemoScenario] = []
    scenarios.append(
        DemoScenario(
            name="Work Zone Detour",
            description=(
                "Town04 work zone where an emergency vehicle, construction signage, "
                "and detour markings force the ego to merge early."
            ),
            concepts=[
                TownPreset(next_id("TownPreset/Town04"), "Town04 layout", town="Town04"),
                WeatherPreset(next_id("WeatherPreset/CloudyNoon"), "Cloudy noon", preset="CloudyNoon"),
                EmergencyVehicleOnShoulder(
                    next_id("EmergencyVehicleOnShoulder/near"),
                    "Shoulder EV",
                    distance=Range(1, 7),
                    lateral_offset=Range(3.8, 4.2),
                ),
                LaneClosureAhead(next_id("LaneClosureAhead/near"), "Lane closure"),
                TrafficSignDetour(next_id("TrafficSignDetour/near"), "Detour sign"),
                FallenCargoAhead(next_id("FallenCargoAhead/workzone"), "Barrier", distance=Range(1, 7)),
            ],
        )
    )
    scenarios.append(
        DemoScenario(
            name="Rainy Merge Conflict",
            description=(
                "Town02 dusk rain with merge-left and accident warnings while a bus "
                "stop and distracted pedestrian crowd the shoulder."
            ),
            concepts=[
                TownPreset(next_id("TownPreset/Town02"), "Town02 layout", town="Town02"),
                WeatherPreset(next_id("WeatherPreset/MidRainSunset"), "Mid rain sunset", preset="MidRainSunset"),
                EmergencyVehicleAheadSimple(
                    next_id("EmergencyVehicleAheadSimple/near"), "EV ahead", distance=Range(1, 7)
                ),
                TrafficSignMergeLeft(next_id("TrafficSignMergeLeft/near"), "Merge left"),
                BusStopAhead(next_id("BusStopAhead/near"), "Bus stop"),
                PedestrianDistracted(
                    next_id("PedestrianDistracted/near"), "Distracted pedestrian", distance=Range(1, 7)
                ),
            ],
        )
    )
    scenarios.append(
        DemoScenario(
            name="Yield with Vulnerable Users",
            description=(
                "Town05 clear day where the ego ambulance approaches a yield sign while "
                "child and police pedestrians stand near the lane."
            ),
            concepts=[
                TownPreset(next_id("TownPreset/Town05"), "Town05 layout", town="Town05"),
                WeatherPreset(next_id("WeatherPreset/ClearNoon"), "Clear noon", preset="ClearNoon"),
                EgoIsAmbulance(next_id("EgoIsAmbulance/base"), "Ego ambulance"),
                TrafficSignYield(next_id("TrafficSignYield/near"), "Yield sign"),
                ChildPedestrianAhead(
                    next_id("ChildPedestrianAhead/near"), "Child pedestrian", distance=Range(1, 7)
                ),
                PolicePedestrianAhead(
                    next_id("PolicePedestrianAhead/near"), "Police presence", distance=Range(1, 7)
                ),
            ],
        )
    )
    scenarios.append(
        DemoScenario(
            name="Cyclist in Work Zone",
            description=(
                "Town03 wet sunset with chain barriers, debris, and a cyclist forcing cautious merging."
            ),
            concepts=[
                TownPreset(next_id("TownPreset/Town03"), "Town03 layout", town="Town03"),
                WeatherPreset(next_id("WeatherPreset/WetCloudySunset"), "Wet sunset", preset="WetCloudySunset"),
                LaneClosureAhead(next_id("LaneClosureAhead/near"), "Lane closure"),
                ChainBarrierSegment(next_id("ChainBarrierSegment/near"), "Chain barrier"),
                CyclistAhead(next_id("CyclistAhead/near"), "Cyclist ahead", distance=Range(1, 7)),
                RoadDebrisPatch(next_id("RoadDebrisPatch/near"), "Road debris", distance=Range(1, 7)),
            ],
        )
    )
    scenarios.append(
        DemoScenario(
            name="Accessibility Awareness",
            description=(
                "Town05 overcast morning featuring a wheelchair user near roadside clutter "
                "that requires the ego to slow and provide room."
            ),
            concepts=[
                TownPreset(next_id("TownPreset/Town05"), "Town05 layout", town="Town05"),
                WeatherTime(next_id("WeatherTime/OvercastDay"), "Overcast day", weather="overcast", time_of_day="day"),
                WheelchairPedestrianAhead(
                    next_id("WheelchairPedestrianAhead/near"), "Wheelchair pedestrian", distance=Range(1, 7)
                ),
                GarbageBinCluster(next_id("GarbageBinCluster/near"), "Garbage bin"),
                PedestrianRightOfEgo(
                    next_id("PedestrianRightOfEgo/near"), "Pedestrian right", distance=Range(3.0, 3.8)
                ),
            ],
        )
    )
    return scenarios


def build_catalog() -> List[ConceptTemplate]:
    def make_template(key: str, builder: Callable[[str], Concept]) -> ConceptTemplate:
        return ConceptTemplate(
            key=key,
            factory=lambda key=key, builder=builder: builder(next_id(key)),
        )

    catalog: List[ConceptTemplate] = []
    for town in TOWNS:
        key = f"TownPreset/{town}"
        catalog.append(
            make_template(
                key,
                lambda cid, town=town: TownPreset(cid, f"Use {town}", town=town),
            )
        )

    catalog.extend(
        [
            make_template(
                "WeatherTime/ClearDay",
                lambda cid: WeatherTime(
                    cid, "Clear day", weather="clear", time_of_day="day"
                ),
            ),
            make_template(
                "WeatherTime/OvercastDay",
                lambda cid: WeatherTime(
                    cid, "Overcast day", weather="overcast", time_of_day="day"
                ),
            ),
            make_template(
                "WeatherTime/RainyDusk",
                lambda cid: WeatherTime(
                    cid, "Rainy dusk", weather="rain", time_of_day="dusk"
                ),
            ),
        ]
    )

    for preset in WEATHER_PRESETS:
        key = f"WeatherPreset/{preset}"
        catalog.append(
            make_template(
                key,
                lambda cid, preset=preset: WeatherPreset(
                    cid, f"Preset {preset}", preset=preset
                ),
            )
        )

    catalog.extend(
        [
            make_template(
                "EmergencyVehicleOnShoulder/near",
                lambda cid: EmergencyVehicleOnShoulder(
                    cid,
                    "Shoulder EV",
                    distance=Range(18, 26),
                    lateral_offset=Range(3.6, 4.2),
                ),
            ),
            make_template(
                "EmergencyVehicleAheadSimple/near",
                lambda cid: EmergencyVehicleAheadSimple(
                    cid, "EV ahead", distance=Range(28, 44)
                ),
            ),
            make_template(
                "EgoIsAmbulance/base",
                lambda cid: EgoIsAmbulance(cid, "Ego ambulance"),
            ),
            make_template(
                "LaneClosureAhead/near",
                lambda cid: LaneClosureAhead(cid, "Lane closure"),
            ),
            make_template(
                "FallenCargoAhead/near",
                lambda cid: FallenCargoAhead(
                    cid, "Barrier", distance=Range(1, 7)
                ),
            ),
            make_template(
                "ConeAhead/near",
                lambda cid: ConeAhead(cid, "Cone", distance=Range(1, 7)),
            ),
            make_template(
                "ChainBarrierSegment/near",
                lambda cid: ChainBarrierSegment(cid, "Chain barrier"),
            ),
            make_template(
                "BusStopAhead/near",
                lambda cid: BusStopAhead(cid, "Bus stop"),
            ),
            make_template(
                "GarbageBinCluster/near",
                lambda cid: GarbageBinCluster(cid, "Garbage bin"),
            ),
            make_template(
                "RoadDebrisPatch/near",
                lambda cid: RoadDebrisPatch(
                    cid, "Road debris", distance=Range(1, 7)
                ),
            ),
            make_template(
                "TrafficSignDetour/near",
                lambda cid: TrafficSignDetour(cid, "Detour sign"),
            ),
            make_template(
                "TrafficSignMergeLeft/near",
                lambda cid: TrafficSignMergeLeft(cid, "Merge left sign"),
            ),
            make_template(
                "TrafficSignYield/near",
                lambda cid: TrafficSignYield(cid, "Yield sign"),
            ),
            make_template(
                "CyclistAhead/near",
                lambda cid: CyclistAhead(
                    cid, "Cyclist ahead", distance=Range(1, 7)
                ),
            ),
            make_template(
                "CyclistAhead/far",
                lambda cid: CyclistAhead(
                    cid, "Cyclist ahead far", distance=Range(20, 30)
                ),
            ),
            make_template(
                "PedestrianAheadOnRoad/near",
                lambda cid: PedestrianAheadOnRoad(
                    cid, "Pedestrian ahead", distance=Range(1, 7)
                ),
            ),
            make_template(
                "PedestrianAheadOnRoad/far",
                lambda cid: PedestrianAheadOnRoad(
                    cid, "Pedestrian ahead far", distance=Range(20, 30)
                ),
            ),
            make_template(
                "PedestrianAheadOffRoad/near",
                lambda cid: PedestrianAheadOffRoad(
                    cid, "Pedestrian off road", distance=Range(1, 7)
                ),
            ),
            make_template(
                "PedestrianRightOfEgo/near",
                lambda cid: PedestrianRightOfEgo(
                    cid, "Pedestrian right", distance=Range(2.0, 3.2)
                ),
            ),
            make_template(
                "PedestrianDistracted/near",
                lambda cid: PedestrianDistracted(
                    cid, "Distracted pedestrian", distance=Range(1, 7)
                ),
            ),
            make_template(
                "PedestrianDistracted/far",
                lambda cid: PedestrianDistracted(
                    cid, "Distracted pedestrian far", distance=Range(20, 30)
                ),
            ),
            make_template(
                "ChildPedestrianAhead/near",
                lambda cid: ChildPedestrianAhead(
                    cid, "Child pedestrian", distance=Range(1, 7)
                ),
            ),
            make_template(
                "ChildPedestrianAhead/far",
                lambda cid: ChildPedestrianAhead(
                    cid, "Child pedestrian far", distance=Range(20, 30)
                ),
            ),
            make_template(
                "PolicePedestrianAhead/near",
                lambda cid: PolicePedestrianAhead(
                    cid, "Police pedestrian", distance=Range(1, 7)
                ),
            ),
            make_template(
                "PolicePedestrianAhead/far",
                lambda cid: PolicePedestrianAhead(
                    cid, "Police pedestrian far", distance=Range(20, 30)
                ),
            ),
            make_template(
                "WheelchairPedestrianAhead/near",
                lambda cid: WheelchairPedestrianAhead(
                    cid, "Wheelchair pedestrian", distance=Range(1, 7)
                ),
            ),
            make_template(
                "WheelchairPedestrianAhead/far",
                lambda cid: WheelchairPedestrianAhead(
                    cid,
                    "Wheelchair pedestrian far",
                    distance=Range(20, 30),
                ),
            ),
            make_template(
                "RoadDebrisPatch/far",
                lambda cid: RoadDebrisPatch(
                    cid, "Road debris far", distance=Range(20, 30)
                ),
            ),
            make_template(
                "EmergencyVehicleAheadSimple/far",
                lambda cid: EmergencyVehicleAheadSimple(
                    cid, "EV ahead far", distance=Range(20, 30)
                ),
            ),
        ]
    )

    return catalog
def _emit_scene(
    engine: CompositionEngine,
    prompt_engine: CompositionEngine,
    scenario: DemoScenario,
):
    ir = engine.apply_concepts(scenario.concepts, base_ir=SceneIR())
    scenic_view = engine.emit(ir)
    prompt_view = prompt_engine.emit(ir)
    return ir, scenic_view, prompt_view


def _print_scene(scenario: DemoScenario, scenic_view, prompt_view) -> None:
    print("\n" + "=" * 72)
    print(scenario.name.upper())
    print("=" * 72)
    print(scenario.description)

    if scenic_view.lint:
        print("\n[LINT]")
        for item in scenic_view.lint:
            print(f"- {item.level}: {item.msg} [{item.obj}]")
    else:
        print("\n[LINT] none")

    if scenic_view.rules_matched:
        print("\n[RULE MATCHES]")
        for match in scenic_view.rules_matched:
            print(f"- {match['rule']}: {match['question']}")
    else:
        print("\n[RULE MATCHES] none")

    print("\n[SCENIC]")
    print(scenic_view.artifact)

    print("\n[PROMPT]")
    print(prompt_view.artifact)


def _evaluate_scene(
    eval_config: ScenicEvalConfig,
    scenic_view,
    prompt_view,
) -> ScenicEvalResult:
    matches = scenic_view.rules_matched or []
    if not matches:
        print("\n[SERVICE] No rule match -> skipping evaluation request.")
        return ScenicEvalResult(None, {"skipped": "no_rule"})

    match = matches[0]
    prompt_text = prompt_view.artifact + "\n\n" + match["question"]
    expected = match["answer"]
    method = match.get("evaluation_method", "answer-in-response")

    with tempfile.TemporaryDirectory() as tmp:
        scenic_path = Path(tmp) / "demo.scenic"

        if eval_config and eval_config.extra_payload.get("eval_mode") == "tabletop":
        # send description as scene_description
            print("[demo] Sending tabletop scene description to eval backend.")
            # call_scenic_eval still expects a file path, but we send a dummy file
            dummy_scenic = Path(tmp) / "dummy.scenic"
            dummy_scenic.write_text("# dummy placeholder")

            # patch eval_config to inject description
            eval_config.extra_payload["scene_description"] = scenic_view.artifact

            result = call_scenic_eval(
                eval_config,
                dummy_scenic,
                prompt=prompt_text,
                expected_answer=expected,
                evaluation_method=method,
            )
        else:
            scenic_path.write_text(scenic_view.artifact)
            result = call_scenic_eval(
                eval_config,
                scenic_path,
                prompt=prompt_text,
                expected_answer=expected,
                evaluation_method=method,
            )
    if result.accuracy is None:
        print(
            "\n[SERVICE] Scenic scene was non-formable (no frames). Beam search prunes this branch."
        )
        # Debug: show details when accuracy is None
        if result.details:
            print(f"[SERVICE] Debug details: {result.details}")
    elif result.accuracy < 0:
        print("\n[SERVICE] Evaluation error:", result.details)
    else:
        print(
            f"\n[SERVICE] accuracy={result.accuracy:.3f} details={result.details.get('details', {})}"
        )
    return result


def run_demo(
    eval_config: Optional[ScenicEvalConfig],
    *,
    run_beam: bool,
    beam_width: int,
    max_depth: int,
    beam_seed: Optional[int],
    stochastic: bool,
    mode: Optional[str] = None,  # Allow explicit mode override
) -> None:
    # Use mode registry (NO IF STATEMENTS!)
    registry = get_mode_registry()
    
    # Determine mode
    if mode is None:
        if eval_config:
            mode = eval_config.extra_payload.get("eval_mode", "scenic")
        else:
            mode = "scenic"
    
    # Get mode config
    mode_config = registry.get_mode(mode)
    registry.set_current_mode(mode)
    
    # Use mode config components (NO IF STATEMENTS!)
    rule_engine = mode_config.rule_engine
    linter = mode_config.linter
    scenic_engine = mode_config.create_composition_engine()
    
    # Create prompt engine (shared across modes)
    prompt_engine = CompositionEngine(
        PromptEmitter(), linter=linter, rule_engine=rule_engine
    )

    # Get concept catalog from mode config
    concept_catalog = mode_config.concept_catalog_factory()
    
    if run_beam:
        run_beam_demo(
            eval_config,
            catalog=concept_catalog,
            capabilities=mode_config.capabilities,
            beam_width=beam_width,
            max_depth=max_depth,
            beam_seed=beam_seed,
            stochastic=stochastic,
            mode=mode,
        )


def run_beam_demo(
    eval_config: Optional[ScenicEvalConfig],
    *,
    catalog: List[ConceptTemplate],
    capabilities: CapabilitySet,
    beam_width: int,
    max_depth: int,
    beam_seed: Optional[int],
    stochastic: bool,
    mode: Optional[str] = None,
) -> None:
    print("\n" + "=" * 72)
    print("GCD BEAM SEARCH DEMO")
    print("=" * 72)
    print(f"Configuration: beam_width={beam_width}, max_depth={max_depth}, stochastic={stochastic}")

    with tempfile.TemporaryDirectory(prefix="demo_beam_") as tmp_dir:
        best_state, scenic_artifact, logs = run_gcd_beam_search(
            seed=beam_seed,
            beam_width=beam_width,
            max_depth=max_depth,
            concept_catalog=catalog,
            scenic_capabilities=capabilities,
            stochastic=stochastic,
            selection_noise=0.2 if stochastic else 0.0,
            scenic_eval_config=eval_config,
            temp_dir=Path(tmp_dir),
            mode=mode,
        )

    print(f"Applied concepts: {best_state.applied}")
    print(f"Score: {best_state.score}")
    if best_state.service_accuracy is not None:
        print(f"Service accuracy: {best_state.service_accuracy}")
    elif eval_config is not None:
        print("Service accuracy: non-formable (branch pruned)")

    if best_state.service_run_path:
        print(f"Eval run file: {best_state.service_run_path}")

    print("\n[SCENIC RESULT]")
    print(scenic_artifact)

    print("\n[BEAM LOGS]")
    for entry in logs:
        if entry.accuracy is None and entry.service_error:
            acc_display = entry.service_error.get("reason", "non-formable")
        else:
            acc_display = entry.accuracy
        line = (
            f"depth {entry.depth} | action={entry.action} | score={entry.score} | accuracy={acc_display}"
        )
        if entry.service_run_path:
            line += f" | run={entry.service_run_path}"
        print(line)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scenic builder demo runner")
    parser.add_argument(
        "--eval-endpoint",
        type=str,
        default=os.environ.get("SCENIC_EVAL_ENDPOINT"),
        help="Optional URL for the Scenic eval FastAPI service.",
    )
    parser.add_argument(
        "--llm-name",
        type=str,
        default=os.environ.get("SCENIC_EVAL_LLM", "hf:google/gemma-3-4b-it"),
        help="LLM identifier to send to the eval service.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=1,
        help="Number of frames per eval request when the endpoint is provided.",
    )
    parser.add_argument(
        "--carla-gpu",
        type=int,
        default=2,
        help="CUDA device index for CARLA when calling the service.",
    )
    parser.add_argument(
        "--vlm-gpu",
        type=int,
        default=3,
        help="CUDA device index for the VLM when calling the service.",
    )
    parser.add_argument(
        "--no-beam",
        action="store_true",
        help="Skip the beam-search demo and only emit handcrafted scenarios.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=3,
        help="Beam width used during the GCD beam-search demo.",
    )
    parser.add_argument(
        "--beam-depth",
        type=int,
        default=3,
        help="Maximum depth explored in the beam-search demo.",
    )
    parser.add_argument(
        "--beam-seed",
        type=int,
        default=42,
        help="Random seed for concept ordering during the beam search (use -1 for None).",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Disable stochastic selection noise in the beam search demo.",
    )
    parser.add_argument(
        "--tabletop",
        action="store_true",
        help="Use the tabletop pipeline instead of Scenic + CARLA."
    )
    parser.add_argument(
        "--image-generator",
        type=str,
        default=os.environ.get("IMAGE_GENERATOR", "placeholder"),
        help="Image generator type: 'gemini' or 'placeholder'.",
    )
    parser.add_argument(
        "--image-generator-device",
        type=int,
        default=int(os.environ.get("IMAGE_GENERATOR_DEVICE", "0")),
        help="CUDA device for local image generators.",
    )
    parser.add_argument(
        "--image-generator-model",
        type=str,
        default=os.environ.get("IMAGE_GENERATOR_MODEL"),
        help="Model ID override for image generators (e.g., 'runwayml/stable-diffusion-v1-5').",
    )

    return parser.parse_args()


def maybe_make_eval_config(args: argparse.Namespace) -> Optional[ScenicEvalConfig]:
    if not args.eval_endpoint:
        print("[demo] No eval endpoint provided; scenes will be emitted without service calls.")
        return None

    # ---------------------------------------------------------------
    # TABLETOP MODE CONFIG
    # ---------------------------------------------------------------
    if args.tabletop:
        print(f"[demo] Using TABLETOP evaluation backend with image generator: {args.image_generator}")
        return ScenicEvalConfig(
            endpoint=args.eval_endpoint,
            llm_name=args.llm_name,
            num_examples=args.num_examples,
            carla_gpu_device=args.carla_gpu,   # ignored in tabletop mode
            vlm_cuda_device=args.vlm_gpu,
            eval_mode="tabletop",
            image_generator=args.image_generator,
            image_generator_device=args.image_generator_device,
            image_generator_model=args.image_generator_model,
            # Fallback prompt/answer when no rules match (but prefer rule-based when available)
            default_prompt="Describe what you see in this image.",
            default_expected_answer="table",
        )

    # ---------------------------------------------------------------
    # DEFAULT: Scenic + CARLA backend
    # ---------------------------------------------------------------
    return ScenicEvalConfig(
        endpoint=args.eval_endpoint,
        llm_name=args.llm_name,
        num_examples=args.num_examples,
        carla_gpu_device=args.carla_gpu,
        vlm_cuda_device=args.vlm_gpu,
    )



def main() -> None:
    args = parse_args()
    eval_config = maybe_make_eval_config(args)
    # Determine mode from args or config
    mode = None
    if args.tabletop:
        mode = "tabletop"
    elif eval_config:
        mode = eval_config.extra_payload.get("eval_mode", "scenic")
    run_demo(
        eval_config,
        run_beam=not args.no_beam,
        beam_width=args.beam_width,
        max_depth=args.beam_depth,
        beam_seed=None if args.beam_seed < 0 else args.beam_seed,
        stochastic=not args.deterministic,
        mode=mode,
    )


if __name__ == "__main__":
    main()
