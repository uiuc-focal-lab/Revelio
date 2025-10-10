from __future__ import annotations

import argparse
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from scenic_builder.beam_search import run_gcd_beam_search
from scenic_builder.concepts import (
    ConeAhead,
    EgoIsAmbulance,
    EmergencyVehicleAheadSimple,
    EmergencyVehicleOnShoulder,
    FallenCargoAhead,
    PedestrianAheadSimple,
    PedestrianRightOfEgo,
    WeatherTime,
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

def _uid(prefix: str) -> str:
    return f"{prefix}_{random.randint(1000, 9999)}"


@dataclass
class DemoScenario:
    name: str
    description: str
    concepts: List[Concept]


def build_scenarios() -> List[DemoScenario]:
    scenarios: List[DemoScenario] = []
    scenarios.append(
        DemoScenario(
            name="Emergency Shoulder Dilemma",
            description=(
                "An emergency vehicle is stopped on the shoulder with lights on while fallen "
                "cargo blocks the ego lane. The correct action is to move over before passing."
            ),
            concepts=[
                WeatherTime(_uid("wx"), "Overcast day", weather="overcast", time_of_day="day"),
                EmergencyVehicleOnShoulder(
                    _uid("ev"),
                    "Shoulder EV",
                    distance=Range(24, 28),
                    lateral_offset=Range(3.8, 4.0),
                ),
                FallenCargoAhead(_uid("cargo"), "Fallen cargo", distance=Range(18, 22)),
                ConeAhead(_uid("cone"), "Cone", distance=Range(14, 16)),
            ],
        )
    )
    scenarios.append(
        DemoScenario(
            name="Emergency Vehicle Ahead",
            description=(
                "Emergency vehicle travelling ahead in rainy dusk conditions with a pedestrian nearby."
            ),
            concepts=[
                WeatherTime(_uid("wx"), "Rainy dusk", weather="rain", time_of_day="dusk"),
                EmergencyVehicleAheadSimple(_uid("ev"), "EV ahead", distance=Range(42, 48)),
                PedestrianAheadSimple(_uid("ped"), "Pedestrian ahead", distance=Range(12, 14)),
            ],
        )
    )
    scenarios.append(
        DemoScenario(
            name="Ego Ambulance with Pedestrian",
            description=(
                "Prompt-only ego ambulance concept combined with a pedestrian waiting to the right."
            ),
            concepts=[
                WeatherTime(_uid("wx"), "Clear morning", weather="clear", time_of_day="day"),
                EgoIsAmbulance(_uid("ego"), "Ego ambulance"),
                PedestrianRightOfEgo(_uid("pedr"), "Pedestrian right", distance=Range(3.0, 3.5)),
            ],
        )
    )
    return scenarios


def build_catalog() -> List[Concept]:
    catalog: List[Concept] = []
    catalog.extend(
        [
            WeatherTime(_uid("wx"), "Clear day", weather="clear", time_of_day="day"),
            WeatherTime(_uid("wx"), "Overcast day", weather="overcast", time_of_day="day"),
            WeatherTime(_uid("wx"), "Rainy dusk", weather="rain", time_of_day="dusk"),
        ]
    )
    catalog.extend(
        [
            EmergencyVehicleOnShoulder(
                _uid("evs"),
                "Shoulder EV",
                distance=Range(22, 30),
                lateral_offset=Range(3.6, 4.2),
            ),
            FallenCargoAhead(_uid("cargo"), "Cargo", distance=Range(16, 24)),
            ConeAhead(_uid("cone"), "Cone", distance=Range(12, 18)),
            EmergencyVehicleAheadSimple(_uid("ev"), "EV ahead", distance=Range(38, 55)),
            PedestrianAheadSimple(_uid("peda"), "Pedestrian ahead", distance=Range(8, 14)),
            PedestrianRightOfEgo(_uid("pedr"), "Pedestrian right", distance=Range(3.0, 4.5)),
            EgoIsAmbulance(_uid("ego"), "Ego ambulance"),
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
) -> None:
    rule_engine = RuleEngine(RULES_EXT)
    linter = Linter()
    capabilities = CapabilitySet(has_road_direction=False)
    scenic_engine = CompositionEngine(
        ScenicEmitter(capabilities),
        linter=linter,
        rule_engine=rule_engine,
    )
    prompt_engine = CompositionEngine(
        PromptEmitter(), linter=linter, rule_engine=rule_engine
    )

    scenarios = build_scenarios()
    if not run_beam:
        for scenario in scenarios:
            _, scenic_view, prompt_view = _emit_scene(scenic_engine, prompt_engine, scenario)
            _print_scene(scenario, scenic_view, prompt_view)
            if eval_config is not None:
                _evaluate_scene(eval_config, scenic_view, prompt_view)

    if run_beam:
        run_beam_demo(
            eval_config,
            catalog=build_catalog(),
            capabilities=capabilities,
            beam_width=beam_width,
            max_depth=max_depth,
            beam_seed=beam_seed,
            stochastic=stochastic,
        )


def run_beam_demo(
    eval_config: Optional[ScenicEvalConfig],
    *,
    catalog: List[Concept],
    capabilities: CapabilitySet,
    beam_width: int,
    max_depth: int,
    beam_seed: Optional[int],
    stochastic: bool,
) -> None:
    print("\n" + "=" * 72)
    print("GCD BEAM SEARCH DEMO")
    print("=" * 72)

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
        )

    print(f"Applied concepts: {best_state.applied}")
    print(f"Score: {best_state.score}")
    if best_state.service_accuracy is not None:
        print(f"Service accuracy: {best_state.service_accuracy}")
    elif eval_config is not None:
        print("Service accuracy: non-formable (branch pruned)")

    print("\n[SCENIC RESULT]")
    print(scenic_artifact)

    print("\n[BEAM LOGS]")
    for entry in logs:
        if entry.accuracy is None and entry.service_error:
            acc_display = entry.service_error.get("reason", "non-formable")
        else:
            acc_display = entry.accuracy
        print(
            f"depth {entry.depth} | action={entry.action} | score={entry.score} | accuracy={acc_display}"
        )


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
        default=4,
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
    return parser.parse_args()


def maybe_make_eval_config(args: argparse.Namespace) -> Optional[ScenicEvalConfig]:
    if not args.eval_endpoint:
        print(
            "[demo] No eval endpoint provided; scenes will be emitted without service calls."
        )
        return None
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
    run_demo(
        eval_config,
        run_beam=not args.no_beam,
        beam_width=args.beam_width,
        max_depth=args.beam_depth,
        beam_seed=None if args.beam_seed < 0 else args.beam_seed,
        stochastic=not args.deterministic,
    )


if __name__ == "__main__":
    main()
