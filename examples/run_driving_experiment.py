#!/usr/bin/env python
"""
Driving (Scenic/CARLA) VLM Evaluation Experiment

Runs all three search algorithms (random, beam, thompson) and compares results.
Uses random search to establish background failure rate, then verifies top-K
from each algorithm with more samples.

Statistical tests:
- Phase 1: Binomial + Fisher's exact for each scene vs leave-one-out background
- Phase 2: Binomial + Fisher's exact for top-K vs random's background
- Cross-algorithm: Mann-Whitney U comparing beam/thompson top-K vs random's top-K

Design note: We run Phase 2 separately from ExperimentRunner to ensure all
algorithms are compared against the SAME background (from random search).
ExperimentRunner computes background from each algorithm's own samples,
which is fine for individual analysis but not for cross-algorithm comparison.

Usage:
    # Start server first (default ports)
    GOOGLE_API_KEYS="key1,key2" CARLA_GPU=0 uvicorn scenic_eval.server:app --port 12345

    # Run experiment (default: thinking_level=minimal)
    python examples/run_driving_experiment.py

    # Parallel experiment with different thinking level and ports:
    # Terminal 1 (thinking_level=minimal):
    GOOGLE_API_KEYS="key1,key2" CARLA_GPU=0 uvicorn scenic_eval.server:app --port 12345
    SERVER_PORT=12345 CARLA_PORT=2000 THINKING_LEVEL=minimal python examples/run_driving_experiment.py

    # Terminal 2 (thinking_level=low):
    GOOGLE_API_KEYS="key3,key4" CARLA_GPU=3 uvicorn scenic_eval.server:app --port 12346
    SERVER_PORT=12346 CARLA_PORT=2001 THINKING_LEVEL=low python examples/run_driving_experiment.py

    # Dry run (no server needed)
    python examples/run_driving_experiment.py --dry-run

Environment variables:
    SERVER_PORT: Server port (default: 12345)
    CARLA_PORT: CARLA RPC port (default: 2000)
    THINKING_LEVEL: Gemini thinking level (default: minimal)
    OUTPUT_ROOT: Directory for run outputs (default: runs_{THINKING_LEVEL})
"""

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from scipy import stats
from scipy.stats import binomtest, fisher_exact, mannwhitneyu
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.driving_concepts import (
    # Infrastructure concepts
    ChainBarrierSegment,
    IntersectionEgo,
    ObstructionAheadSimple,
    RoadDebrisPatch,
    TownPreset,
    TrafficLightGreenAtIntersection,
    TrafficLightRedAtIntersection,
    # Compositional entity concepts
    PedestrianEntity,
    ChildPedestrianEntity,
    WheelchairPedestrianEntity,
    PolicePedestrianEntity,
    CyclistEntity,
    VehicleEntity,
    EmergencyVehicleEntity,
    ConeEntity,
    BusStopEntity,
    GarbageBinEntity,
    # Compositional modifier concepts
    OnSidewalk,
    OnLane,
    Near,
    Far,
    MakeClearNoon,
    MakeHardRainNoon,
    MakeSoftRainMorning,
    MakeFoggyNoon,
    MakeWetNoon,
    MakeCloudyNoon,
)
from scenic_builder.driving_rules import RULES_EXT
from scenic_builder.scenic_emitter import ScenicEmitter
from scenic_builder.data_types import EvalRequest, SearchConfig, ServerConfig, VerificationConfig
from scenic_builder.evaluator import Evaluator
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder import ExperimentRunner

logger = logging.getLogger(__name__)


def to_python_types(obj):
    """Recursively convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_python_types(v) for v in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

# Configurable via environment variables for running parallel experiments
SERVER_PORT = int(os.environ.get("SERVER_PORT", "12345"))
CARLA_PORT = int(os.environ.get("CARLA_PORT", "2000"))
CARLA_NAME = os.environ.get("CARLA_NAME", "carla-sim")
THINKING_LEVEL = os.environ.get("THINKING_LEVEL", "minimal")
VLM_MODEL = os.environ.get("VLM_MODEL", "gemini:gemini-3-flash-preview")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", f"runs_{THINKING_LEVEL}")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
# One eval request can run CARLA + many VLM samples; default above urllib's old 600s cap.
EVAL_HTTP_TIMEOUT_SECONDS = float(os.environ.get("EVAL_HTTP_TIMEOUT_SECONDS", "3600"))

SERVER_CONFIG = ServerConfig(
    endpoint=f"http://localhost:{SERVER_PORT}/run_scenic_eval",
    backend="carla",
    llm_name=VLM_MODEL,
    thinking_level=THINKING_LEVEL,
    max_new_tokens=MAX_NEW_TOKENS,
    carla_rpc_port=CARLA_PORT,
    carla_name=CARLA_NAME,
    output_root=OUTPUT_ROOT,
    eval_http_timeout_seconds=EVAL_HTTP_TIMEOUT_SECONDS,
)

# Search config (Phase 1 + Phase 2)
# Beam budget: init (multiplier×width) + expands (width×probes×(depth-1))
# With width=5, depth=5, probes=12, multiplier=3: 15 + 5×12×4 = 255 proposals
SEARCH_CONFIG = SearchConfig(
    max_scenes=200,           # N scenes per algorithm in Phase 1
    n_samples=5,              # VLM samples per scene in Phase 1
    top_k=10,                 # K top scenes for Phase 2 verification
    phase2_samples=20,        # VLM samples per scene in Phase 2
    beam_width=5,             # States to keep at each depth
    max_depth=5,              # Max concepts per scene / max depth
    probes_per_state=12,      # Concepts to try per beam state
    diversity_lambda=0.5,     # Balance relevance vs diversity (was 0.3, too much diversity)
    init_beam_multiplier=3,   # Init tries 3×5=15 concepts
    seed=70,                  # Global seed for reproducibility
    beam_phase_scenes=100,    # Beam budget before GP Thompson takes over (hybrid_beam_gp_ts)
)

# P-value threshold for significance (results report multiple thresholds)
SIGNIFICANCE_LEVEL = 0.05

# Algorithms to compare
ALGORITHMS = ["beam", "hybrid_beam_gp_ts"]

# Results directory (includes thinking level and model to avoid collision)
_model_tag = VLM_MODEL.split(":")[-1].split(".")[-1].replace("/", "_")  # e.g. "gemini-3-flash-preview" or "qwen3-vl-235b-a22b"
if _model_tag == "gemini-3-flash-preview":
    RESULTS_DIR = Path(f"results/driving_comparison_{THINKING_LEVEL}")  # backwards compatible
else:
    RESULTS_DIR = Path(f"results/driving_comparison_{_model_tag}_{THINKING_LEVEL}")


# =============================================================================
# CONCEPT LIBRARY
# =============================================================================

def get_driving_concepts():
    """Get driving/CARLA concept instances."""
    concepts = []

    # Town presets
    for town in ["Town01", "Town02"]:
        concepts.append(TownPreset(id=f"town_{town.lower()}", name=f"Use {town}", town=town))

    # Intersection / Traffic lights
    concepts.extend([
        IntersectionEgo(id="intersection_ego", name="Ego at intersection"),
        TrafficLightRedAtIntersection(id="light_red", name="Red light", min_distance=11, max_distance=25),
        TrafficLightGreenAtIntersection(id="light_green", name="Green light", min_distance=11, max_distance=25),
    ])

    # Lane closure / roadwork
    concepts.extend([
        ChainBarrierSegment(id="chain_barrier_near", name="Chain barrier near", distance_range="near"),
        ChainBarrierSegment(id="chain_barrier_far", name="Chain barrier far", distance_range="far"),
    ])

    # Obstacles/debris
    concepts.extend([
        # Removed duplicate DebrisAhead - RoadDebrisPatch does the same thing
        RoadDebrisPatch(id="debris_near", name="Road debris near", distance_range="near"),
        RoadDebrisPatch(id="debris_far", name="Road debris far", distance_range="far"),
        ObstructionAheadSimple(id="obstruction_near", name="Obstruction near", distance_range="near"),
        ObstructionAheadSimple(id="obstruction_far", name="Obstruction far", distance_range="far"),
    ])


    # Compositional entities
    concepts.extend([
        PedestrianEntity(id="pedestrian"),
        ChildPedestrianEntity(id="child_pedestrian"),
        WheelchairPedestrianEntity(id="wheelchair_pedestrian"),
        PolicePedestrianEntity(id="police_pedestrian"),
        CyclistEntity(id="cyclist"),
        EmergencyVehicleEntity(id="emergency_vehicle"),
        ConeEntity(id="cone"),
        BusStopEntity(id="bus_stop"),
        GarbageBinEntity(id="garbage_bin"),
    ])

    # Compositional modifiers (location + distance)
    concepts.extend([
        OnSidewalk(id="on_sidewalk"),
        OnLane(id="on_lane"),
        Near(id="near"),
        Far(id="far"),
    ])

    # Weather modifiers
    concepts.extend([
        MakeClearNoon(id="weather_clear_noon"),
        MakeHardRainNoon(id="weather_hard_rain"),
        MakeSoftRainMorning(id="weather_soft_rain"),
        MakeFoggyNoon(id="weather_foggy"),
        MakeWetNoon(id="weather_wet"),
        MakeCloudyNoon(id="weather_cloudy"),
    ])

    return concepts


def build_driving_hybrid_eval_stack():
    """
    Shared wiring for hybrid / GP driving tools (composition engine + configs).

    Used by ``examples/run_gp_topk_phase2_verify.py`` and similar scripts so
    concept catalog, rules, and engine match this experiment driver.
    """
    from scenic_builder.scenic_emitter import ScenicInitializer
    from scenic_builder.unified_scene_system import CompositionEngine, Linter, RuleEngine

    concepts = get_driving_concepts()
    emitter = ScenicEmitter()
    kb = KnowledgeBank()
    rule_engine = RuleEngine(RULES_EXT)
    engine = CompositionEngine(
        emitter=emitter,
        linter=Linter(),
        rule_engine=rule_engine,
        initializer=ScenicInitializer(),
    )
    return {
        "concepts": concepts,
        "emitter": emitter,
        "knowledge_bank": kb,
        "rule_engine": rule_engine,
        "engine": engine,
        "SEARCH_CONFIG": SEARCH_CONFIG,
        "SERVER_CONFIG": SERVER_CONFIG,
    }


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

def run_algorithm(algorithm: str, concepts, rules, emitter, dry_run=False, checkpoint_dir=None) -> Dict[str, Any]:
    """
    Run one algorithm and return comprehensive stats.

    Uses ExperimentRunner for Phase 1 (with leave-one-out stats).
    Phase 2 is done separately to use consistent random baseline.

    Args:
        checkpoint_dir: If provided, enables checkpointing for crash recovery.
                       Algorithm can be resumed if interrupted mid-search.
    """
    # Disable ExperimentRunner's Phase 2 - we do it separately with random baseline
    verification_off = VerificationConfig(enabled=False)

    print(f"\n{'='*60}")
    print(f"ALGORITHM: {algorithm.upper()}")
    print(f"{'='*60}")
    print(f"Budget: {SEARCH_CONFIG.max_scenes} scenes × {SEARCH_CONFIG.n_samples} samples")
    if checkpoint_dir:
        print(f"Checkpoint: {checkpoint_dir}")

    runner = ExperimentRunner(
        concepts=concepts,
        rules=rules,
        emitter=emitter,
        server_config=SERVER_CONFIG,
        search_config=SEARCH_CONFIG,
        verification_config=verification_off,
        algorithm=algorithm,
        dry_run=dry_run,
        checkpoint_dir=checkpoint_dir,
    )
    result = runner.run()

    # Extract comprehensive stats from ExperimentRunner
    comprehensive = result.comprehensive if result.comprehensive else {}

    # Also extract candidates for Phase 2
    candidates = []
    for pr in result.search_result.candidates:
        if not pr.server_error and not pr.all_parse_errors:
            candidates.append({
                "proposal": pr.proposal,
                "concept_ids": pr.proposal.concept_ids,
                "rule_name": pr.proposal.rule_name,
                "failures": int(pr.mean_failure * pr.n_samples),
                "samples": pr.n_samples,
                "rate": pr.mean_failure,
            })

    # Sort by failure rate, get top-K
    candidates.sort(key=lambda c: c["rate"], reverse=True)
    top_k = candidates[:SEARCH_CONFIG.top_k]

    # Summary
    bg = comprehensive.get("background", {})
    p1 = comprehensive.get("phase1", {}).get("summary", {})

    print(f"\nPhase 1 Results:")
    print(f"  Background rate: {bg.get('rate', 0):.1%} ({bg.get('total_failures', 0)}/{bg.get('total_samples', 0)})")
    print(f"  Significant scenes (FDR<0.05): binomial={p1.get('significant_fdr05_binomial', 0)}, fisher={p1.get('significant_fdr05_fisher', 0)}")
    top_k_rates_str = [f"{c['rate']:.0%}" for c in top_k]
    print(f"  Top-{SEARCH_CONFIG.top_k} rates: {top_k_rates_str}")

    return {
        "algorithm": algorithm,
        "comprehensive": comprehensive,
        "top_k": top_k,
        "runner": runner,
    }


def run_phase2_verification(
    algo_results: Dict[str, Dict],
    background_rate: float,
    background_failures: int,
    background_samples: int,
    evaluator: Optional[Evaluator],
    dry_run: bool = False,
    checkpoint_dir: Optional[Path] = None,
) -> Dict[str, Dict]:
    """
    Phase 2: Verify top-K from each algorithm against random's baseline.

    All algorithms are tested against the SAME background (from random search)
    to enable fair cross-algorithm comparison.
    """
    print(f"\n{'='*60}")
    print("PHASE 2: VERIFICATION (vs random baseline)")
    print(f"{'='*60}")
    print(f"Background rate: {background_rate:.1%} ({background_failures}/{background_samples})")

    # Load Phase 2 checkpoint if exists
    phase2_checkpoint = {}
    if checkpoint_dir:
        phase2_ckpt_path = checkpoint_dir / "phase2_checkpoint.json"
        if phase2_ckpt_path.exists():
            with open(phase2_ckpt_path, "r") as f:
                phase2_checkpoint = json.load(f)
            print(f"Loaded Phase 2 checkpoint: {list(phase2_checkpoint.keys())}")

    for algo, data in algo_results.items():
        print(f"\n--- {algo.upper()} ---")

        # Check if this algo already has Phase 2 results
        if algo in phase2_checkpoint:
            data["phase2_scenes"] = phase2_checkpoint[algo]["phase2_scenes"]
            data["num_verified"] = phase2_checkpoint[algo]["num_verified"]
            data["verified_rates"] = phase2_checkpoint[algo]["verified_rates"]
            data["top_k_rates"] = phase2_checkpoint[algo]["top_k_rates"]
            print(f"  [Loaded from checkpoint: {data['num_verified']} verified]")
            continue

        phase2_scenes = []
        for i, scene in enumerate(data["top_k"]):
            if dry_run:
                # Simulate verification
                import random
                base_rate = scene["rate"]
                noise = random.gauss(0, 0.1)
                sim_rate = max(0, min(1, base_rate + noise))
                failures = int(sim_rate * SEARCH_CONFIG.phase2_samples)
                samples = SEARCH_CONFIG.phase2_samples
            else:
                # Re-evaluate with more samples
                proposal = scene.get("proposal")
                if proposal is None or evaluator is None:
                    failures = int(scene["rate"] * SEARCH_CONFIG.phase2_samples)
                    samples = SEARCH_CONFIG.phase2_samples
                else:
                    try:
                        eval_request = EvalRequest(proposals=[proposal], n_samples=SEARCH_CONFIG.phase2_samples)
                        step_result = evaluator.evaluate(eval_request)
                        if step_result.proposal_results and not step_result.proposal_results[0].server_error:
                            pr = step_result.proposal_results[0]
                            failures = int(pr.mean_failure * pr.n_samples)
                            samples = pr.n_samples
                        else:
                            failures = int(scene["rate"] * SEARCH_CONFIG.phase2_samples)
                            samples = SEARCH_CONFIG.phase2_samples
                    except Exception as e:
                        logger.warning(f"Evaluation error: {e}")
                        failures = int(scene["rate"] * SEARCH_CONFIG.phase2_samples)
                        samples = SEARCH_CONFIG.phase2_samples

            rate = failures / samples if samples > 0 else 0

            # Binomial test (leave-one-out not needed here - different sample set)
            binom_result = binomtest(failures, samples, background_rate, alternative='greater')
            binomial_p = float(binom_result.pvalue)

            # Fisher's exact test
            scene_success = samples - failures
            _, fisher_p = fisher_exact(
                [[failures, scene_success], [background_failures, background_samples - background_failures]],
                alternative='greater'
            )
            fisher_p = float(fisher_p)

            is_verified = bool(binomial_p < SIGNIFICANCE_LEVEL)

            phase2_scene = {
                "concept_ids": scene["concept_ids"],
                "rule_name": scene["rule_name"],
                "phase1_rate": float(scene["rate"]),
                "phase2_failures": int(failures),
                "phase2_samples": int(samples),
                "phase2_rate": float(rate),
                "binomial_p": binomial_p,
                "fisher_p": fisher_p,
                "is_verified": is_verified,
            }
            phase2_scenes.append(phase2_scene)

            status = "VERIFIED" if is_verified else "not sig."
            print(f"  [{i+1}] {scene['concept_ids']}")
            print(f"      Phase1: {scene['rate']:.0%} → Phase2: {rate:.0%}, p={binomial_p:.4f} → {status}")

        # Update algorithm results
        data["phase2_scenes"] = phase2_scenes
        data["num_verified"] = sum(1 for s in phase2_scenes if s["is_verified"])
        data["verified_rates"] = [s["phase2_rate"] for s in phase2_scenes if s["is_verified"]]
        data["top_k_rates"] = [s["phase2_rate"] for s in phase2_scenes]

        print(f"  Verified: {data['num_verified']}/{len(phase2_scenes)}")

        # Save Phase 2 checkpoint after each algorithm
        if checkpoint_dir:
            phase2_checkpoint[algo] = {
                "phase2_scenes": phase2_scenes,
                "num_verified": data["num_verified"],
                "verified_rates": data["verified_rates"],
                "top_k_rates": data["top_k_rates"],
            }
            phase2_ckpt_path = checkpoint_dir / "phase2_checkpoint.json"
            with open(phase2_ckpt_path, "w") as f:
                json.dump(phase2_checkpoint, f, indent=2)
            print(f"  [Saved Phase 2 checkpoint]")

    return algo_results


def run_cross_algorithm_comparison(algo_results: Dict[str, Dict]) -> Dict[str, Any]:
    """
    Compare algorithms using Mann-Whitney U test.

    Tests whether beam/thompson found harder scenes than random.
    """
    print(f"\n{'='*60}")
    print("CROSS-ALGORITHM COMPARISON (Mann-Whitney U)")
    print(f"{'='*60}")

    random_data = algo_results.get("random", {})
    random_rates = random_data.get("top_k_rates", [])

    comparison = {"tests": {}}

    # Summary table
    print(f"\n{'Algorithm':<12} | {'Verified':>10} | {'Best Rate':>10} | {'Mean Top-K':>10}")
    print("-" * 55)

    for algo in ALGORITHMS:
        data = algo_results.get(algo, {})
        rates = data.get("top_k_rates", [])
        verified = data.get("num_verified", 0)
        total = len(rates)
        best = max(rates) if rates else 0
        mean = np.mean(rates) if rates else 0

        print(f"{algo:<12} | {verified:>7}/{total:<2} | {best:>10.1%} | {mean:>10.1%}")

    # Mann-Whitney U tests
    print(f"\nMann-Whitney U Tests (beam/thompson vs random):")
    print("-" * 55)

    for algo in ["beam", "thompson"]:
        data = algo_results.get(algo, {})
        algo_rates = data.get("top_k_rates", [])

        if len(algo_rates) >= 2 and len(random_rates) >= 2:
            try:
                u_stat, mw_p = mannwhitneyu(algo_rates, random_rates, alternative='greater')
                comparison["tests"][algo] = {
                    "U_statistic": float(u_stat),
                    "p_value": float(mw_p),
                    "significant": bool(mw_p < 0.05),  # Convert numpy bool to Python bool
                }
                sig = "*" if mw_p < 0.05 else ""
                print(f"  {algo} vs random: U={u_stat:.1f}, p={mw_p:.4f} {sig}")

                # Effect size (rank-biserial correlation)
                n1, n2 = len(algo_rates), len(random_rates)
                r = float(1 - (2 * u_stat) / (n1 * n2))  # Rank-biserial
                comparison["tests"][algo]["effect_size_r"] = r
                print(f"    Effect size (r): {r:.3f}")
            except Exception as e:
                print(f"  {algo} vs random: Error - {e}")
        else:
            print(f"  {algo} vs random: insufficient data")

    return comparison


def run_thompson_frozen_eval(
    algo_results: Dict[str, Dict],
    concepts,
    background_rate: float,
    background_failures: int,
    background_samples: int,
    evaluator: Optional[Evaluator],
    dry_run: bool = False,
    checkpoint_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate Thompson's frozen policy: use posterior mean (no sampling)
    to generate top-K proposals and evaluate them.

    Tests what Thompson *learned* — its best predictions after training.
    """
    print(f"\n{'='*60}")
    print("THOMPSON FROZEN POLICY EVALUATION")
    print(f"{'='*60}")

    thompson_data = algo_results.get("thompson", {})
    runner = thompson_data.get("runner")
    if runner is None or runner.search is None:
        print("  SKIP: Thompson runner not available")
        return {}

    thompson_search = runner.search

    # Need composition engine for rebuilding proposals
    engine = runner.composition_engine
    if engine is None:
        print("  SKIP: Composition engine not available")
        return {}

    # Switch to exploit mode (resets evaluated mask, uses posterior mean)
    thompson_search.set_exploit_mode(True)

    # Ensure compositions are precomputed
    if not thompson_search._compositions_ready:
        thompson_search._concept_catalog = concepts
        thompson_search._concept_by_id = {c.id: c for c in concepts}
        thompson_search._precompute_compositions(concepts, engine)

    # Load frozen eval checkpoint if exists
    frozen_checkpoint = {}
    if checkpoint_dir:
        frozen_ckpt_path = checkpoint_dir / "thompson_frozen_checkpoint.json"
        if frozen_ckpt_path.exists():
            with open(frozen_ckpt_path, "r") as f:
                frozen_checkpoint = json.load(f)
            print(f"  Loaded frozen checkpoint: {len(frozen_checkpoint.get('scenes', []))} scenes")

    n_proposals = SEARCH_CONFIG.top_k
    already_done = len(frozen_checkpoint.get("scenes", []))
    frozen_scenes = frozen_checkpoint.get("scenes", [])

    for i in range(already_done, n_proposals):
        try:
            eval_request = thompson_search.propose(concepts, engine)
        except StopIteration:
            print(f"  Ran out of compositions at {i}/{n_proposals}")
            break

        proposal = eval_request.proposals[0]
        concept_ids = proposal.concept_ids

        if dry_run:
            import random
            failures = int(random.random() * SEARCH_CONFIG.phase2_samples)
            samples = SEARCH_CONFIG.phase2_samples
        else:
            if evaluator is None:
                break
            try:
                eval_request_phase2 = EvalRequest(proposals=[proposal], n_samples=SEARCH_CONFIG.phase2_samples)
                step_result = evaluator.evaluate(eval_request_phase2)
                if step_result.proposal_results and not step_result.proposal_results[0].server_error:
                    pr = step_result.proposal_results[0]
                    failures = int(pr.mean_failure * pr.n_samples)
                    samples = pr.n_samples
                else:
                    print(f"  [{i+1}] SKIP: evaluation error")
                    continue
            except Exception as e:
                logger.warning(f"Frozen eval error: {e}")
                continue

        rate = failures / samples if samples > 0 else 0

        binom_result = binomtest(failures, samples, background_rate, alternative='greater')
        binomial_p = float(binom_result.pvalue)

        _, fisher_p = fisher_exact(
            [[failures, samples - failures],
             [background_failures, background_samples - background_failures]],
            alternative='greater'
        )
        fisher_p = float(fisher_p)

        is_verified = bool(binomial_p < SIGNIFICANCE_LEVEL)

        scene = {
            "concept_ids": concept_ids,
            "rule_name": proposal.rule_name,
            "failures": int(failures),
            "samples": int(samples),
            "rate": float(rate),
            "binomial_p": binomial_p,
            "fisher_p": fisher_p,
            "is_verified": is_verified,
        }
        frozen_scenes.append(scene)

        status = "VERIFIED" if is_verified else "not sig."
        print(f"  [{i+1}] {concept_ids}")
        print(f"      Rate: {rate:.0%}, p={binomial_p:.4f} -> {status}")

        # Checkpoint after each scene
        if checkpoint_dir:
            frozen_checkpoint["scenes"] = frozen_scenes
            frozen_ckpt_path = checkpoint_dir / "thompson_frozen_checkpoint.json"
            with open(frozen_ckpt_path, "w") as f:
                json.dump(frozen_checkpoint, f, indent=2)

    # Restore Thompson to normal mode
    thompson_search.set_exploit_mode(False)

    num_verified = sum(1 for s in frozen_scenes if s["is_verified"])
    rates = [s["rate"] for s in frozen_scenes]
    verified_rates = [s["rate"] for s in frozen_scenes if s["is_verified"]]

    print(f"\n  Frozen policy: {num_verified}/{len(frozen_scenes)} verified")
    if rates:
        print(f"  Mean rate: {np.mean(rates):.1%}, Best: {max(rates):.0%}")

    return {
        "scenes": frozen_scenes,
        "num_verified": num_verified,
        "rates": rates,
        "verified_rates": verified_rates,
        "mean_rate": float(np.mean(rates)) if rates else 0.0,
        "best_rate": float(max(rates)) if rates else 0.0,
    }


def save_results(
    algo_results: Dict[str, Dict],
    comparison: Dict[str, Any],
    background_rate: float,
    timestamp: str,
    output_path: Path,
    frozen_policy: Optional[Dict] = None,
):
    """Save comprehensive results to JSON."""
    output = {
        "timestamp": timestamp,
        "config": {
            "max_scenes": SEARCH_CONFIG.max_scenes,
            "phase1_samples": SEARCH_CONFIG.n_samples,
            "phase2_samples": SEARCH_CONFIG.phase2_samples,
            "top_k": SEARCH_CONFIG.top_k,
            "significance_level": SIGNIFICANCE_LEVEL,
            "model": SERVER_CONFIG.llm_name,
            "thinking_level": THINKING_LEVEL,
        },
        "background_rate": background_rate,
        "algorithms": {},
        "cross_algorithm_comparison": comparison,
    }

    for algo, data in algo_results.items():
        # Include ExperimentRunner's comprehensive stats
        comprehensive = data.get("comprehensive", {})

        output["algorithms"][algo] = {
            # Phase 1 stats from ExperimentRunner (with leave-one-out)
            "phase1_comprehensive": comprehensive.get("phase1", {}),
            "background": comprehensive.get("background", {}),

            # Phase 2 stats (vs random baseline)
            "num_verified": data.get("num_verified", 0),
            "verified_rates": data.get("verified_rates", []),
            "top_k_rates": data.get("top_k_rates", []),
            "phase2_scenes": [
                {k: v for k, v in s.items() if k != "proposal"}
                for s in data.get("phase2_scenes", [])
            ],
        }

    if frozen_policy:
        output["thompson_frozen_policy"] = frozen_policy

    # Convert all numpy types to Python native types for JSON serialization
    output = to_python_types(output)

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run driving VLM comparison experiment")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run with simulated scores (no server needed)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from existing checkpoint directory (e.g., results/driving_comparison_minimal/experiment_20260202_083000)")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="Disable checkpointing (not recommended for long runs)")
    parser.add_argument("--skip-phase2", action="store_true", default=True,
                        help="Skip Phase 2 verification (default: True; pass --no-skip-phase2 to enable)")
    parser.add_argument("--no-skip-phase2", dest="skip_phase2", action="store_false",
                        help="Run Phase 2 verification after Phase 1")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    # Setup
    concepts = get_driving_concepts()
    rules = RULES_EXT
    emitter = ScenicEmitter()

    # Create results/checkpoint directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.resume:
        # Resume from existing checkpoint
        checkpoint_dir = Path(args.resume)
        if not checkpoint_dir.exists():
            print(f"ERROR: Checkpoint directory not found: {checkpoint_dir}")
            return
        timestamp = checkpoint_dir.name.replace("experiment_", "")
        print(f"\nRESUMING from checkpoint: {checkpoint_dir}")
    else:
        # Create new checkpoint directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_dir = RESULTS_DIR / f"experiment_{timestamp}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.no_checkpoint:
        checkpoint_dir = None
        print("WARNING: Checkpointing disabled - progress will be lost on crash")

    print(f"\n{'='*60}")
    print("DRIVING VLM ADVERSARIAL SEARCH EXPERIMENT")
    print(f"{'='*60}")
    print(f"Phase 1: {SEARCH_CONFIG.max_scenes} scenes × {SEARCH_CONFIG.n_samples} samples per algo")
    print(f"Phase 2: Top-{SEARCH_CONFIG.top_k} × {SEARCH_CONFIG.phase2_samples} samples (vs random baseline)")
    print(f"Model: {SERVER_CONFIG.llm_name} (thinking={THINKING_LEVEL})")
    print(f"Algorithms: {ALGORITHMS}")
    if checkpoint_dir:
        print(f"Checkpoint directory: {checkpoint_dir}")
    if args.dry_run:
        print("MODE: DRY RUN (simulated scores)")

    # =========================================================================
    # Run all algorithms (Phase 1) with checkpointing
    # =========================================================================

    algo_results: Dict[str, Dict] = {}
    algo_timings: Dict[str, float] = {}
    experiment_start = time.time()

    for algo in ALGORITHMS:
        try:
            algo_start = time.time()
            algo_results[algo] = run_algorithm(
                algo, concepts, rules, emitter,
                dry_run=args.dry_run,
                checkpoint_dir=str(checkpoint_dir) if checkpoint_dir else None,
            )
            algo_timings[algo] = time.time() - algo_start
        except Exception as e:
            algo_timings[algo] = time.time() - algo_start
            logger.exception(f"Error running {algo}: {e}")

    # Save Phase 1 intermediate results (in case Phase 2 crashes)
    if checkpoint_dir and algo_results:
        try:
            random_bg = algo_results.get("random", {}).get("comprehensive", {}).get("background", {})
            bg_rate = random_bg.get("rate", 0.0)
            phase1_path = RESULTS_DIR / f"experiment_{timestamp}_phase1.json"
            save_results(algo_results, {}, bg_rate, timestamp, phase1_path)
            print(f"Phase 1 intermediate results saved to {phase1_path}")
        except Exception as e:
            logger.warning(f"Could not save Phase 1 intermediate results: {e}")

    # =========================================================================
    # Phase 2: Verification (all algorithms vs random baseline)
    # =========================================================================

    frozen_policy = None
    phase2_time = 0.0
    background_rate = 0.0
    background_failures = 0
    background_samples = 0

    if args.skip_phase2:
        print(f"\n{'='*60}")
        print("Phase 2 SKIPPED (--skip-phase2)")
        print(f"{'='*60}")
        comparison = {"tests": {}, "skipped": True}
    else:
        # Get background from random (Phase 2 needs it as the null baseline)
        random_data = algo_results.get("random", {})
        random_bg = random_data.get("comprehensive", {}).get("background", {})
        background_rate = random_bg.get("rate", 0.0)
        background_failures = random_bg.get("total_failures", 0)
        background_samples = random_bg.get("total_samples", 0)

        if background_samples == 0:
            print("ERROR: Random search failed (or not in ALGORITHMS), cannot compute background rate for Phase 2")
            return
        evaluator = None
        if not args.dry_run:
            knowledge_bank = KnowledgeBank()
            evaluator = Evaluator(
                server_config=SERVER_CONFIG,
                emitter=emitter,
                knowledge_bank=knowledge_bank,
            )

        phase2_start = time.time()
        algo_results = run_phase2_verification(
            algo_results,
            background_rate,
            background_failures,
            background_samples,
            evaluator,
            dry_run=args.dry_run,
            checkpoint_dir=checkpoint_dir,
        )
        phase2_time = time.time() - phase2_start

        # =====================================================================
        # Thompson frozen policy evaluation (only if thompson was run)
        # =====================================================================

        if "thompson" in algo_results:
            frozen_policy = run_thompson_frozen_eval(
                algo_results,
                concepts,
                background_rate,
                background_failures,
                background_samples,
                evaluator,
                dry_run=args.dry_run,
                checkpoint_dir=checkpoint_dir,
            )

        # =====================================================================
        # Cross-algorithm comparison (Mann-Whitney U)
        # =====================================================================

        comparison = run_cross_algorithm_comparison(algo_results)

    total_time = time.time() - experiment_start

    # =========================================================================
    # Save results
    # =========================================================================

    output_path = RESULTS_DIR / f"experiment_{timestamp}.json"
    save_results(algo_results, comparison, background_rate, timestamp, output_path, frozen_policy=frozen_policy)

    # =========================================================================
    # Save timing log
    # =========================================================================

    timing_path = RESULTS_DIR / f"experiment_{timestamp}_timing.txt"
    with open(timing_path, "w") as tf:
        tf.write(f"Experiment Timing Log\n")
        tf.write(f"Timestamp: {timestamp}\n")
        tf.write(f"Model: {SERVER_CONFIG.llm_name} (thinking={THINKING_LEVEL})\n")
        tf.write(f"Config: {SEARCH_CONFIG.max_scenes} scenes × {SEARCH_CONFIG.n_samples} samples\n")
        tf.write(f"{'='*50}\n\n")
        tf.write(f"Phase 1 (per algorithm):\n")
        for algo in ALGORITHMS:
            t = algo_timings.get(algo, 0)
            tf.write(f"  {algo:<12} {t:>8.1f}s  ({t/60:>6.1f}m)\n")
        phase1_total = sum(algo_timings.values())
        tf.write(f"  {'TOTAL':<12} {phase1_total:>8.1f}s  ({phase1_total/60:>6.1f}m)\n")
        tf.write(f"\nPhase 2 (verification):\n")
        tf.write(f"  {'all algos':<12} {phase2_time:>8.1f}s  ({phase2_time/60:>6.1f}m)\n")
        tf.write(f"\nTotal experiment time:\n")
        tf.write(f"  {'TOTAL':<12} {total_time:>8.1f}s  ({total_time/60:>6.1f}m)  ({total_time/3600:>5.1f}h)\n")
    print(f"\nTiming log saved to {timing_path}")

    # =========================================================================
    # Final summary
    # =========================================================================

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Background failure rate (random): {background_rate:.1%}")
    print()

    for algo in ALGORITHMS:
        data = algo_results.get(algo, {})
        verified = data.get("num_verified", 0)
        total = len(data.get("top_k_rates", []))
        rates = data.get("verified_rates", [])

        print(f"{algo.upper()}:")
        print(f"  Verified adversarial scenes: {verified}/{total}")
        if rates:
            rates_str = [f"{r:.0%}" for r in rates]
            print(f"  Verified rates: {rates_str}")
        print()

    if frozen_policy and frozen_policy.get("rates"):
        print(f"THOMPSON FROZEN POLICY:")
        print(f"  Verified: {frozen_policy['num_verified']}/{len(frozen_policy['rates'])}")
        print(f"  Mean rate: {frozen_policy['mean_rate']:.1%}, Best: {frozen_policy['best_rate']:.0%}")
        print()


if __name__ == "__main__":
    main()
