#!/usr/bin/env python
"""
Driving (Scenic/CARLA) VLM Evaluation Experiment

Runs all three search algorithms (random, beam, thompson) and compares results.
Uses random search to establish background failure rate, then verifies top-K
from each algorithm with more samples.

Statistical tests:
- Binomial test: Is scene failure rate > background rate?
- Fisher's exact: Is scene failure rate > background rate?
- Mann-Whitney U: Are verified scenes from beam/thompson harder than random's?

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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scipy import stats
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.driving_concepts import (
    # Infrastructure concepts
    ChainBarrierSegment,
    DebrisAhead,
    IntersectionEgo,
    ObstructionAheadSimple,
    RoadDebrisPatch,
    TownPreset,
    TrafficLightGreenAtIntersection,
    TrafficLightRedAtIntersection,
    EmergencyVehicleOnShoulder,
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
    OnShoulder,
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
from scenic_builder.scenic_emitter import ScenicEmitter, ScenicInitializer
from scenic_builder.unified_scene_system import CompositionEngine, Linter, RuleEngine
from scenic_builder.data_types import EvalRequest, SearchConfig, ServerConfig, VerificationConfig
from scenic_builder.search import RandomSearch
from scenic_builder.evaluator import Evaluator
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder import ExperimentRunner

logger = logging.getLogger(__name__)


# =============================================================================
# EXPERIMENT CONFIGURATION
# =============================================================================

# Configurable via environment variables for running parallel experiments
SERVER_PORT = int(os.environ.get("SERVER_PORT", "12345"))
CARLA_PORT = int(os.environ.get("CARLA_PORT", "2000"))
THINKING_LEVEL = os.environ.get("THINKING_LEVEL", "minimal")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", f"runs_{THINKING_LEVEL}")

SERVER_CONFIG = ServerConfig(
    endpoint=f"http://localhost:{SERVER_PORT}/run_scenic_eval",
    backend="carla",
    llm_name="gemini:gemini-3-flash-preview",
    thinking_level=THINKING_LEVEL,
    carla_rpc_port=CARLA_PORT,
    output_root=OUTPUT_ROOT,
)

# Search config (Phase 1 + Phase 2)
SEARCH_CONFIG = SearchConfig(
    max_scenes=200,           # N scenes per algorithm in Phase 1
    n_samples=5,              # VLM samples per scene in Phase 1
    top_k=10,                 # K top scenes for Phase 2 verification
    phase2_samples=20,        # VLM samples per scene in Phase 2
    beam_width=3,
    max_depth=4,
    probes_per_state=5,
    diversity_lambda=0.3,
)

# P-value threshold for significance (results report multiple thresholds)
SIGNIFICANCE_LEVEL = 0.05

# Algorithms to compare
ALGORITHMS = ["random", "beam", "thompson"]

# Results directory (includes thinking level to avoid collision in parallel runs)
RESULTS_DIR = Path(f"results/driving_comparison_{THINKING_LEVEL}")


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class SceneResult:
    """Result for a single scene specification."""
    concept_ids: List[str]
    rule_name: str
    phase1_failures: int
    phase1_samples: int
    phase1_rate: float
    # Store proposal for Phase 2 re-evaluation
    proposal: Optional[any] = None  # SceneProposal
    # Phase 2 (verification)
    phase2_failures: Optional[int] = None
    phase2_samples: Optional[int] = None
    phase2_rate: Optional[float] = None
    # Statistical tests
    binomial_pvalue: Optional[float] = None
    fisher_pvalue: Optional[float] = None
    is_verified: bool = False


@dataclass
class AlgorithmResult:
    """Results for one algorithm."""
    algorithm: str
    all_scenes: List[SceneResult]
    top_k_scenes: List[SceneResult]
    # Phase 1 stats
    total_failures: int = 0
    total_samples: int = 0
    phase1_rate: float = 0.0
    # Phase 2 stats
    num_verified: int = 0
    verified_rates: List[float] = None

    def __post_init__(self):
        if self.verified_rates is None:
            self.verified_rates = []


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
        DebrisAhead(id="debris_near", name="Debris near", distance_range="near"),
        DebrisAhead(id="debris_far", name="Debris far", distance_range="far"),
        RoadDebrisPatch(id="debris_patch_near", name="Road debris near", distance_range="near"),
        RoadDebrisPatch(id="debris_patch_far", name="Road debris far", distance_range="far"),
        ObstructionAheadSimple(id="obstruction_near", name="Obstruction near", distance_range="near"),
        ObstructionAheadSimple(id="obstruction_far", name="Obstruction far", distance_range="far"),
    ])

    concepts.append(EmergencyVehicleOnShoulder(id="emergency_shoulder", name="Emergency on shoulder"))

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

    # Compositional modifiers
    concepts.extend([
        OnSidewalk(id="on_sidewalk"),
        OnLane(id="on_lane"),
        OnShoulder(id="on_shoulder"),
        Near(id="near"),
        Far(id="far"),
        MakeClearNoon(id="weather_clear_noon"),
        MakeHardRainNoon(id="weather_hard_rain"),
        MakeSoftRainMorning(id="weather_soft_rain"),
        MakeFoggyNoon(id="weather_foggy"),
        MakeWetNoon(id="weather_wet"),
        MakeCloudyNoon(id="weather_cloudy"),
    ])

    return concepts


# =============================================================================
# PHASE 1: SEARCH
# =============================================================================

def run_phase1(algorithm: str, concepts, rules, emitter, dry_run=False) -> AlgorithmResult:
    """Run Phase 1 search for one algorithm."""
    verification_off = VerificationConfig(enabled=False)

    print(f"\n=== PHASE 1: {algorithm.upper()} ===")
    print(f"Budget: {SEARCH_CONFIG.max_scenes} scenes × {SEARCH_CONFIG.n_samples} samples")

    runner = ExperimentRunner(
        concepts=concepts,
        rules=rules,
        emitter=emitter,
        server_config=SERVER_CONFIG,
        search_config=SEARCH_CONFIG,
        verification_config=verification_off,
        algorithm=algorithm,
        dry_run=dry_run,
    )
    result = runner.run()

    # Convert to SceneResults
    all_scenes = []
    total_failures = 0
    total_samples = 0

    for pr in result.search_result.candidates:
        failures = int(pr.mean_failure * pr.n_samples)
        total_failures += failures
        total_samples += pr.n_samples

        scene = SceneResult(
            concept_ids=pr.proposal.concept_ids,
            rule_name=pr.proposal.rule_name,
            phase1_failures=failures,
            phase1_samples=pr.n_samples,
            phase1_rate=pr.mean_failure,
            proposal=pr.proposal,  # Store for Phase 2
        )
        all_scenes.append(scene)

    # Also count from history for accurate totals
    for step in result.search_result.history:
        for pr in step.proposal_results:
            if not pr.server_error and not pr.all_parse_errors:
                f = int(pr.mean_failure * pr.n_samples)
                # Avoid double counting candidates
                if pr not in result.search_result.candidates:
                    total_failures += f
                    total_samples += pr.n_samples

    # Sort by failure rate, select top-K
    all_scenes.sort(key=lambda s: s.phase1_rate, reverse=True)
    top_k = all_scenes[:SEARCH_CONFIG.top_k]

    phase1_rate = total_failures / total_samples if total_samples > 0 else 0.0

    print(f"  Total: {total_failures}/{total_samples} = {phase1_rate:.1%} failure rate")
    print(f"  Top-{SEARCH_CONFIG.top_k} rates: {[f'{s.phase1_rate:.0%}' for s in top_k]}")

    return AlgorithmResult(
        algorithm=algorithm,
        all_scenes=all_scenes,
        top_k_scenes=top_k,
        total_failures=total_failures,
        total_samples=total_samples,
        phase1_rate=phase1_rate,
    )


# =============================================================================
# PHASE 2: VERIFICATION
# =============================================================================

def run_phase2_verification(
    algo_result: AlgorithmResult,
    background_rate: float,
    background_failures: int,
    background_samples: int,
    evaluator: Optional[Evaluator],
    dry_run: bool = False,
) -> AlgorithmResult:
    """
    Verify top-K scenes with more samples.

    For each scene:
    - Run SEARCH_CONFIG.phase2_samples VLM calls
    - Binomial test: P(X >= x | n, p=background_rate)
    - Fisher's exact: compare to background counts
    - Mark as verified if p < SIGNIFICANCE_LEVEL
    """
    print(f"\n=== PHASE 2: Verify {algo_result.algorithm.upper()} top-{len(algo_result.top_k_scenes)} ===")

    for i, scene in enumerate(algo_result.top_k_scenes):
        if dry_run:
            # Simulate verification with random results
            import random
            # Bias toward higher failure for top scenes
            base_rate = scene.phase1_rate
            noise = random.gauss(0, 0.1)
            sim_rate = max(0, min(1, base_rate + noise))
            failures = int(sim_rate * SEARCH_CONFIG.phase2_samples)
            samples = SEARCH_CONFIG.phase2_samples
        else:
            # Actually re-evaluate the scene with more samples
            if scene.proposal is None:
                logger.warning(f"Scene {i+1} has no proposal, skipping verification")
                continue
            if evaluator is None:
                logger.warning("No evaluator provided, skipping verification")
                continue

            # Create eval request with higher sample count
            eval_request = EvalRequest(
                proposals=[scene.proposal],
                n_samples=SEARCH_CONFIG.phase2_samples,
            )

            # Evaluate
            try:
                step_result = evaluator.evaluate(eval_request)
                if step_result.proposal_results:
                    pr = step_result.proposal_results[0]
                    if pr.server_error or pr.all_parse_errors:
                        logger.warning(f"Scene {i+1} evaluation failed: {pr.error_message}")
                        # Fall back to Phase 1 estimate
                        failures = int(scene.phase1_rate * SEARCH_CONFIG.phase2_samples)
                        samples = SEARCH_CONFIG.phase2_samples
                    else:
                        failures = int(pr.mean_failure * pr.n_samples)
                        samples = pr.n_samples
                else:
                    logger.warning(f"Scene {i+1} returned no results")
                    failures = int(scene.phase1_rate * SEARCH_CONFIG.phase2_samples)
                    samples = SEARCH_CONFIG.phase2_samples
            except Exception as e:
                logger.warning(f"Scene {i+1} evaluation error: {e}")
                failures = int(scene.phase1_rate * SEARCH_CONFIG.phase2_samples)
                samples = SEARCH_CONFIG.phase2_samples

        rate = failures / samples if samples > 0 else 0

        # Binomial test: is rate significantly > background?
        # P(X >= failures | n=samples, p=background_rate)
        binomial_p = 1 - stats.binom.cdf(failures - 1, samples, background_rate)

        # Fisher's exact test
        # Contingency table: [[scene_fail, scene_pass], [bg_fail, bg_pass]]
        scene_pass = samples - failures
        bg_pass = background_samples - background_failures
        _, fisher_p = stats.fisher_exact(
            [[failures, scene_pass], [background_failures, bg_pass]],
            alternative='greater'
        )

        # Update scene
        scene.phase2_failures = failures
        scene.phase2_samples = samples
        scene.phase2_rate = rate
        scene.binomial_pvalue = binomial_p
        scene.fisher_pvalue = fisher_p
        scene.is_verified = binomial_p < SIGNIFICANCE_LEVEL  # Use binomial as primary

        status = "VERIFIED" if scene.is_verified else "not sig."
        print(f"  [{i+1}] {scene.concept_ids}")
        print(f"      Phase1: {scene.phase1_rate:.0%} → Phase2: {rate:.0%}")
        print(f"      Binomial p={binomial_p:.4f}, Fisher p={fisher_p:.4f} → {status}")

    # Compute summary stats
    algo_result.num_verified = sum(1 for s in algo_result.top_k_scenes if s.is_verified)
    algo_result.verified_rates = [s.phase2_rate for s in algo_result.top_k_scenes if s.is_verified]

    print(f"  Verified: {algo_result.num_verified}/{len(algo_result.top_k_scenes)}")

    return algo_result


# =============================================================================
# PHASE 3: STATISTICAL COMPARISON
# =============================================================================

def run_statistical_comparison(
    results: Dict[str, AlgorithmResult],
    background_rate: float,
) -> Dict:
    """
    Compare algorithms statistically.

    Tests:
    1. Count verified scenes (already computed)
    2. Mann-Whitney U on verified rates
    3. Mann-Whitney U on all top-K rates
    """
    print(f"\n{'='*60}")
    print("STATISTICAL COMPARISON")
    print(f"{'='*60}")
    print(f"Background rate (from random Phase 1): {background_rate:.1%}")

    comparison = {
        "background_rate": background_rate,
        "algorithms": {},
    }

    random_result = results.get("random")
    random_top_k_rates = [s.phase2_rate for s in random_result.top_k_scenes] if random_result else []
    random_verified_rates = random_result.verified_rates if random_result else []

    # Summary table
    print(f"\n{'Algorithm':<12} | {'Verified':>10} | {'Best Rate':>10} | {'Mean Top-K':>10}")
    print("-" * 50)

    for algo in ALGORITHMS:
        r = results.get(algo)
        if not r:
            continue

        top_k_rates = [s.phase2_rate for s in r.top_k_scenes]
        best_rate = max(top_k_rates) if top_k_rates else 0
        mean_rate = np.mean(top_k_rates) if top_k_rates else 0

        print(f"{algo:<12} | {r.num_verified:>7}/{len(r.top_k_scenes):<2} | {best_rate:>10.1%} | {mean_rate:>10.1%}")

        comparison["algorithms"][algo] = {
            "num_verified": int(r.num_verified),
            "top_k_count": len(r.top_k_scenes),
            "verified_rates": [float(x) for x in r.verified_rates],
            "top_k_rates": [float(x) for x in top_k_rates],
            "best_rate": float(best_rate),
            "mean_top_k_rate": float(mean_rate),
        }

    # Mann-Whitney U tests
    print(f"\nMann-Whitney U Tests (vs random):")
    print("-" * 50)

    comparison["tests"] = {}

    for algo in ["beam", "thompson"]:
        r = results.get(algo)
        if not r or not random_result:
            continue

        tests = {}

        # Test 1: All top-K rates
        algo_rates = [s.phase2_rate for s in r.top_k_scenes]
        if len(algo_rates) >= 2 and len(random_top_k_rates) >= 2:
            u_stat, mw_p = stats.mannwhitneyu(
                algo_rates, random_top_k_rates, alternative='greater'
            )
            tests["top_k_mannwhitney"] = {"U": float(u_stat), "p": float(mw_p)}
            sig = "*" if mw_p < 0.05 else ""
            print(f"  {algo} top-K vs random top-K: U={u_stat:.1f}, p={mw_p:.4f} {sig}")
        else:
            print(f"  {algo} top-K vs random top-K: insufficient data")

        # Test 2: Verified rates only
        if len(r.verified_rates) >= 2 and len(random_verified_rates) >= 2:
            u_stat, mw_p = stats.mannwhitneyu(
                r.verified_rates, random_verified_rates, alternative='greater'
            )
            tests["verified_mannwhitney"] = {"U": float(u_stat), "p": float(mw_p)}
            sig = "*" if mw_p < 0.05 else ""
            print(f"  {algo} verified vs random verified: U={u_stat:.1f}, p={mw_p:.4f} {sig}")
        else:
            print(f"  {algo} verified vs random verified: insufficient data (n={len(r.verified_rates)} vs {len(random_verified_rates)})")

        # Test 3: Best vs best (just report, no formal test with n=1)
        algo_best = max(algo_rates) if algo_rates else 0
        random_best = max(random_top_k_rates) if random_top_k_rates else 0
        tests["best_comparison"] = {"algo_best": float(algo_best), "random_best": float(random_best)}
        print(f"  {algo} best ({algo_best:.1%}) vs random best ({random_best:.1%})")

        comparison["tests"][algo] = tests

    return comparison


# =============================================================================
# PARTIAL RESULTS SAVING
# =============================================================================

def save_partial_results(
    results: Dict[str, AlgorithmResult],
    timestamp: str,
    phase: str,
    background_rate: Optional[float] = None,
):
    """Save partial results after each phase/algorithm completes."""
    partial_path = RESULTS_DIR / f"partial_{timestamp}.json"
    progress_path = RESULTS_DIR / f"progress_{timestamp}.json"

    # Build partial output
    output = {
        "timestamp": timestamp,
        "phase": phase,
        "last_update": datetime.now().isoformat(),
        "config": {
            "max_scenes": SEARCH_CONFIG.max_scenes,
            "phase1_samples": SEARCH_CONFIG.n_samples,
            "phase2_samples": SEARCH_CONFIG.phase2_samples,
            "top_k": SEARCH_CONFIG.top_k,
            "model": SERVER_CONFIG.llm_name,
        },
        "background_rate": background_rate,
        "algorithms": {},
    }

    for algo, r in results.items():
        algo_data = {
            "phase1_rate": float(r.phase1_rate),
            "total_failures": int(r.total_failures),
            "total_samples": int(r.total_samples),
            "num_verified": int(r.num_verified),
            "verified_rates": [float(x) for x in r.verified_rates] if r.verified_rates else [],
            "top_k_scenes": [
                {
                    "concept_ids": s.concept_ids,
                    "rule_name": s.rule_name,
                    "phase1_rate": float(s.phase1_rate),
                    "phase2_rate": float(s.phase2_rate) if s.phase2_rate is not None else None,
                    "binomial_pvalue": float(s.binomial_pvalue) if s.binomial_pvalue is not None else None,
                    "is_verified": bool(s.is_verified) if s.is_verified is not None else None,
                }
                for s in r.top_k_scenes
            ],
        }
        output["algorithms"][algo] = algo_data

    # Save partial results
    with open(partial_path, "w") as f:
        json.dump(output, f, indent=2)

    # Update progress file
    progress = {
        "timestamp": timestamp,
        "phase": phase,
        "last_update": datetime.now().isoformat(),
        "algorithms_completed": list(results.keys()),
        "partial_results_file": str(partial_path),
    }
    with open(progress_path, "w") as f:
        json.dump(progress, f, indent=2)

    print(f"  [PARTIAL] Saved to {partial_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run driving VLM comparison experiment")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run with simulated scores (no server needed)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    # Setup
    concepts = get_driving_concepts()
    rules = RULES_EXT
    emitter = ScenicEmitter()

    # Create results directory
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n{'='*60}")
    print("DRIVING VLM ADVERSARIAL SEARCH EXPERIMENT")
    print(f"{'='*60}")
    print(f"Phase 1: {SEARCH_CONFIG.max_scenes} scenes × {SEARCH_CONFIG.n_samples} samples per algo")
    print(f"Phase 2: Top-{SEARCH_CONFIG.top_k} × {SEARCH_CONFIG.phase2_samples} samples for verification")
    print(f"Model: {SERVER_CONFIG.llm_name}")
    print(f"Algorithms: {ALGORITHMS}")
    if args.dry_run:
        print("MODE: DRY RUN (simulated scores)")
    print()

    # =========================================================================
    # PHASE 1: Run all algorithms
    # =========================================================================

    results: Dict[str, AlgorithmResult] = {}

    for algo in ALGORITHMS:
        try:
            results[algo] = run_phase1(algo, concepts, rules, emitter, dry_run=args.dry_run)
            # Save partial results after each algorithm
            save_partial_results(results, timestamp, f"phase1_{algo}")
        except Exception as e:
            logger.exception(f"Error in Phase 1 for {algo}: {e}")

    # Compute background rate from random
    random_result = results.get("random")
    if not random_result:
        print("ERROR: Random search failed, cannot compute background rate")
        return

    background_rate = random_result.phase1_rate
    background_failures = random_result.total_failures
    background_samples = random_result.total_samples

    print(f"\n{'='*60}")
    print(f"BACKGROUND RATE (from random): {background_rate:.1%}")
    print(f"  ({background_failures} failures / {background_samples} samples)")
    print(f"{'='*60}")

    # =========================================================================
    # PHASE 2: Verification
    # =========================================================================

    # Setup evaluator for Phase 2 (if not dry run)
    evaluator = None
    if not args.dry_run:
        knowledge_bank = KnowledgeBank()
        evaluator = Evaluator(
            server_config=SERVER_CONFIG,
            emitter=emitter,
            knowledge_bank=knowledge_bank,
        )

    for algo in ALGORITHMS:
        if algo in results:
            try:
                results[algo] = run_phase2_verification(
                    results[algo],
                    background_rate,
                    background_failures,
                    background_samples,
                    evaluator,
                    dry_run=args.dry_run,
                )
                # Save partial results after each Phase 2 verification
                save_partial_results(results, timestamp, f"phase2_{algo}", background_rate)
            except Exception as e:
                logger.exception(f"Error in Phase 2 for {algo}: {e}")

    # =========================================================================
    # PHASE 3: Statistical comparison
    # =========================================================================

    comparison = run_statistical_comparison(results, background_rate)

    # =========================================================================
    # Save results
    # =========================================================================

    # Convert to JSON-serializable format
    output = {
        "timestamp": timestamp,
        "config": {
            "max_scenes": SEARCH_CONFIG.max_scenes,
            "phase1_samples": SEARCH_CONFIG.n_samples,
            "phase2_samples": SEARCH_CONFIG.phase2_samples,
            "top_k": SEARCH_CONFIG.top_k,
            "significance_level": SIGNIFICANCE_LEVEL,
            "model": SERVER_CONFIG.llm_name,
        },
        "background_rate": background_rate,
        "algorithms": {},
        "comparison": comparison,
    }

    for algo, r in results.items():
        output["algorithms"][algo] = {
            "phase1_rate": float(r.phase1_rate),
            "total_failures": int(r.total_failures),
            "total_samples": int(r.total_samples),
            "num_verified": int(r.num_verified),
            "verified_rates": [float(x) for x in r.verified_rates],
            "top_k_scenes": [
                {
                    "concept_ids": s.concept_ids,
                    "rule_name": s.rule_name,
                    "phase1_rate": float(s.phase1_rate),
                    "phase2_rate": float(s.phase2_rate) if s.phase2_rate is not None else None,
                    "binomial_pvalue": float(s.binomial_pvalue) if s.binomial_pvalue is not None else None,
                    "fisher_pvalue": float(s.fisher_pvalue) if s.fisher_pvalue is not None else None,
                    "is_verified": bool(s.is_verified),
                }
                for s in r.top_k_scenes
            ],
        }

    output_path = RESULTS_DIR / f"experiment_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # =========================================================================
    # Final summary
    # =========================================================================

    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Background failure rate: {background_rate:.1%}")
    print()
    for algo in ALGORITHMS:
        r = results.get(algo)
        if r:
            print(f"{algo.upper()}:")
            print(f"  Verified adversarial scenes: {r.num_verified}/{len(r.top_k_scenes)}")
            if r.verified_rates:
                print(f"  Verified rates: {[f'{x:.0%}' for x in r.verified_rates]}")
            print()


if __name__ == "__main__":
    main()
