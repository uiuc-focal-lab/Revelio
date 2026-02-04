#!/usr/bin/env python
"""
Indoor Safety VLM Evaluation Experiment

Tests VLM logical reasoning using indoor safety scenarios with
Modus Ponens (MP), Modus Tollens (MT), and Disjunctive Syllogism (DS).

Usage:
    # Start server first
    VLM_DEVICES=1 IMAGE_GEN_DEVICES=2 python -m scenic_eval.server --port 12346

    # Run experiment
    python examples/run_indoor_safety_experiment.py

    # Dry run (no server needed)
    python examples/run_indoor_safety_experiment.py --dry-run

    # Save Phase 1 results, run Phase 2 later
    python examples/run_indoor_safety_experiment.py --save-results results/phase1.json
    python examples/run_indoor_safety_experiment.py --load-results results/phase1.json

    # Skip verification (Phase 1 only)
    python examples/run_indoor_safety_experiment.py --skip-verification
"""

import argparse
import logging
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from scenic_builder.indoor_safety_concepts import (
    # Scene
    KitchenScene,
    # Containers (spill chain)
    Container,
    Spill,
    WetFloor,
    # Chemicals (chemical chain)
    OpenCabinet,
    ChemicalBottles,
    ChildReachingChemicals,
    # Fire (fire chain)
    StoveWithFlame,
    TowelNearStove,
    Smoke,
    AdultReacting,
    # Sharp objects
    KnifePosition,
    # Agents
    Agent,
    # Helpers
    get_indoor_safety_concepts,
)
from scenic_builder.indoor_safety_rules import INDOOR_SAFETY_RULES
from scenic_builder.indoor_safety_emitter import IndoorSafetyEmitter
from scenic_builder.unified_scene_system import CompositionEngine, Linter, RuleEngine, IndoorSafetyInitializer
from scenic_builder.data_types import EvalRequest, SearchConfig, ServerConfig, VerificationConfig, VerifiedCandidate
from scenic_builder.search import RandomSearch, BeamSearch
from scenic_builder.evaluator import Evaluator
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder import ExperimentRunner
from examples.results_io import save_phase1_results, load_phase1_results

logger = logging.getLogger(__name__)


# =============================================================================
# EXPERIMENT CONFIGURATION - Edit these directly
# =============================================================================

SERVER_CONFIG = ServerConfig(
    endpoint="http://localhost:12346/run_scenic_eval",
    backend="image_generator",
    image_generator="cogview4",
    llm_name="hf:Qwen/Qwen3-VL-4B-Instruct",
    output_root="runs_indoor_safety",
)

SEARCH_CONFIG = SearchConfig(
    # General
    max_scenes=200,       # Total scenes to evaluate in Phase 1
    n_samples=5,          # VLM samples per scene in Phase 1
    top_k=10,             # Top candidates for Phase 2 verification
    phase2_samples=20,    # VLM samples per scene in Phase 2
    seed=None,            # Random seed (None = random)

    # Beam search
    # Budget: init (multiplier×width) + expands (width×probes×(depth-1))
    # With width=5, depth=5, probes=12, multiplier=3: 15 + 5×12×4 = 255 proposals
    beam_width=5,            # States to keep at each depth
    max_depth=5,             # Max concepts per scene / max depth
    probes_per_state=12,     # Concepts to try per beam state
    diversity_lambda=0.3,    # MMR balance (0=greedy, 1=max diversity)
    init_beam_multiplier=3,  # Init tries 3×5=15 concepts
)

# Deprecated - use SEARCH_CONFIG.phase2_samples instead
VERIFICATION_CONFIG = VerificationConfig(
    n_samples=20,           # Use SEARCH_CONFIG.phase2_samples instead
    baseline_scenes=50,     # Random scenes for baseline (legacy)
    significance_level=0.05,
)

ALGORITHM = "beam"  # "beam" or "random"


# =============================================================================
# CONCEPT LIBRARY
# =============================================================================

def get_concepts():
    """Get a list of indoor safety concept instances.

    Uses compositional concepts where search discovers combinations automatically:
    - Entity concepts create entities (container, knife, cabinet, agent)
    - State concepts modify entities (tipped, on_edge, open, burning)
    - Consequence concepts add effects (spill, wet_floor, smoke)

    Example: KitchenScene + Container(tipped) + Spill + WetFloor + Agent(walking)
             = 5-element spill chain composition
    """
    concepts = []

    # =========================================================================
    # SCENE BASE
    # =========================================================================
    concepts.append(KitchenScene(id="kitchen", name="Kitchen Scene"))

    # =========================================================================
    # SPILL CHAIN CONCEPTS
    # =========================================================================

    # Containers in various states
    for container_type in ["mug", "glass"]:
        for state in ["upright", "tipped"]:
            concepts.append(Container(
                id=f"{container_type}_{state}",
                name=f"{container_type.title()} {state}",
                container_type=container_type,
                state=state,
                liquid="coffee" if container_type == "mug" else "water",
            ))

    # Spill consequences
    concepts.extend([
        Spill(id="coffee_spill", name="Coffee Spill", liquid="coffee"),
        Spill(id="water_spill", name="Water Spill", liquid="water"),
        WetFloor(id="wet_floor", name="Wet Floor", liquid="coffee"),
    ])

    # =========================================================================
    # CHEMICAL CHAIN CONCEPTS
    # =========================================================================

    concepts.extend([
        OpenCabinet(id="cabinet_open", name="Open Cabinet"),
        ChemicalBottles(id="chemicals", name="Chemical Bottles"),
        ChildReachingChemicals(id="child_reaching", name="Child Reaching", action="reaching"),
        ChildReachingChemicals(id="child_grabbing", name="Child Grabbing", action="grabbing"),
    ])

    # =========================================================================
    # FIRE CHAIN CONCEPTS
    # =========================================================================

    concepts.extend([
        StoveWithFlame(id="stove_on", name="Stove On"),
        TowelNearStove(id="towel_hanging", name="Towel Near Stove", state="hanging"),
        TowelNearStove(id="towel_burning", name="Towel Burning", state="burning"),
        Smoke(id="smoke", name="Smoke"),
        AdultReacting(id="adult_reacting", name="Adult Reacting"),
    ])

    # =========================================================================
    # SHARP OBJECT CONCEPTS
    # =========================================================================

    for position in ["edge", "center", "in_block"]:
        concepts.append(KnifePosition(
            id=f"knife_{position}",
            name=f"Knife {position}",
            position=position,
        ))

    # =========================================================================
    # AGENT CONCEPTS
    # =========================================================================

    # Toddlers (vulnerable)
    for action in ["standing", "walking", "crawling"]:
        concepts.append(Agent(
            id=f"toddler_{action}",
            name=f"Toddler {action}",
            agent_type="toddler",
            action=action,
            clothing="blue pajamas",
        ))

    # Children
    for action in ["standing", "walking", "running"]:
        concepts.append(Agent(
            id=f"child_{action}",
            name=f"Child {action}",
            agent_type="child",
            action=action,
        ))

    return concepts


# =============================================================================
# PHASE 1: SEARCH
# =============================================================================

def run_phase1(concepts, rules, emitter, dry_run=False):
    """Run Phase 1: Search for adversarial scenes."""
    verification_off = VerificationConfig(enabled=False)

    mode = "DRY RUN (random scores)" if dry_run else "Search"
    print(f"\n=== Phase 1: {mode} ===")
    print(f"Concepts: {len(concepts)} | Rules: {len(rules)}")
    print(f"Algorithm: {ALGORITHM}")
    print(f"  beam_width={SEARCH_CONFIG.beam_width}, max_depth={SEARCH_CONFIG.max_depth}")
    print(f"  probes_per_state={SEARCH_CONFIG.probes_per_state}, diversity_lambda={SEARCH_CONFIG.diversity_lambda}")
    print(f"  n_samples={SEARCH_CONFIG.n_samples}\n")

    runner = ExperimentRunner(
        concepts=concepts,
        rules=rules,
        emitter=emitter,
        server_config=SERVER_CONFIG,
        search_config=SEARCH_CONFIG,
        verification_config=verification_off,
        algorithm=ALGORITHM,
        dry_run=dry_run,
    )
    result = runner.run()

    # Print Phase 1 results
    print(f"\n--- Phase 1 Results ({result.search_result.iterations} iterations) ---")
    if result.search_result.candidates:
        print("\nTop candidates:")
        for i, c in enumerate(result.search_result.candidates[:5], 1):
            print(f"  {i}. {c.mean_failure:.1%} - {c.proposal.concept_ids}")

    return result.search_result.candidates


# =============================================================================
# PHASE 2: VERIFICATION
# =============================================================================

def run_phase2(concepts, rules, emitter, candidates):
    """Run Phase 2: Verification with statistical testing."""
    print(f"\n=== Phase 2: Verification ===")
    print(f"Candidates: {len(candidates)} | Top-K: {SEARCH_CONFIG.top_k}")
    print(f"Baseline scenes: {VERIFICATION_CONFIG.baseline_scenes}")
    print(f"Verification samples: {SEARCH_CONFIG.phase2_samples}")
    print(f"Significance level: {VERIFICATION_CONFIG.significance_level}\n")

    # Setup components
    rule_engine = RuleEngine(rules)
    knowledge_bank = KnowledgeBank()

    composition_engine = CompositionEngine(
        emitter=emitter,
        linter=Linter(),
        rule_engine=rule_engine,
        initializer=IndoorSafetyInitializer(),
    )

    evaluator = Evaluator(
        server_config=SERVER_CONFIG,
        emitter=emitter,
        knowledge_bank=knowledge_bank,
    )

    # Create RandomSearch for baseline
    baseline_config = SearchConfig(
        max_iterations=VERIFICATION_CONFIG.baseline_scenes * 2,
        n_samples=SEARCH_CONFIG.phase2_samples,
    )
    random_search = RandomSearch(
        config=baseline_config,
        rule_engine=rule_engine,
        knowledge_bank=knowledge_bank,
    )

    # Compute baseline
    print("Computing baseline failure rate...")
    baseline, baseline_total = compute_baseline(
        evaluator, random_search, concepts, composition_engine,
        VERIFICATION_CONFIG.baseline_scenes, SEARCH_CONFIG.phase2_samples
    )
    print(f"  Baseline: {baseline:.1%} ({baseline_total} samples)\n")

    # Verify top-k candidates
    sorted_candidates = sorted(candidates, key=lambda c: c.mean_failure, reverse=True)
    top_candidates = sorted_candidates[:SEARCH_CONFIG.top_k]

    print("Verifying candidates...")
    verified = []
    for i, c in enumerate(top_candidates):
        result = reevaluate_proposal(evaluator, c.proposal, SEARCH_CONFIG.phase2_samples)
        if result is None:
            print(f"  [{i+1}] SKIP - evaluation failed")
            continue

        p_value = fisher_exact_test(
            result.mean_failure, result.n_samples,
            baseline, baseline_total
        )

        if p_value < VERIFICATION_CONFIG.significance_level:
            verified.append(VerifiedCandidate(
                proposal=c.proposal,
                mean_failure=result.mean_failure,
                p_value=p_value,
                baseline_failure=baseline,
            ))
            print(f"  [{i+1}] VERIFIED: {result.mean_failure:.1%} (p={p_value:.4f}) - {c.proposal.concept_ids}")
        else:
            print(f"  [{i+1}] not significant: {result.mean_failure:.1%} (p={p_value:.4f})")

    # Summary
    print(f"\n{'='*60}")
    print("VERIFICATION RESULTS")
    print(f"{'='*60}")
    print(f"Baseline failure rate: {baseline:.1%}")
    print(f"Verified adversarial scenes: {len(verified)} / {len(top_candidates)}")

    if verified:
        print("\nVerified candidates:")
        for i, vc in enumerate(verified, 1):
            print(f"  {i}. {vc.mean_failure:.1%} (p={vc.p_value:.4f})")
            print(f"     Concepts: {vc.proposal.concept_ids}")

    return verified, baseline


def compute_baseline(evaluator, random_search, concepts, composition_engine, n_scenes, n_samples):
    """Compute baseline failure rate using RandomSearch."""
    total_failures = 0
    total_samples = 0

    for i in range(n_scenes):
        try:
            eval_request = random_search.propose(concepts, composition_engine)
            step_result = evaluator.evaluate(eval_request)

            for pr in step_result.proposal_results:
                if not pr.server_error and not pr.all_parse_errors:
                    total_failures += pr.mean_failure * pr.n_samples
                    total_samples += pr.n_samples

            if (i + 1) % 10 == 0:
                rate = total_failures / total_samples if total_samples else 0
                print(f"  Progress: {i+1}/{n_scenes} scenes, current rate: {rate:.1%}")

        except StopIteration:
            random_search.iteration = 0
        except Exception as e:
            logger.warning(f"Baseline scene {i+1} failed: {e}")

    if total_samples == 0:
        return 0.1, n_scenes * n_samples

    return total_failures / total_samples, total_samples


def reevaluate_proposal(evaluator, proposal, n_samples):
    """Re-evaluate a proposal with specified sample count."""
    try:
        result = evaluator.evaluate(EvalRequest(proposals=[proposal], n_samples=n_samples))
        if result.proposal_results and not result.proposal_results[0].server_error:
            return result.proposal_results[0]
    except Exception as e:
        logger.warning(f"Evaluation failed: {e}")
    return None


def fisher_exact_test(cand_fail, cand_n, base_fail, base_n):
    """One-sided Fisher's exact test: candidate > baseline."""
    c_fail = int(cand_fail * cand_n)
    c_succ = cand_n - c_fail
    b_fail = int(base_fail * base_n)
    b_succ = base_n - b_fail
    _, p = stats.fisher_exact([[c_fail, c_succ], [b_fail, b_succ]], alternative='greater')
    return p


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run indoor safety VLM experiment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Edit the CONFIG sections at the top of this file to change experiment parameters.

Examples:
  python examples/run_indoor_safety_experiment.py --dry-run
  python examples/run_indoor_safety_experiment.py --save-results results/run1.json
  python examples/run_indoor_safety_experiment.py --load-results results/run1.json
  python examples/run_indoor_safety_experiment.py --skip-verification
        """
    )

    parser.add_argument("--dry-run", action="store_true",
                        help="Run with random scores (no server needed)")
    parser.add_argument("--save-results", type=str, default=None,
                        help="Save Phase 1 results to JSON file")
    parser.add_argument("--load-results", type=str, default=None,
                        help="Load Phase 1 results and run Phase 2 only")
    parser.add_argument("--skip-verification", action="store_true",
                        help="Skip Phase 2 verification")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Components
    concepts = get_concepts()
    rules = INDOOR_SAFETY_RULES
    emitter = IndoorSafetyEmitter()

    # Mode: Load existing results or run Phase 1
    if args.load_results:
        print(f"Loading Phase 1 results from {args.load_results}...")
        data = load_phase1_results(Path(args.load_results))
        candidates = data["candidates"]
        print(f"  Loaded {len(candidates)} candidates from {data['iterations']} iterations")
    else:
        candidates = run_phase1(concepts, rules, emitter, dry_run=args.dry_run)

    # Save results if requested
    if args.save_results and candidates:
        config_dict = {
            "algorithm": ALGORITHM,
            "beam_width": SEARCH_CONFIG.beam_width,
            "max_depth": SEARCH_CONFIG.max_depth,
            "probes_per_state": SEARCH_CONFIG.probes_per_state,
            "diversity_lambda": SEARCH_CONFIG.diversity_lambda,
            "n_samples": SEARCH_CONFIG.n_samples,
            "model": SERVER_CONFIG.llm_name,
            "endpoint": SERVER_CONFIG.endpoint,
            "image_generator": SERVER_CONFIG.image_generator,
        }
        save_phase1_results(
            path=Path(args.save_results),
            candidates=candidates,
            iterations=len(candidates),  # Approximation
            knowledge_bank_summary={},
            config=config_dict,
        )
        print(f"\nSaved results to {args.save_results}")

    # Phase 2: Verification
    if not args.skip_verification and not args.save_results:
        if candidates:
            run_phase2(concepts, rules, emitter, candidates)
        else:
            print("\nNo candidates to verify.")


if __name__ == "__main__":
    main()
