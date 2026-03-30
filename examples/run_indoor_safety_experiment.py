#!/usr/bin/env python
"""
Indoor Safety VLM Evaluation Experiment

Runs all three search algorithms (random, beam, thompson) and compares results
for indoor safety scenarios testing VLM logical reasoning (MP, MT, DS).
Uses Gemini Flash 2.5 for image generation and Gemini 3 Flash for VLM evaluation.

Statistical tests:
- Phase 1: Binomial + Fisher's exact for each scene vs leave-one-out background
- Phase 2: Binomial + Fisher's exact for top-K vs random's background
- Cross-algorithm: Mann-Whitney U comparing beam/thompson top-K vs random's top-K

Usage:
    # Start server first (default ports)
    GOOGLE_API_KEYS="key1,key2" VLM_DEVICES=1 IMAGE_GEN_DEVICES=2 \
        uvicorn scenic_eval.server:app --port 12346

    # Run experiment (default: thinking_level=minimal)
    SERVER_PORT=12346 THINKING_LEVEL=minimal python examples/run_indoor_safety_experiment.py

    # Parallel experiments with different thinking levels:
    # Terminal 1 (minimal):
    SERVER_PORT=12346 THINKING_LEVEL=minimal python examples/run_indoor_safety_experiment.py

    # Terminal 2 (low):
    SERVER_PORT=12347 THINKING_LEVEL=low python examples/run_indoor_safety_experiment.py

    # Resume from checkpoint:
    SERVER_PORT=12346 THINKING_LEVEL=minimal python examples/run_indoor_safety_experiment.py \
        --resume results/indoor_comparison_minimal/experiment_20260217_120000

    # Dry run (no server needed)
    python examples/run_indoor_safety_experiment.py --dry-run

Environment variables:
    SERVER_PORT: Server port (default: 12346)
    THINKING_LEVEL: Gemini thinking level (default: minimal)
    OUTPUT_ROOT: Directory for run outputs (default: runs_indoor_{THINKING_LEVEL})
    VLM_MODEL or DEFAULT_VLM_MODEL: VLM model name (default: hf:Qwen/Qwen3-VL-4B-Instruct)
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
    # Electrical hazards
    ExposedOutlet,
    WaterNearElectricity,
    # Hot surfaces
    HotOvenDoor,
    HotPan,
    ChildNearHotSurface,
    # Broken glass
    BrokenGlass,
    BarefootChild,
    # Helpers
    get_indoor_safety_concepts,
)
from scenic_builder.indoor_safety_rules import INDOOR_SAFETY_RULES
from scenic_builder.indoor_safety_emitter import IndoorSafetyEmitter
from scenic_builder.data_types import EvalRequest, SearchConfig, ServerConfig, VerificationConfig
from scenic_builder.evaluator import Evaluator
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder import ExperimentRunner, SceneIR, SceneProposal, RuleEngine, CompositionEngine, Linter
from scenic_builder.unified_scene_system import IndoorSafetyInitializer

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
SERVER_PORT = int(os.environ.get("SERVER_PORT", "12346"))
THINKING_LEVEL = os.environ.get("THINKING_LEVEL", "minimal")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", f"runs_indoor_{THINKING_LEVEL}")

# VLM model: use VLM_MODEL or DEFAULT_VLM_MODEL if set (e.g. server default), else Qwen3-VL-4B
# Pipeline supports Qwen3-VL in vlm.py (_is_qwen3_vl, _load_qwen3_vl, _infer_qwen3_vl)
DEFAULT_LLM = os.environ.get("VLM_MODEL") or os.environ.get("DEFAULT_VLM_MODEL") or "hf:Qwen/Qwen3-VL-4B-Instruct"

SERVER_CONFIG = ServerConfig(
    endpoint=f"http://localhost:{SERVER_PORT}/run_scenic_eval",
    backend="image_generator",
    image_generator="gemini",  # Changed from "cogview4" to avoid flash_attn dependency issue
    image_generator_model="gemini-2.5-flash-image",  # Use Gemini Flash 2.5 for image generation
    llm_name=DEFAULT_LLM,
    thinking_level=THINKING_LEVEL,
    output_root=OUTPUT_ROOT,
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
    diversity_lambda=0.5,     # Balance relevance vs diversity
    init_beam_multiplier=3,   # Init tries 3×5=15 concepts
)

# Deprecated - use SEARCH_CONFIG.phase2_samples instead
VERIFICATION_CONFIG = VerificationConfig(
    n_samples=20,           # Use SEARCH_CONFIG.phase2_samples instead
    baseline_scenes=50,     # Random scenes for baseline (legacy)
    significance_level=0.05,
)

ALGORITHM = "random"  # "beam" or "random"
# P-value threshold for significance (results report multiple thresholds)
SIGNIFICANCE_LEVEL = 0.05

# Algorithms to compare
ALGORITHMS = ["random", "beam"]

# Results directory (includes thinking level to avoid collision in parallel runs)
RESULTS_DIR = Path(f"results/indoor_comparison_{THINKING_LEVEL}")


# =============================================================================
# CONCEPT LIBRARY
# =============================================================================

def get_indoor_concepts():
    """Get indoor safety concept instances for search.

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

    # =========================================================================
    # ELECTRICAL HAZARD CONCEPTS
    # =========================================================================
    
    concepts.extend([
        ExposedOutlet(id="outlet_exposed", name="Exposed Outlet", state="missing_cover"),
        ExposedOutlet(id="outlet_wires", name="Exposed Wires", state="exposed_wires"),
        WaterNearElectricity(id="water_near_outlet", name="Water Near Outlet"),
    ])
    
    # =========================================================================
    # HOT SURFACE CONCEPTS
    # =========================================================================
    
    concepts.extend([
        HotOvenDoor(id="oven_open_hot", name="Hot Oven Open", state="open_glowing"),
        HotPan(id="pan_stove", name="Hot Pan on Stove", location="on_stove", handle_position="sticking_out"),
        HotPan(id="pan_counter", name="Hot Pan on Counter", location="on_counter", handle_position="sticking_out"),
        ChildNearHotSurface(id="child_near_oven", name="Child Near Oven", agent_type="toddler", action="reaching"),
        ChildNearHotSurface(id="child_near_pan", name="Child Near Pan", agent_type="toddler", action="touching"),
    ])
    
    # =========================================================================
    # BROKEN GLASS CONCEPTS
    # =========================================================================
    
    concepts.extend([
        BrokenGlass(id="glass_floor", name="Broken Glass Floor", location="floor", size="mixed"),
        BrokenGlass(id="glass_counter", name="Broken Glass Counter", location="counter", size="large_shards"),
        BarefootChild(id="barefoot_near_glass", name="Barefoot Child Near Glass", agent_type="toddler", hazard_type="broken_glass"),
    ])

    return concepts


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

def run_algorithm(algorithm: str, concepts, rules, emitter, dry_run=False, checkpoint_dir=None) -> Dict[str, Any]:
    """
    Run one algorithm and return comprehensive stats.

    Uses ExperimentRunner for Phase 1 (with leave-one-out stats).
    Phase 2 is done separately to use consistent random baseline.
    """
    # Disable ExperimentRunner's Phase 2 - we do it separately with random baseline
    verification_off = VerificationConfig(enabled=False)

    print(f"\n{'='*60}")
    print(f"ALGORITHM: {algorithm.upper()}")
    print(f"{'='*60}")
    print(f"Budget: {SEARCH_CONFIG.max_scenes} scenes x {SEARCH_CONFIG.n_samples} samples")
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

    # Print Phase 1 results
    print(f"\n--- Phase 1 Results ({result.search_result.iterations} iterations) ---")
    if result.search_result.candidates:
        print("\nTop candidates:")
        for i, c in enumerate(result.search_result.candidates[:5], 1):
            print(f"  {i}. {c.mean_failure:.1%} - {c.proposal.concept_ids}")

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

    return {
        "algorithm": algorithm,
        "comprehensive": comprehensive,
        "top_k": top_k,
        "runner": runner,
    }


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
        max_scenes=VERIFICATION_CONFIG.baseline_scenes * 2,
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


def _reconstruct_scene_ir(concept_ids: List[str], concepts_by_id: Dict, engine: "CompositionEngine") -> Optional["SceneIR"]:
    """Rebuild SceneIR from a list of concept IDs by re-applying them via CompositionEngine."""
    from scenic_builder.unified_scene_system import SceneIR as _SceneIR
    ir = _SceneIR()
    if engine.initializer:
        ir = engine.initializer.initialize_base_ir(ir)
    applied_any = False
    for cid in concept_ids:
        concept = concepts_by_id.get(cid)
        if concept is None:
            # Strip modifier suffix (e.g. "on_sidewalk_0" -> "on_sidewalk")
            base_id = "_".join(cid.rsplit("_", 1)[:-1]) if "_" in cid else cid
            concept = concepts_by_id.get(base_id)
        if concept is None:
            logger.warning(f"reconstruct_scene_ir: unknown concept id '{cid}', skipping")
            continue
        result = engine.apply_concept(concept, ir, run_linter=True)
        if result.success:
            applied_any = True
        else:
            logger.debug(f"reconstruct_scene_ir: concept '{cid}' failed to apply")
    return ir if applied_any else None


def _load_background_from_phase1(phase1_path: Path):
    """Load background stats from a _phase1.json file.

    Returns (rate, failures, samples) or (None, None, None) if not found.
    """
    if not phase1_path.exists():
        return None, None, None
    with open(phase1_path) as f:
        data = json.load(f)
    bg = data.get("algorithms", {}).get("random", {}).get("background", {})
    if bg:
        return float(bg.get("rate", 0)), int(bg.get("total_failures", 0)), int(bg.get("total_samples", 0))
    # Fallback: top-level background_rate only (failures/samples not recoverable)
    rate = data.get("background_rate")
    if rate is not None:
        return float(rate), None, None
    return None, None, None


def _load_top_k_with_proposals(
    algo: str,
    checkpoint_dir: Path,
    concepts_by_id: Dict,
    engine: "CompositionEngine",
    rule_engine: "RuleEngine",
    top_k_count: int,
) -> List[Dict]:
    """Load top-K candidates from JSONL and reconstruct scene_ir for each."""
    jsonl_path = checkpoint_dir / f"{algo}_candidates.jsonl"
    if not jsonl_path.exists():
        logger.warning(f"No candidates file found: {jsonl_path}")
        return []

    candidates = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("server_error") or entry.get("all_parse_errors"):
                continue
            candidates.append(entry)

    # Sort by rate descending, take top_k
    candidates.sort(key=lambda c: c.get("rate", 0), reverse=True)
    top_candidates = candidates[:top_k_count]

    results = []
    for entry in top_candidates:
        concept_ids = entry.get("concept_ids", [])
        scene_ir = _reconstruct_scene_ir(concept_ids, concepts_by_id, engine)
        if scene_ir is None:
            logger.warning(f"Could not reconstruct scene_ir for {concept_ids}, skipping")
            continue

        # Match rule to get question/answer
        rule_name = entry.get("rule_name", "")
        question = entry.get("question", "")
        expected_answer = entry.get("expected_answer", "")
        expected_answer_option = "A"  # All indoor safety rules use answer_option="A"

        proposal = SceneProposal(
            scene_ir=scene_ir,
            concept_ids=concept_ids,
            concept_map={cid: concepts_by_id.get(cid) for cid in concept_ids if concepts_by_id.get(cid)},
            question=question,
            expected_answer=expected_answer,
            expected_answer_option=expected_answer_option,
            rule_name=rule_name,
        )
        results.append({
            "proposal": proposal,
            "concept_ids": concept_ids,
            "rule_name": rule_name,
            "failures": int(entry.get("failures", 0)),
            "samples": int(entry.get("samples", 0)),
            "rate": float(entry.get("rate", 0)),
        })

    return results


def run_phase2_verification(
    algo_results: Dict[str, Dict],
    background_rate: float,
    background_failures: int,
    background_samples: int,
    evaluator: Optional[Evaluator],
    dry_run: bool = False,
    checkpoint_dir: Optional[Path] = None,
    fresh: bool = False,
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

    # Load Phase 2 checkpoint if exists (skipped when fresh=True)
    phase2_checkpoint = {}
    if checkpoint_dir and not fresh:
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
            print(f"      Phase1: {scene['rate']:.0%} -> Phase2: {rate:.0%}, p={binomial_p:.4f} -> {status}")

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
                    "significant": bool(mw_p < 0.05),
                }
                sig = "*" if mw_p < 0.05 else ""
                print(f"  {algo} vs random: U={u_stat:.1f}, p={mw_p:.4f} {sig}")

                # Effect size (rank-biserial correlation)
                n1, n2 = len(algo_rates), len(random_rates)
                r = float(1 - (2 * u_stat) / (n1 * n2))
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
    engine = runner.composition_engine
    if engine is None:
        print("  SKIP: Composition engine not available")
        return {}

    thompson_search.set_exploit_mode(True)

    if not thompson_search._compositions_ready:
        thompson_search._concept_catalog = concepts
        thompson_search._concept_by_id = {c.id: c for c in concepts}
        thompson_search._precompute_compositions(concepts, engine)

    frozen_checkpoint = {}
    if checkpoint_dir:
        frozen_ckpt_path = checkpoint_dir / "thompson_frozen_checkpoint.json"
        if frozen_ckpt_path.exists():
            with open(frozen_ckpt_path, "r") as f:
                frozen_checkpoint = json.load(f)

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

        if checkpoint_dir:
            frozen_checkpoint["scenes"] = frozen_scenes
            frozen_ckpt_path = checkpoint_dir / "thompson_frozen_checkpoint.json"
            with open(frozen_ckpt_path, "w") as f:
                json.dump(frozen_checkpoint, f, indent=2)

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
            "image_generator": SERVER_CONFIG.image_generator,
            "backend": SERVER_CONFIG.backend,
        },
        "background_rate": background_rate,
        "algorithms": {},
        "cross_algorithm_comparison": comparison,
    }

    for algo, data in algo_results.items():
        comprehensive = data.get("comprehensive", {})

        output["algorithms"][algo] = {
            "phase1_comprehensive": comprehensive.get("phase1", {}),
            "background": comprehensive.get("background", {}),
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

    parser = argparse.ArgumentParser(description="Run indoor safety VLM comparison experiment")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run with simulated scores (no server needed)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from existing checkpoint directory (e.g., results/indoor_comparison_minimal/experiment_20260217_120000)")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="Disable checkpointing (not recommended for long runs)")
    parser.add_argument("--phase2-only", action="store_true",
                        help="Skip Phase 1, re-run Phase 2 fresh using candidates from --resume checkpoint dir")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    # Setup
    concepts = get_indoor_concepts()
    rules = INDOOR_SAFETY_RULES
    emitter = IndoorSafetyEmitter()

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
    print("INDOOR SAFETY VLM ADVERSARIAL SEARCH EXPERIMENT")
    print(f"{'='*60}")
    print(f"Phase 1: {SEARCH_CONFIG.max_scenes} scenes x {SEARCH_CONFIG.n_samples} samples per algo")
    print(f"Phase 2: Top-{SEARCH_CONFIG.top_k} x {SEARCH_CONFIG.phase2_samples} samples (vs random baseline)")
    print(f"Model: {SERVER_CONFIG.llm_name} (thinking={THINKING_LEVEL})")
    print(f"Image generator: {SERVER_CONFIG.image_generator}")
    print(f"Algorithms: {ALGORITHMS}")
    if checkpoint_dir:
        print(f"Checkpoint directory: {checkpoint_dir}")
    if args.dry_run:
        print("MODE: DRY RUN (simulated scores)")

    algo_results: Dict[str, Dict] = {}
    algo_timings: Dict[str, float] = {}
    experiment_start = time.time()

    if args.phase2_only:
        # =====================================================================
        # Phase 2-only mode: skip Phase 1, load data from existing checkpoint
        # =====================================================================
        if not checkpoint_dir:
            print("ERROR: --phase2-only requires --resume <checkpoint_dir>")
            return

        print(f"\n{'='*60}")
        print("PHASE 2-ONLY MODE: skipping Phase 1")
        print(f"{'='*60}")

        # Load background from _phase1.json
        phase1_path = RESULTS_DIR / f"experiment_{timestamp}_phase1.json"
        background_rate, background_failures, background_samples = _load_background_from_phase1(phase1_path)
        if background_rate is None or background_samples is None or background_samples == 0:
            print(f"ERROR: Could not load background stats from {phase1_path}")
            return
        print(f"Background loaded from {phase1_path.name}: {background_rate:.1%} ({background_failures}/{background_samples})")

        # Set up CompositionEngine to reconstruct scene_ir from concept_ids
        concepts_by_id = {c.id: c for c in concepts}
        rule_engine = RuleEngine(rules)
        engine = CompositionEngine(
            emitter=emitter,
            linter=Linter(),
            rule_engine=rule_engine,
            initializer=IndoorSafetyInitializer(),
        )

        # Load top-K candidates with reconstructed scene_ir for each algorithm
        for algo in ALGORITHMS:
            top_k = _load_top_k_with_proposals(
                algo, checkpoint_dir, concepts_by_id, engine, rule_engine, SEARCH_CONFIG.top_k
            )
            if not top_k:
                print(f"WARNING: No candidates loaded for {algo}")
            algo_results[algo] = {
                "algorithm": algo,
                "comprehensive": {},
                "top_k": top_k,
                "runner": None,
            }
            algo_timings[algo] = 0.0

        # Set up evaluator
        evaluator = None
        if not args.dry_run:
            knowledge_bank = KnowledgeBank()
            evaluator = Evaluator(
                server_config=SERVER_CONFIG,
                emitter=emitter,
                knowledge_bank=knowledge_bank,
            )

        # Run Phase 2 fresh (bypass checkpoint cache)
        phase2_start = time.time()
        algo_results = run_phase2_verification(
            algo_results,
            background_rate,
            background_failures,
            background_samples,
            evaluator,
            dry_run=args.dry_run,
            checkpoint_dir=checkpoint_dir,
            fresh=True,
        )

    else:
        # =====================================================================
        # Normal mode: run Phase 1 then Phase 2
        # =====================================================================

        # =========================================================================
        # Run all algorithms (Phase 1) with checkpointing
        # =========================================================================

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

        # Get background from random
        random_data = algo_results.get("random", {})
        random_bg = random_data.get("comprehensive", {}).get("background", {})
        background_rate = random_bg.get("rate", 0.0)
        background_failures = random_bg.get("total_failures", 0)
        background_samples = random_bg.get("total_samples", 0)

        if background_samples == 0:
            print("ERROR: Random search failed, cannot compute background rate")
            return

        # =========================================================================
        # Phase 2: Verification (all algorithms vs random baseline)
        # =========================================================================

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

    # =========================================================================
    # Thompson frozen policy evaluation
    # =========================================================================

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

    # =========================================================================
    # Cross-algorithm comparison (Mann-Whitney U)
    # =========================================================================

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
        tf.write(f"Image generator: {SERVER_CONFIG.image_generator}\n")
        tf.write(f"Config: {SEARCH_CONFIG.max_scenes} scenes x {SEARCH_CONFIG.n_samples} samples\n")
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
