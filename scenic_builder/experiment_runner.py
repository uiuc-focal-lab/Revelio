"""
ExperimentRunner - Orchestrates adversarial scene generation.

Usage:
    runner = ExperimentRunner(
        concepts=get_indoor_safety_concepts(),
        rules=INDOOR_SAFETY_RULES,
        emitter=IndoorSafetyEmitter(),
        server_config=ServerConfig(endpoint="http://localhost:8000/run_scenic_eval"),
    )
    result = runner.run()
"""

from __future__ import annotations

import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib import request, error
from urllib.parse import urlparse

from scipy.stats import binomtest, fisher_exact

from scenic_builder.data_types import (
    ComprehensiveResults, EvalRequest, ExperimentResult, Phase1Summary,
    Phase2SceneStats, Phase2Summary, ProposalResult, SceneProposal, SceneStats,
    SearchConfig, SearchResult, ServerConfig, StepResult,
    VerificationConfig, VerifiedCandidate,
)
from scenic_builder.knowledge_bank import KnowledgeBank
from scenic_builder.search import create_search_algorithm
from scenic_builder.unified_scene_system import (
    CompositionEngine, Concept, Emitter, Linter, Rule, RuleEngine, SceneIR,
)
from scenic_builder.scenic_emitter import ScenicInitializer
from scenic_builder.unified_scene_system import IndoorSafetyInitializer

logger = logging.getLogger(__name__)


class ConfigurationError(Exception):
    """Raised when experiment configuration is invalid."""
    pass


class ServerUnreachableError(Exception):
    """Raised when the evaluation server cannot be reached."""
    pass


def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Benjamini-Hochberg FDR correction.

    Returns list of booleans indicating which p-values are significant
    after controlling FDR at level alpha.
    """
    n = len(p_values)
    if n == 0:
        return []

    # Sort p-values and track original indices
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])

    # Find largest k where p_k <= k/n * alpha
    significant = [False] * n
    max_k = -1

    for k, (orig_idx, p) in enumerate(indexed, start=1):
        threshold = k / n * alpha
        if p <= threshold:
            max_k = k

    # All p-values with rank <= max_k are significant
    if max_k > 0:
        for k, (orig_idx, p) in enumerate(indexed[:max_k], start=1):
            significant[orig_idx] = True

    return significant


class ExperimentRunner:
    """
    Orchestrates adversarial scene generation with two phases:
    1. Search: Find adversarial scenes using beam/random/thompson search
    2. Verification: Statistically validate top-k candidates

    Computes comprehensive statistics including:
    - Binomial test (scene failure rate vs background)
    - Fisher's exact test (2x2 contingency table)
    - Mann-Whitney U test (phase 2 only)
    - Multiple p-value thresholds (0.05, 0.01, 0.001)
    - Benjamini-Hochberg FDR correction
    """

    def __init__(
        self,
        concepts: List[Concept],
        rules: List[Rule],
        emitter: Emitter,
        server_config: ServerConfig,
        search_config: Optional[SearchConfig] = None,
        verification_config: Optional[VerificationConfig] = None,
        algorithm: str = "beam",
        dry_run: bool = False,
        checkpoint_dir: Optional[str] = None,
    ):
        self.concepts = concepts
        self.rules = rules
        self.emitter = emitter
        self.server_config = server_config
        self.search_config = search_config or SearchConfig()
        self.verification_config = verification_config or VerificationConfig()
        self.algorithm_name = algorithm
        self.server_config.algorithm = algorithm  # propagate so it reaches server_request.log
        self.dry_run = dry_run
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        self.knowledge_bank: Optional[KnowledgeBank] = None
        self.rule_engine: Optional[RuleEngine] = None
        self.composition_engine: Optional[CompositionEngine] = None
        self.search = None
        self.evaluator = None

    def run(self) -> ExperimentResult:
        """Run the full experiment with comprehensive Phase 1 statistics.

        Note: Phase 2 verification (top-k with more samples) should be done
        by the orchestrator (e.g., run_driving_experiment.py) which uses a
        consistent baseline across all algorithms (from random search).
        ExperimentRunner only handles Phase 1 (search + per-scene stats).

        Checkpointing:
        - If checkpoint_dir is set and algorithm is already complete, returns cached result
        - If checkpoint exists, resumes from checkpoint
        - Saves checkpoint after each iteration for crash recovery
        """
        self._validate()
        self._initialize()

        # Check if already complete (skip if checkpoint exists).
        # Guard against stale completion markers from previously interrupted runs.
        if self.checkpoint_dir and self.search.is_complete(self.checkpoint_dir):
            has_state = self.search.load_checkpoint(self.checkpoint_dir)
            if has_state and self.search.is_done():
                logger.info(f"Algorithm {self.algorithm_name} already complete, loading cached results")
                return self._load_completed_result()
            logger.warning(
                "Found completion marker but checkpoint is not done yet "
                f"(scenes={self.search.scenes_evaluated}/{self.search_config.max_scenes}); resuming."
            )

        # Try to resume from checkpoint
        if self.checkpoint_dir and self.search.load_checkpoint(self.checkpoint_dir):
            # Reload previously saved candidates
            n_loaded = self.search.reload_candidates_from_jsonl(self.checkpoint_dir)
            logger.info(f"Resumed {self.algorithm_name} from checkpoint (loaded {n_loaded} candidates)")
        else:
            logger.info(f"Starting fresh: {len(self.concepts)} concepts, algo={self.algorithm_name}")

        # Phase 1: Search (with checkpointing)
        search_result = self._run_search()

        # Mark algorithm complete only when budget is actually exhausted.
        # If the loop exits early (e.g., repeated infra errors), keep it resumable.
        if self.checkpoint_dir and self.search.is_done():
            self.search.mark_complete(self.checkpoint_dir)
            import pickle
            kb_path = Path(self.checkpoint_dir) / f"{self.algorithm_name}_knowledge_bank.pkl"
            with open(kb_path, "wb") as f:
                pickle.dump(self.knowledge_bank, f)

        # Compute Phase 1 statistics (leave-one-out for each scene)
        comprehensive = self._compute_phase1_comprehensive_stats(search_result)

        result = ExperimentResult(
            search_result=search_result,
            verified_candidates=[],  # Phase 2 done by orchestrator
            baseline_failure=comprehensive["background"]["rate"],
            knowledge_bank_summary=self.knowledge_bank.get_summary(),
        )

        # Attach comprehensive results
        result.comprehensive = comprehensive

        self._log_summary(result, comprehensive)
        return result

    def _load_completed_result(self) -> ExperimentResult:
        """Load results from a completed checkpoint."""
        # Load search state (needed for Thompson frozen policy eval)
        self.search.load_checkpoint(self.checkpoint_dir)

        # Load candidates from JSONL
        candidates_data = self.search.load_candidates_jsonl(self.checkpoint_dir)

        # Convert to ProposalResult-like structure for stats computation
        # Note: We don't have full ProposalResult, but we have enough for stats
        from scenic_builder.data_types import ProposalResult, SceneProposal

        candidates = []
        for c in candidates_data:
            # Create minimal proposal for stats
            proposal = SceneProposal(
                scene_ir=None,
                concept_ids=c["concept_ids"],
                concept_map={},
                question=c.get("question", ""),
                expected_answer=c.get("expected_answer", ""),
                expected_answer_option="",
                rule_name=c.get("rule_name", ""),
            )
            result = ProposalResult(
                proposal=proposal,
                mean_failure=c["rate"],
                variance=c.get("variance", 0),
                n_samples=c["samples"],
                server_error=c.get("server_error", False),
                all_parse_errors=c.get("all_parse_errors", False),
            )
            candidates.append(result)

        search_result = SearchResult(
            candidates=candidates,
            history=[],
            iterations=len(candidates),
            knowledge_bank_summary={},
        )

        comprehensive = self._compute_phase1_comprehensive_stats(search_result)

        return ExperimentResult(
            search_result=search_result,
            verified_candidates=[],
            baseline_failure=comprehensive["background"]["rate"],
            knowledge_bank_summary={},
            comprehensive=comprehensive,
        )

    def _compute_phase1_comprehensive_stats(self, search_result: SearchResult) -> Dict[str, Any]:
        """Compute Phase 1 statistics for all scenes (leave-one-out tests).

        Phase 2 verification is NOT done here - it should be handled by the
        orchestrator which uses a consistent baseline (from random search)
        across all algorithms.
        """
        all_candidates = search_result.candidates

        if not all_candidates:
            return self._empty_comprehensive_stats()

        # Compute background rate from all phase 1 samples
        total_failures = sum(
            int(c.mean_failure * c.n_samples)
            for c in all_candidates
            if not c.server_error and not c.all_parse_errors
        )
        total_samples = sum(
            c.n_samples
            for c in all_candidates
            if not c.server_error and not c.all_parse_errors
        )
        background_rate = total_failures / total_samples if total_samples > 0 else 0.0

        # Phase 1: Compute stats for all scenes (leave-one-out)
        phase1_scenes, phase1_summary = self._compute_phase1_stats(
            all_candidates, background_rate, total_failures, total_samples
        )

        return {
            "config": {
                "phase1_scenes": self.search_config.max_scenes,
                "phase1_samples": self.search_config.n_samples,
                "model": self.server_config.llm_name,
                "algorithm": self.algorithm_name,
            },
            "background": {
                "total_failures": total_failures,
                "total_samples": total_samples,
                "rate": background_rate,
            },
            "phase1": {
                "summary": phase1_summary,
                "scenes": phase1_scenes,
            },
            "algorithm_name": self.algorithm_name,
            "timestamp": datetime.now().isoformat(),
        }

    def _compute_phase1_stats(
        self,
        candidates: List[ProposalResult],
        background_rate: float,
        total_failures: int,
        total_samples: int,
    ) -> Tuple[List[Dict], Dict]:
        """Compute phase 1 statistics for all scenes.

        Uses leave-one-out background rate for both tests to avoid
        circular dependency (scene shouldn't be in its own background).
        """
        scenes = []
        binomial_pvalues = []
        fisher_pvalues = []

        for c in candidates:
            if c.server_error or c.all_parse_errors:
                continue

            failures = int(c.mean_failure * c.n_samples)
            samples = c.n_samples
            rate = c.mean_failure

            # Leave-one-out: compute background excluding this scene
            loo_failures = total_failures - failures
            loo_samples = total_samples - samples
            loo_rate = loo_failures / loo_samples if loo_samples > 0 else background_rate

            # Binomial test: is this scene's failure rate > leave-one-out background?
            binom_result = binomtest(failures, samples, loo_rate, alternative='greater')
            binomial_p = binom_result.pvalue

            # Fisher's exact test: 2x2 contingency table (already leave-one-out)
            # [[scene_fail, scene_success], [bg_fail, bg_success]]
            scene_success = samples - failures
            bg_fail = loo_failures
            bg_success = loo_samples - loo_failures

            # Ensure non-negative values
            bg_fail = max(0, bg_fail)
            bg_success = max(0, bg_success)

            _, fisher_p = fisher_exact(
                [[failures, scene_success], [bg_fail, bg_success]],
                alternative='greater'
            )

            scene_stats = {
                "concept_ids": c.proposal.concept_ids,
                "rule_name": c.proposal.rule_name,
                "failures": failures,
                "samples": samples,
                "rate": rate,
                "binomial_p": binomial_p,
                "fisher_p": fisher_p,
            }
            scenes.append(scene_stats)
            binomial_pvalues.append(binomial_p)
            fisher_pvalues.append(fisher_p)

        # Compute FDR-adjusted significance
        fdr_binomial = benjamini_hochberg(binomial_pvalues, alpha=0.05)
        fdr_fisher = benjamini_hochberg(fisher_pvalues, alpha=0.05)

        # Count significant at each threshold
        summary = {
            "total_scenes": len(scenes),
            "total_samples": total_samples,
            "background_rate": background_rate,
            "significant_p05_binomial": sum(1 for p in binomial_pvalues if p < 0.05),
            "significant_p01_binomial": sum(1 for p in binomial_pvalues if p < 0.01),
            "significant_p001_binomial": sum(1 for p in binomial_pvalues if p < 0.001),
            "significant_p05_fisher": sum(1 for p in fisher_pvalues if p < 0.05),
            "significant_p01_fisher": sum(1 for p in fisher_pvalues if p < 0.01),
            "significant_p001_fisher": sum(1 for p in fisher_pvalues if p < 0.001),
            "significant_fdr05_binomial": sum(fdr_binomial),
            "significant_fdr05_fisher": sum(fdr_fisher),
        }

        return scenes, summary

    def _empty_comprehensive_stats(self) -> Dict[str, Any]:
        """Return empty comprehensive stats structure."""
        return {
            "config": {},
            "background": {"total_failures": 0, "total_samples": 0, "rate": 0.0},
            "phase1": {"summary": self._empty_phase1_summary(), "scenes": []},
            "algorithm_name": self.algorithm_name,
            "timestamp": datetime.now().isoformat(),
        }

    def _empty_phase1_summary(self) -> Dict:
        return {
            "total_scenes": 0,
            "total_samples": 0,
            "background_rate": 0.0,
            "significant_p05_binomial": 0,
            "significant_p01_binomial": 0,
            "significant_p001_binomial": 0,
            "significant_p05_fisher": 0,
            "significant_p01_fisher": 0,
            "significant_p001_fisher": 0,
            "significant_fdr05_binomial": 0,
            "significant_fdr05_fisher": 0,
        }

    def _validate(self) -> None:
        """Validate configuration before starting."""
        if not self.concepts:
            raise ConfigurationError("No concepts provided.")
        if not self.rules:
            raise ConfigurationError("No rules provided.")
        if self.emitter is None:
            raise ConfigurationError("No emitter provided.")

        emitter_type = type(self.emitter).__name__
        expected = self.server_config.get_expected_emitter_type()
        if expected != "unknown" and emitter_type != expected:
            raise ConfigurationError(
                f"Emitter/Backend mismatch: {emitter_type} with backend='{self.server_config.backend}' "
                f"(expected {expected})"
            )

        if not self.dry_run:
            self._check_server_reachable()

    def _check_server_reachable(self) -> None:
        """Check if server is reachable."""
        endpoint = self.server_config.endpoint
        try:
            parsed = urlparse(endpoint)
            health_url = f"{parsed.scheme}://{parsed.netloc}/health"
            req = request.Request(health_url, method="GET")
            req.add_header("User-Agent", "ExperimentRunner/1.0")
            with request.urlopen(req, timeout=5):
                pass
        except error.URLError as e:
            raise ServerUnreachableError(
                f"Cannot reach server at {endpoint}: {e.reason}\n"
                f"Start with: uvicorn scenic_eval.server:app --port 8000"
            )
        except Exception:
            pass  # Other errors - warn but continue

    def _initialize(self) -> None:
        """Initialize internal components."""
        self.knowledge_bank = KnowledgeBank()
        self.rule_engine = RuleEngine(self.rules)

        # Select initializer based on backend
        if self.server_config.backend == "carla":
            initializer = ScenicInitializer()
        else:
            # image_generator backend uses IndoorSafetyInitializer
            initializer = IndoorSafetyInitializer()

        self.composition_engine = CompositionEngine(
            emitter=self.emitter,
            linter=Linter(),
            rule_engine=self.rule_engine,
            initializer=initializer,
        )

        from scenic_builder.evaluator import Evaluator, MockEvaluator
        if self.dry_run:
            self.evaluator = MockEvaluator(
                server_config=self.server_config,
                emitter=self.emitter,
                knowledge_bank=self.knowledge_bank,
            )
        else:
            self.evaluator = Evaluator(
                server_config=self.server_config,
                emitter=self.emitter,
                knowledge_bank=self.knowledge_bank,
            )

        self.search = create_search_algorithm(
            algorithm=self.algorithm_name,
            config=self.search_config,
            rule_engine=self.rule_engine,
            knowledge_bank=self.knowledge_bank,
        )

    def _run_search(self) -> SearchResult:
        """Phase 1: Run search to find adversarial scenes.

        If checkpoint_dir is set:
        - Appends each candidate to JSONL immediately (crash-safe)
        - Saves search state checkpoint after each iteration
        """
        iteration = self.search.iteration  # May be non-zero if resumed
        consecutive_errors = 0
        max_consecutive_errors = 50  # Safety cap to prevent infinite error loops
        while not self.search.is_done():
            iteration += 1
            try:
                eval_request = self.search.propose(self.concepts, self.composition_engine)
                step_result = self.evaluator.evaluate(eval_request)

                # Save ALL valid proposals to JSONL (crash-safe)
                # Not just the best - beam evaluates many per iteration
                valid_count = 0
                for pr in step_result.proposal_results:
                    if not pr.server_error and not pr.all_parse_errors:
                        valid_count += 1
                        if self.checkpoint_dir:
                            self.search.append_candidate_jsonl(self.checkpoint_dir, pr)

                best = step_result.best_proposal
                if best:
                    logger.info(f"[{iteration}] best={best.mean_failure:.1%} concepts={best.proposal.concept_ids} ({valid_count} valid proposals)")

                # Track consecutive errors for safety cap
                if valid_count > 0:
                    consecutive_errors = 0
                else:
                    consecutive_errors += 1
                    if consecutive_errors >= max_consecutive_errors:
                        logger.error(f"Aborting: {max_consecutive_errors} consecutive errors")
                        break

                self.search.update(step_result)

                # Save state checkpoint after each iteration
                if self.checkpoint_dir:
                    self.search.save_checkpoint(self.checkpoint_dir)

            except StopIteration:
                break
            except Exception as e:
                logger.exception(f"Error in iteration {iteration}: {e}")
                # Save checkpoint even on error so we can resume
                if self.checkpoint_dir:
                    self.search.save_checkpoint(self.checkpoint_dir)

        return SearchResult(
            candidates=self.search.candidates,  # Returns ALL candidates
            history=self.search.history,
            iterations=iteration,
            knowledge_bank_summary=self.knowledge_bank.get_summary(),
        )

    def _log_summary(self, result: ExperimentResult, comprehensive: Dict[str, Any]) -> None:
        """Log Phase 1 summary. Phase 2 is logged by the orchestrator."""
        p1 = comprehensive.get("phase1", {}).get("summary", {})
        bg = comprehensive.get("background", {})

        logger.info(f"=" * 60)
        logger.info(f"PHASE 1 COMPLETE: {self.algorithm_name}")
        logger.info(f"=" * 60)
        logger.info(f"Background rate: {bg.get('rate', 0):.1%} ({bg.get('total_failures', 0)}/{bg.get('total_samples', 0)})")
        logger.info(f"")
        logger.info(f"Scenes evaluated: {p1.get('total_scenes', 0)}")
        logger.info(f"Significant (binomial): p<0.05={p1.get('significant_p05_binomial', 0)}, "
                    f"p<0.01={p1.get('significant_p01_binomial', 0)}, p<0.001={p1.get('significant_p001_binomial', 0)}")
        logger.info(f"Significant (fisher):   p<0.05={p1.get('significant_p05_fisher', 0)}, "
                    f"p<0.01={p1.get('significant_p01_fisher', 0)}, p<0.001={p1.get('significant_p001_fisher', 0)}")
        logger.info(f"FDR<0.05: binomial={p1.get('significant_fdr05_binomial', 0)}, "
                    f"fisher={p1.get('significant_fdr05_fisher', 0)}")
        logger.info(f"=" * 60)

        kb = result.knowledge_bank_summary
        if kb.get("top_vulnerabilities"):
            top = kb["top_vulnerabilities"][0]
            logger.info(f"Top vulnerability: {top['concept_id']} ({top['vulnerability']:.1%})")
