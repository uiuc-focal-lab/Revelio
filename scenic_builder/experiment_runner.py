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
from typing import Any, Dict, List, Optional, Tuple
from urllib import request, error
from urllib.parse import urlparse

import numpy as np
from scipy import stats
from scipy.stats import binomtest, fisher_exact, mannwhitneyu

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
    ):
        self.concepts = concepts
        self.rules = rules
        self.emitter = emitter
        self.server_config = server_config
        self.search_config = search_config or SearchConfig()
        self.verification_config = verification_config or VerificationConfig()
        self.algorithm_name = algorithm
        self.dry_run = dry_run

        self.knowledge_bank: Optional[KnowledgeBank] = None
        self.rule_engine: Optional[RuleEngine] = None
        self.composition_engine: Optional[CompositionEngine] = None
        self.search = None
        self.evaluator = None

    def run(self) -> ExperimentResult:
        """Run the full experiment with comprehensive statistics."""
        self._validate()
        self._initialize()

        logger.info(f"Starting: {len(self.concepts)} concepts, algo={self.algorithm_name}")

        # Phase 1: Search
        search_result = self._run_search()

        # Compute comprehensive statistics
        comprehensive = self._compute_comprehensive_stats(search_result)

        # Legacy verification (for backwards compatibility)
        verified_candidates = []
        baseline_failure = comprehensive["background"]["rate"]

        result = ExperimentResult(
            search_result=search_result,
            verified_candidates=verified_candidates,
            baseline_failure=baseline_failure,
            knowledge_bank_summary=self.knowledge_bank.get_summary(),
        )

        # Attach comprehensive results
        result.comprehensive = comprehensive

        self._log_summary(result, comprehensive)
        return result

    def _compute_comprehensive_stats(self, search_result: SearchResult) -> Dict[str, Any]:
        """Compute comprehensive statistics for all scenes."""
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

        # Phase 1: Compute stats for all scenes
        phase1_scenes, phase1_summary = self._compute_phase1_stats(
            all_candidates, background_rate, total_failures, total_samples
        )

        # Get top-k candidates for phase 2
        top_k = self._get_top_k_candidates(all_candidates, self.search_config.top_k)

        # Phase 2: Re-evaluate top-k with more samples
        phase2_scenes, phase2_summary = self._run_phase2_verification(
            top_k, background_rate, total_failures, total_samples
        )

        return {
            "config": {
                "phase1_scenes": self.search_config.max_scenes,
                "phase1_samples": self.search_config.n_samples,
                "phase2_top_k": self.search_config.top_k,
                "phase2_samples": self.search_config.phase2_samples,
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
            "phase2": {
                "summary": phase2_summary,
                "scenes": phase2_scenes,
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
        """Compute phase 1 statistics for all scenes."""
        scenes = []
        binomial_pvalues = []
        fisher_pvalues = []

        for c in candidates:
            if c.server_error or c.all_parse_errors:
                continue

            failures = int(c.mean_failure * c.n_samples)
            samples = c.n_samples
            rate = c.mean_failure

            # Binomial test: is this scene's failure rate > background?
            binom_result = binomtest(failures, samples, background_rate, alternative='greater')
            binomial_p = binom_result.pvalue

            # Fisher's exact test: 2x2 contingency table
            # [[scene_fail, scene_success], [bg_fail, bg_success]]
            scene_success = samples - failures
            bg_fail = total_failures - failures  # Background excluding this scene
            bg_success = (total_samples - samples) - bg_fail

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

    def _get_top_k_candidates(
        self,
        candidates: List[ProposalResult],
        k: int,
    ) -> List[ProposalResult]:
        """Get top-k candidates by failure rate, deduplicated by concept set."""
        valid = [c for c in candidates if not c.server_error and not c.all_parse_errors]
        sorted_candidates = sorted(valid, key=lambda c: c.mean_failure, reverse=True)

        seen = set()
        top_k = []
        for c in sorted_candidates:
            key = frozenset(c.proposal.concept_ids)
            if key not in seen:
                seen.add(key)
                top_k.append(c)
            if len(top_k) >= k:
                break

        return top_k

    def _run_phase2_verification(
        self,
        top_k: List[ProposalResult],
        background_rate: float,
        bg_failures: int,
        bg_samples: int,
    ) -> Tuple[List[Dict], Dict]:
        """Re-evaluate top-k scenes with more samples for phase 2."""
        if not top_k or self.search_config.phase2_samples <= 0:
            return [], self._empty_phase2_summary()

        scenes = []
        binomial_pvalues = []
        fisher_pvalues = []

        for phase1_result in top_k:
            # Re-evaluate with phase 2 samples
            phase2_result = self._reevaluate_proposal(
                phase1_result.proposal,
                self.search_config.phase2_samples
            )

            if phase2_result is None:
                continue

            phase1_failures = int(phase1_result.mean_failure * phase1_result.n_samples)
            phase1_samples = phase1_result.n_samples

            phase2_failures = int(phase2_result.mean_failure * phase2_result.n_samples)
            phase2_samples = phase2_result.n_samples
            phase2_rate = phase2_result.mean_failure

            # Binomial test
            binom_result = binomtest(
                phase2_failures, phase2_samples, background_rate, alternative='greater'
            )
            binomial_p = binom_result.pvalue

            # Fisher's exact test
            scene_success = phase2_samples - phase2_failures
            bg_fail = bg_failures
            bg_success = bg_samples - bg_failures

            _, fisher_p = fisher_exact(
                [[phase2_failures, scene_success], [bg_fail, bg_success]],
                alternative='greater'
            )

            # Mann-Whitney U test: compare sample-level outcomes
            # Phase 2 samples vs simulated background samples
            phase2_outcomes = [1] * phase2_failures + [0] * (phase2_samples - phase2_failures)
            # Simulate background based on rate
            np.random.seed(42)  # For reproducibility
            bg_outcomes = np.random.binomial(1, background_rate, phase2_samples).tolist()

            try:
                mw_stat, mw_p = mannwhitneyu(
                    phase2_outcomes, bg_outcomes, alternative='greater'
                )
            except ValueError:
                # All values identical
                mw_stat, mw_p = None, None

            scene_stats = {
                "concept_ids": phase1_result.proposal.concept_ids,
                "rule_name": phase1_result.proposal.rule_name,
                "phase1_failures": phase1_failures,
                "phase1_samples": phase1_samples,
                "phase1_rate": phase1_result.mean_failure,
                "failures": phase2_failures,
                "samples": phase2_samples,
                "rate": phase2_rate,
                "binomial_p": binomial_p,
                "fisher_p": fisher_p,
                "mannwhitney_stat": mw_stat,
                "mannwhitney_p": mw_p,
            }
            scenes.append(scene_stats)
            binomial_pvalues.append(binomial_p)
            fisher_pvalues.append(fisher_p)

        # FDR correction
        fdr_binomial = benjamini_hochberg(binomial_pvalues, alpha=0.05)
        fdr_fisher = benjamini_hochberg(fisher_pvalues, alpha=0.05)

        summary = {
            "scenes_tested": len(scenes),
            "verified_p05_binomial": sum(1 for p in binomial_pvalues if p < 0.05),
            "verified_p01_binomial": sum(1 for p in binomial_pvalues if p < 0.01),
            "verified_p001_binomial": sum(1 for p in binomial_pvalues if p < 0.001),
            "verified_p05_fisher": sum(1 for p in fisher_pvalues if p < 0.05),
            "verified_p01_fisher": sum(1 for p in fisher_pvalues if p < 0.01),
            "verified_p001_fisher": sum(1 for p in fisher_pvalues if p < 0.001),
            "verified_fdr05_binomial": sum(fdr_binomial),
            "verified_fdr05_fisher": sum(fdr_fisher),
        }

        return scenes, summary

    def _empty_comprehensive_stats(self) -> Dict[str, Any]:
        """Return empty comprehensive stats structure."""
        return {
            "config": {},
            "background": {"total_failures": 0, "total_samples": 0, "rate": 0.0},
            "phase1": {"summary": self._empty_phase1_summary(), "scenes": []},
            "phase2": {"summary": self._empty_phase2_summary(), "scenes": []},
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

    def _empty_phase2_summary(self) -> Dict:
        return {
            "scenes_tested": 0,
            "verified_p05_binomial": 0,
            "verified_p01_binomial": 0,
            "verified_p001_binomial": 0,
            "verified_p05_fisher": 0,
            "verified_p01_fisher": 0,
            "verified_p001_fisher": 0,
            "verified_fdr05_binomial": 0,
            "verified_fdr05_fisher": 0,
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
        """Phase 1: Run search to find adversarial scenes."""
        iteration = 0
        while not self.search.is_done():
            iteration += 1
            try:
                eval_request = self.search.propose(self.concepts, self.composition_engine)
                step_result = self.evaluator.evaluate(eval_request)

                if step_result.best_proposal:
                    best = step_result.best_proposal
                    logger.info(f"[{iteration}] best={best.mean_failure:.1%} concepts={best.proposal.concept_ids}")

                self.search.update(step_result)
            except StopIteration:
                break
            except Exception as e:
                logger.exception(f"Error in iteration {iteration}: {e}")

        return SearchResult(
            candidates=self.search.candidates,  # Now returns ALL candidates
            history=self.search.history,
            iterations=iteration,
            knowledge_bank_summary=self.knowledge_bank.get_summary(),
        )

    def _reevaluate_proposal(self, proposal: SceneProposal, n_samples: int) -> Optional[ProposalResult]:
        """Re-evaluate a proposal with specified number of samples."""
        result = self.evaluator.evaluate(EvalRequest(proposals=[proposal], n_samples=n_samples))
        if result.proposal_results and not result.proposal_results[0].server_error:
            return result.proposal_results[0]
        return None

    def _log_summary(self, result: ExperimentResult, comprehensive: Dict[str, Any]) -> None:
        """Log experiment summary with comprehensive stats."""
        p1 = comprehensive["phase1"]["summary"]
        p2 = comprehensive["phase2"]["summary"]
        bg = comprehensive["background"]

        logger.info(f"=" * 60)
        logger.info(f"EXPERIMENT COMPLETE: {self.algorithm_name}")
        logger.info(f"=" * 60)
        logger.info(f"Background rate: {bg['rate']:.1%} ({bg['total_failures']}/{bg['total_samples']})")
        logger.info(f"")
        logger.info(f"PHASE 1 ({p1['total_scenes']} scenes, {self.search_config.n_samples} samples each):")
        logger.info(f"  Significant (binomial): p<0.05={p1['significant_p05_binomial']}, "
                    f"p<0.01={p1['significant_p01_binomial']}, p<0.001={p1['significant_p001_binomial']}")
        logger.info(f"  Significant (fisher):   p<0.05={p1['significant_p05_fisher']}, "
                    f"p<0.01={p1['significant_p01_fisher']}, p<0.001={p1['significant_p001_fisher']}")
        logger.info(f"  FDR<0.05: binomial={p1['significant_fdr05_binomial']}, "
                    f"fisher={p1['significant_fdr05_fisher']}")
        logger.info(f"")
        logger.info(f"PHASE 2 ({p2['scenes_tested']} top-k scenes, {self.search_config.phase2_samples} samples each):")
        logger.info(f"  Verified (binomial): p<0.05={p2['verified_p05_binomial']}, "
                    f"p<0.01={p2['verified_p01_binomial']}, p<0.001={p2['verified_p001_binomial']}")
        logger.info(f"  Verified (fisher):   p<0.05={p2['verified_p05_fisher']}, "
                    f"p<0.01={p2['verified_p01_fisher']}, p<0.001={p2['verified_p001_fisher']}")
        logger.info(f"  FDR<0.05: binomial={p2['verified_fdr05_binomial']}, "
                    f"fisher={p2['verified_fdr05_fisher']}")
        logger.info(f"=" * 60)

        kb = result.knowledge_bank_summary
        if kb.get("top_vulnerabilities"):
            top = kb["top_vulnerabilities"][0]
            logger.info(f"Top vulnerability: {top['concept_id']} ({top['vulnerability']:.1%})")
