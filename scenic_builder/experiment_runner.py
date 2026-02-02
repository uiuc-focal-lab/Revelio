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
from typing import List, Optional
from urllib import request, error
from urllib.parse import urlparse

from scipy import stats

from scenic_builder.data_types import (
    EvalRequest, ExperimentResult, ProposalResult, SceneProposal,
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


class ExperimentRunner:
    """
    Orchestrates adversarial scene generation with two phases:
    1. Search: Find adversarial scenes using beam/random search
    2. Verification: Statistically validate candidates with Fisher's exact test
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
        """Run the full experiment. Validates config, then executes search + verification."""
        self._validate()
        self._initialize()

        logger.info(f"Starting: {len(self.concepts)} concepts, algo={self.algorithm_name}")

        search_result = self._run_search()

        verified_candidates = []
        baseline_failure = None
        if self.verification_config.enabled:
            verified_candidates, baseline_failure = self._run_verification(search_result.candidates)

        result = ExperimentResult(
            search_result=search_result,
            verified_candidates=verified_candidates,
            baseline_failure=baseline_failure,
            knowledge_bank_summary=self.knowledge_bank.get_summary(),
        )
        self._log_summary(result)
        return result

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
            candidates=self.search.get_candidates(),
            history=self.search.history,
            iterations=iteration,
            knowledge_bank_summary=self.knowledge_bank.get_summary(),
        )

    def _run_verification(self, candidates: List[ProposalResult]) -> tuple[List[VerifiedCandidate], float]:
        """Phase 2: Statistical verification of candidates."""
        v = self.verification_config

        baseline = self._compute_baseline(v.baseline_scenes, v.n_samples)
        logger.info(f"Baseline failure: {baseline:.1%}")

        verified = []
        for i, c in enumerate(candidates):
            result = self._reevaluate_proposal(c.proposal, v.n_samples)
            if result is None:
                continue

            p_value = self._fisher_exact_test(
                result.mean_failure, result.n_samples,
                baseline, v.baseline_scenes * v.n_samples
            )

            if p_value < v.significance_level:
                verified.append(VerifiedCandidate(
                    proposal=c.proposal,
                    mean_failure=result.mean_failure,
                    p_value=p_value,
                    baseline_failure=baseline,
                ))
                logger.info(f"Verified [{i+1}]: {result.mean_failure:.1%} (p={p_value:.4f})")

        return verified, baseline

    def _compute_baseline(self, n_scenes: int, n_samples: int) -> float:
        """Compute baseline failure rate from random scenes."""
        total_failures = 0
        total_samples = 0

        for _ in range(n_scenes):
            proposal = self._generate_random_scene()
            if proposal is None:
                continue

            result = self.evaluator.evaluate(EvalRequest(proposals=[proposal], n_samples=n_samples))
            if result.proposal_results and not result.proposal_results[0].server_error:
                pr = result.proposal_results[0]
                total_failures += pr.mean_failure * pr.n_samples
                total_samples += pr.n_samples

        return total_failures / total_samples if total_samples else 0.0

    def _generate_random_scene(self) -> Optional[SceneProposal]:
        """Generate a random scene for baseline."""
        for _ in range(10):
            num = random.randint(1, min(3, len(self.concepts)))
            selected = random.sample(self.concepts, num)

            ir = SceneIR()
            if self.composition_engine.initializer:
                ir = self.composition_engine.initializer.initialize_base_ir(ir)

            applied = []
            for concept in selected:
                result = self.composition_engine.apply_concept(concept, ir, run_linter=True)
                if result.success:
                    applied.append(concept.id)

            if not applied:
                continue

            matches = self.rule_engine.match(ir)
            if not matches:
                continue

            m = matches[0]
            return SceneProposal(
                scene_ir=ir,
                concept_ids=applied,
                concept_map={c.id: c for c in selected if c.id in applied},
                question=m["question"],
                expected_answer=m["answer"],
                expected_answer_option=m["answer_option"],
                rule_name=m["rule"],
            )
        return None

    def _reevaluate_proposal(self, proposal: SceneProposal, n_samples: int) -> Optional[ProposalResult]:
        """Re-evaluate a proposal with high-fidelity samples."""
        result = self.evaluator.evaluate(EvalRequest(proposals=[proposal], n_samples=n_samples))
        if result.proposal_results and not result.proposal_results[0].server_error:
            return result.proposal_results[0]
        return None

    def _fisher_exact_test(self, cand_fail: float, cand_n: int, base_fail: float, base_n: int) -> float:
        """One-sided Fisher's exact test: candidate > baseline."""
        c_fail, c_succ = int(cand_fail * cand_n), cand_n - int(cand_fail * cand_n)
        b_fail, b_succ = int(base_fail * base_n), base_n - int(base_fail * base_n)
        _, p = stats.fisher_exact([[c_fail, c_succ], [b_fail, b_succ]], alternative='greater')
        return p

    def _log_summary(self, result: ExperimentResult) -> None:
        """Log experiment summary."""
        logger.info(f"Done: {result.search_result.iterations} iterations, "
                    f"{len(result.search_result.candidates)} candidates, "
                    f"{len(result.verified_candidates)} verified")

        kb = result.knowledge_bank_summary
        if kb.get("top_vulnerabilities"):
            top = kb["top_vulnerabilities"][0]
            logger.info(f"Top vulnerability: {top['concept_id']} ({top['vulnerability']:.1%})")
