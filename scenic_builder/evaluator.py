"""Evaluator - Handles evaluation of scene proposals via server."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, TYPE_CHECKING
from urllib import error as urllib_error, request as urllib_request

from scenic_builder.data_types import (
    ConceptScore, EvalRequest, ProposalResult, SampleResult,
    SceneProposal, ServerConfig, StepResult,
)
from scenic_builder.knowledge_bank import KnowledgeBank

if TYPE_CHECKING:
    from scenic_builder.unified_scene_system import Emitter

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates scene proposals by calling the evaluation server."""

    def __init__(self, server_config: ServerConfig, emitter: "Emitter", knowledge_bank: KnowledgeBank):
        self.server_config = server_config
        self.emitter = emitter
        self.knowledge_bank = knowledge_bank

    def evaluate(self, request: EvalRequest) -> StepResult:
        """Evaluate all proposals in the request."""
        results = []
        for proposal in request.proposals:
            result = self._evaluate_single(proposal, request.n_samples)
            results.append(result)
            if not result.server_error and not result.all_parse_errors:
                self._update_knowledge_bank(result)
        return StepResult(proposal_results=results)

    def _evaluate_single(self, proposal: SceneProposal, n_samples: int) -> ProposalResult:
        """Evaluate one proposal with N samples."""
        try:
            emit_result = self.emitter.lower_and_render(proposal.scene_ir)
            artifact = emit_result.artifact
            proposal.artifact = artifact
        except Exception as e:
            return ProposalResult(
                proposal=proposal, mean_failure=0.0, variance=0.0, n_samples=0,
                server_error=True, error_message=f"Emitter error: {e}",
            )

        try:
            response = self._call_server(
                artifact, proposal.question, proposal.expected_answer,
                n_samples, self._build_concept_statements(proposal),
            )
        except Exception as e:
            return ProposalResult(
                proposal=proposal, mean_failure=0.0, variance=0.0, n_samples=0,
                server_error=True, error_message=str(e),
            )

        return self._aggregate_results(proposal, response)

    def _build_concept_statements(self, proposal: SceneProposal) -> List[Dict[str, Any]]:
        """Build concept pos/neg statements for understanding evaluation."""
        statements = []
        for cid, concept in proposal.concept_map.items():
            if hasattr(concept, "pos") and hasattr(concept, "neg"):
                if concept.pos or concept.neg:
                    statements.append({
                        "concept_id": cid,
                        "pos": list(concept.pos) if concept.pos else [],
                        "neg": list(concept.neg) if concept.neg else [],
                    })
        return statements

    def _call_server(self, artifact: str, question: str, expected: str,
                     n_samples: int, concept_statements: List[Dict]) -> Dict[str, Any]:
        """Call the evaluation server."""
        backend = self.server_config.backend
        eval_mode = "scenic" if backend == "carla" else "tabletop"

        payload = {
            "eval_mode": eval_mode,
            "prompt": question,
            "expected_answer": expected,
            "n_samples": n_samples,
            "llm_name": self.server_config.llm_name,
            "output_root": self.server_config.output_root,
            "scene_description": artifact,
            "concept_statements": concept_statements or None,
        }

        if backend == "image_generator":
            payload["image_generator"] = self.server_config.image_generator
            if self.server_config.image_generator_model:
                payload["image_generator_model"] = self.server_config.image_generator_model
        elif backend == "carla":
            payload["carla_rpc_port"] = self.server_config.carla_rpc_port
            payload["carla_image"] = self.server_config.carla_image

        req = urllib_request.Request(
            self.server_config.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib_request.urlopen(req, timeout=600.0) as resp:
                return json.loads(resp.read().decode("utf-8") or "{}")
        except urllib_error.HTTPError as e:
            raise RuntimeError(f"Server HTTP {e.code}: {e.read().decode()}")
        except urllib_error.URLError as e:
            raise RuntimeError(f"Server unreachable: {e.reason}")

    def _aggregate_results(self, proposal: SceneProposal, response: Dict[str, Any]) -> ProposalResult:
        """Aggregate server response into ProposalResult."""
        sample_results = []
        for d in response.get("details", []):
            sample_results.append(SampleResult(
                correct=d.get("response_contains_expected", d.get("correct", False)),
                vlm_response=d.get("raw_response", d.get("model_response", "")),
                parse_error=d.get("parse_error", False),
                seed=d.get("seed"),
                frame_path=d.get("kept_frame", d.get("frame_path")),
            ))

        all_parse_errors = all(s.parse_error for s in sample_results) if sample_results else True

        mean_failure = 0.0
        variance = 0.0
        if sample_results and not all_parse_errors:
            valid = [s for s in sample_results if not s.parse_error]
            failures = sum(1 for s in valid if not s.correct)
            n = len(valid)
            if n > 0:
                mean_failure = failures / n
                variance = mean_failure * (1 - mean_failure) / n if n > 1 else 0.0

        concept_scores = {}
        for cs in response.get("concept_scores", []):
            concept_scores[cs["concept_id"]] = ConceptScore(
                concept_id=cs["concept_id"],
                pos_correct=cs.get("pos_correct", 0), pos_total=cs.get("pos_total", 0),
                neg_correct=cs.get("neg_correct", 0), neg_total=cs.get("neg_total", 0),
            )

        return ProposalResult(
            proposal=proposal, mean_failure=mean_failure, variance=variance,
            n_samples=len(sample_results), sample_results=sample_results,
            concept_scores=concept_scores, server_error=False, all_parse_errors=all_parse_errors,
        )

    def _update_knowledge_bank(self, result: ProposalResult) -> None:
        """Update Knowledge Bank with evaluation result."""
        for cid in result.proposal.concept_ids:
            if cid in result.concept_scores:
                self.knowledge_bank.update_atomic(cid, result.concept_scores[cid].failure_rate)
        self.knowledge_bank.update_pairwise(result.proposal.concept_ids, result.mean_failure)


class MockEvaluator(Evaluator):
    """Mock evaluator for testing without a server."""

    def _call_server(self, artifact: str, question: str, expected: str,
                     n_samples: int, concept_statements: List[Dict]) -> Dict[str, Any]:
        import random
        details = [{"response_contains_expected": random.random() > 0.3, "parse_error": False, "seed": i}
                   for i in range(n_samples)]
        concept_scores = [{"concept_id": s["concept_id"],
                          "pos_correct": len(s.get("pos", [])) // 2, "pos_total": len(s.get("pos", [])),
                          "neg_correct": len(s.get("neg", [])) // 2, "neg_total": len(s.get("neg", []))}
                         for s in concept_statements]
        return {"details": details, "concept_scores": concept_scores}
