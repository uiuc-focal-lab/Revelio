"""Evaluator - Handles evaluation of scene proposals via server."""

from __future__ import annotations

import json
import logging
import time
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


def _question_and_options_only(full_template: str) -> str:
    """Keep only the question line and (A)/(B) options; drop Rule/Observation lines."""
    if not full_template or not full_template.strip():
        return full_template
    lines = full_template.strip().split("\n")
    for i, line in enumerate(lines):
        if "(A)" in line:
            start = max(0, i - 1)
            return "\n".join(lines[start:]).strip()
    return full_template.strip()


class Evaluator:
    """Evaluates scene proposals by calling the evaluation server."""

    def __init__(self, server_config: ServerConfig, emitter: "Emitter", knowledge_bank: KnowledgeBank):
        self.server_config = server_config
        self.emitter = emitter
        self.knowledge_bank = knowledge_bank

    def evaluate(self, request: EvalRequest) -> StepResult:
        """Evaluate all proposals in the request."""
        eval_start = time.time()
        results = []
        for i, proposal in enumerate(request.proposals):
            prop_start = time.time()
            result = self._evaluate_single(proposal, request.n_samples)
            prop_time = time.time() - prop_start
            results.append(result)

            # Log proposal timing
            status = "OK" if not result.server_error and not result.all_parse_errors else "FAIL"
            concepts_str = ",".join(proposal.concept_ids[:3])
            if len(proposal.concept_ids) > 3:
                concepts_str += f"...+{len(proposal.concept_ids)-3}"
            logger.info(
                f"[EVAL] proposal {i+1}/{len(request.proposals)} {status}: "
                f"time={prop_time:.1f}s, n_samples={request.n_samples}, "
                f"failure={result.mean_failure:.0%}, concepts=[{concepts_str}]"
            )

            if not result.server_error and not result.all_parse_errors:
                self._update_knowledge_bank(result)

        total_time = time.time() - eval_start
        logger.info(
            f"[EVAL] batch complete: {len(results)} proposals in {total_time:.1f}s "
            f"({total_time/len(results):.1f}s/proposal)"
        )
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
            # Build prompt with context from prompt_snippets (e.g., "You are driving an ambulance")
            full_prompt = self._build_prompt_with_context(proposal)
            response = self._call_server(
                artifact, full_prompt, proposal.expected_answer,
                proposal.expected_answer_option,
                n_samples, self._build_concept_statements(proposal),
                proposal.concept_ids,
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

    def _collect_prompt_snippets(self, proposal: SceneProposal) -> List[str]:
        """Collect prompt snippets from all concepts in the proposal."""
        snippets = []
        for concept in proposal.concept_map.values():
            if hasattr(concept, "prompt_snippets"):
                snippets.extend(concept.prompt_snippets())
        return snippets

    def _build_prompt_with_context(self, proposal: SceneProposal) -> str:
        """Build the full prompt with context from prompt_snippets.
        Only the question and (A)/(B) options are included; Rule/Observation text is omitted.
        """
        snippets = self._collect_prompt_snippets(proposal)
        q = _question_and_options_only(proposal.question)
        if snippets:
            context = " ".join(snippets)
            return f"{context}\n\n{q}"
        return q

    def _call_server(self, artifact: str, question: str, expected: str,
                     expected_option: str,
                     n_samples: int, concept_statements: List[Dict],
                     concept_ids: List[str]) -> Dict[str, Any]:
        """Call the evaluation server."""
        backend = self.server_config.backend
        eval_mode = "scenic" if backend == "carla" else "image_gen"

        payload = {
            "eval_mode": eval_mode,
            "prompt": question,
            "expected_answer": expected,
            "expected_answer_option": expected_option,
            "n_samples": n_samples,
            "llm_name": self.server_config.llm_name,
            "quantization": self.server_config.vlm_quantization,
            "thinking_level": self.server_config.thinking_level,
            "max_new_tokens": int(self.server_config.max_new_tokens),
            "output_root": self.server_config.output_root,
            "scene_description": artifact,
            "concept_statements": concept_statements or None,
            "concept_ids": concept_ids,
            "algorithm": self.server_config.algorithm,
        }

        if backend == "image_generator":
            payload["image_generator"] = self.server_config.image_generator
            if self.server_config.image_generator_model:
                payload["image_generator_model"] = self.server_config.image_generator_model
        elif backend == "carla":
            payload["carla_rpc_port"] = self.server_config.carla_rpc_port
            payload["carla_image"] = self.server_config.carla_image
            payload["carla_name"] = self.server_config.carla_name

        req = urllib_request.Request(
            self.server_config.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        server_start = time.time()
        timeout = float(getattr(self.server_config, "eval_http_timeout_seconds", 600.0))
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                result = json.loads(resp.read().decode("utf-8") or "{}")
                server_time = time.time() - server_start
                logger.info(f"[SERVER] request complete: time={server_time:.1f}s, n_samples={n_samples}")
                return result
        except urllib_error.HTTPError as e:
            server_time = time.time() - server_start
            logger.error(f"[SERVER] HTTP error after {server_time:.1f}s: {e.code}")
            raise RuntimeError(f"Server HTTP {e.code}: {e.read().decode()}")
        except urllib_error.URLError as e:
            server_time = time.time() - server_start
            logger.error(f"[SERVER] URL error after {server_time:.1f}s: {e.reason}")
            raise RuntimeError(f"Server unreachable: {e.reason}")

    # Backend failure rows use these ``status`` values (see scenic_eval/evaluation_backend.py).
    # ``scenic_timeout`` can appear on otherwise successful VLM rows — do not treat as infra-only.
    _INFRA_FAILURE_STATUSES = frozenset(
        {"scenic_crash", "scenic_error", "vlm_error", "no_frame"}
    )

    @classmethod
    def _detail_parse_error(cls, d: Dict[str, Any]) -> bool:
        """True if this row is an infra / parse failure, not a scored VLM answer."""
        if d.get("parse_error"):
            return True
        st = d.get("status")
        if st in cls._INFRA_FAILURE_STATUSES:
            return True
        return False

    @staticmethod
    def _detail_rows_from_response(response: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Prefer ``details``; fall back to ``sample_details`` (RunResult JSON from some clients)."""
        rows = response.get("details")
        if rows:
            return list(rows)
        alt = response.get("sample_details") or []
        out: List[Dict[str, Any]] = []
        for sd in alt:
            if not isinstance(sd, dict):
                continue
            out.append({
                "seed": sd.get("seed"),
                "response_contains_expected": sd.get("correct"),
                "parse_error": sd.get("parse_error", False),
                "raw_response": sd.get("model_response", sd.get("raw_response", "")),
                "kept_frame": sd.get("frame_path", sd.get("kept_frame")),
                "status": sd.get("status"),
            })
        return out

    def _aggregate_results(self, proposal: SceneProposal, response: Dict[str, Any]) -> ProposalResult:
        """Aggregate server response into ProposalResult."""
        sample_results = []
        for d in self._detail_rows_from_response(response):
            sample_results.append(SampleResult(
                correct=d.get("response_contains_expected", d.get("correct", False)),
                vlm_response=d.get("raw_response", d.get("model_response", "")),
                parse_error=self._detail_parse_error(d),
                seed=d.get("seed"),
                frame_path=d.get("kept_frame", d.get("frame_path")),
            ))

        # Any parse error means the proposal is unusable — treat as no info
        all_parse_errors = any(s.parse_error for s in sample_results) if sample_results else True

        mean_failure = 0.0
        variance = 0.0
        if sample_results and not all_parse_errors:
            failures = sum(1 for s in sample_results if not s.correct)
            n = len(sample_results)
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
                     expected_option: str,
                     n_samples: int, concept_statements: List[Dict],
                     concept_ids: List[str]) -> Dict[str, Any]:
        import random
        details = [{"response_contains_expected": random.random() > 0.3, "parse_error": False, "seed": i}
                   for i in range(n_samples)]
        concept_scores = [{"concept_id": s["concept_id"],
                          "pos_correct": len(s.get("pos", [])) // 2, "pos_total": len(s.get("pos", [])),
                          "neg_correct": len(s.get("neg", [])) // 2, "neg_total": len(s.get("neg", []))}
                         for s in concept_statements]
        return {"details": details, "concept_scores": concept_scores}
