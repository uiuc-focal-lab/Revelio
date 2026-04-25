"""
Evaluation Backends with Pipeline Parallelism.

Each backend creates its own workers per-request for complete isolation:
- ImageGenBackend: Fresh image gen + VLM pools per request
- ScenicBackend: Fresh scenic worker + VLM pool per request
"""

from __future__ import annotations

import logging
import multiprocessing
import pathlib
import queue
import re
import shutil
import threading
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from fastapi import HTTPException

from scenic_eval.utils import evaluate_response, extract_question_and_options, timestamp_str
from scenic_eval.vlm_pool import VLMWorkerPool
from scenic_eval.image_gen_pool import ImageGenWorkerPool

if TYPE_CHECKING:
    from scenic_eval.server import RunRequest, RunResult
    from scenic_eval.server_config import ServerStartupConfig

logger = logging.getLogger("evaluation_backend")

MAX_RETRY_ATTEMPTS = 3


def _get_run_result_class():
    from scenic_eval.server import RunResult
    return RunResult


# Gemini 3 thinking tokens share the max_output_tokens budget.
# Add overhead so the actual response isn't truncated.
_THINKING_OVERHEAD = {"minimal": 0, "low": 1024, "medium": 2048, "high": 4096}


def _thinking_token_overhead(thinking_level: str) -> int:
    return _THINKING_OVERHEAD.get(thinking_level, 0)


def parse_tf_response(response_text: str, num_statements: int) -> Optional[List[bool]]:
    """Parse T,F format response from VLM."""
    text = response_text.upper().strip()

    if "STATEMENTS:" in text:
        parts = text.split("STATEMENTS:", 1)
        if len(parts) > 1:
            text = parts[1].strip()

    tf_matches = re.findall(r'\b[TF]\b', text)

    if not tf_matches or len(tf_matches) < num_statements:
        tf_pattern = re.search(r'([TF](?:\s*,\s*[TF])+)', text)
        if tf_pattern:
            tf_str = tf_pattern.group(1)
            tf_matches = [c.strip() for c in tf_str.split(',')]

    if len(tf_matches) != num_statements:
        return None

    return [m == 'T' for m in tf_matches]


def _fallback_parse_response(response_text: str, num_statements: int) -> Optional[List[bool]]:
    """Fallback parser for various response formats."""
    text = response_text.upper()

    responses = {}
    for match in re.finditer(r'(\d+)[.\s:]+\s*(TRUE|FALSE|T|F)\b', text):
        num = int(match.group(1))
        val = match.group(2) in ("TRUE", "T")
        responses[num] = val

    if len(responses) >= num_statements:
        return [responses.get(i + 1, False) for i in range(num_statements)]

    words = re.findall(r'\b(TRUE|FALSE)\b', text)
    if len(words) >= num_statements:
        return [w == "TRUE" for w in words[:num_statements]]

    tf_words = re.findall(r'\b[TF]\b', text)
    if len(tf_words) >= num_statements:
        return [w == "T" for w in tf_words[:num_statements]]

    return None


# =============================================================================
# Combined Prompt Evaluation (statements + question in one VLM call)
# =============================================================================

def build_combined_prompt(
    question: str,
    concept_statements: Optional[List[Dict[str, Any]]],
) -> tuple[str, int, List[tuple[str, str, bool]]]:
    """Build combined prompt with statements + question.

    Returns:
        prompt_text: The combined prompt string
        num_statements: Number of statements to parse
        statement_info: List of (concept_id, statement, is_pos) for mapping results
    """
    lines = ["Look at the image and answer:", ""]

    all_statements: List[tuple[str, str, bool]] = []  # (concept_id, stmt, is_pos)

    if concept_statements:
        lines.append("STATEMENTS (evaluate as T for True, F for False):")
        for cs in concept_statements:
            concept_id = cs.get("concept_id", "unknown")
            for stmt in cs.get("pos", []):
                all_statements.append((concept_id, stmt, True))
            for stmt in cs.get("neg", []):
                all_statements.append((concept_id, stmt, False))
        for i, (_, stmt, _) in enumerate(all_statements, 1):
            lines.append(f"{i}. {stmt}")
        lines.append("")

    lines.append("QUESTION:")
    lines.append(extract_question_and_options(question))
    lines.append("")
    lines.append("Respond in this exact format:")
    if all_statements:
        lines.append(f"STATEMENTS: T,F,... ({len(all_statements)} values)")
    lines.append("ANSWER: [A/B/C/D], [brief reason]")

    return "\n".join(lines), len(all_statements), all_statements


def parse_combined_response(
    response: str,
    expected_answer_option: str,
    num_statements: int,
) -> tuple[Optional[bool], Optional[List[bool]]]:
    """Parse combined response for both question answer and statement evaluations.

    Args:
        response: The VLM response text
        expected_answer_option: The expected answer letter (A/B/C/D)
        num_statements: Number of statements to parse

    Returns:
        question_correct: True/False if parsed, None if parse failed
        statement_values: List of T/F values if parsed, None if parse failed
    """
    text = response.upper()

    # Parse ANSWER section - expect format "ANSWER: X" where X is A/B/C/D
    # Handles: A, (A), [A], "A"
    question_correct = None
    answer_match = re.search(r'ANSWER:\s*[\(\["\']*([A-D])[\)\]"\']*', text)
    if answer_match:
        vlm_letter = answer_match.group(1)
        expected_letter = expected_answer_option.upper()
        question_correct = vlm_letter == expected_letter
    # Parse STATEMENTS section
    statement_values = None
    if num_statements > 0:
        if "STATEMENTS:" in text:
            # Extract part between STATEMENTS: and ANSWER:
            stmt_part = text.split("STATEMENTS:", 1)[1]
            if "ANSWER:" in stmt_part:
                stmt_part = stmt_part.split("ANSWER:")[0]
            # Try primary parsing
            statement_values = parse_tf_response(stmt_part, num_statements)
            # Fallback if needed
            if statement_values is None:
                statement_values = _fallback_parse_response(stmt_part, num_statements)

    return question_correct, statement_values


def build_concept_scores_from_statements(
    statement_values: List[bool],
    statement_info: List[tuple[str, str, bool]],
) -> List[Dict[str, Any]]:
    """Build concept scores from parsed statement values (single sample).

    Args:
        statement_values: List of True/False for each statement
        statement_info: List of (concept_id, statement, is_pos) from build_combined_prompt

    Returns:
        List of concept score dicts for server response
    """
    # Aggregate by concept
    concept_stats: Dict[str, Dict[str, int]] = {}

    for (concept_id, _, is_pos), value in zip(statement_info, statement_values):
        if concept_id not in concept_stats:
            concept_stats[concept_id] = {
                "pos_correct": 0, "pos_total": 0,
                "neg_correct": 0, "neg_total": 0,
            }

        if is_pos:
            concept_stats[concept_id]["pos_total"] += 1
            # For pos statement: correct if VLM says True
            if value:
                concept_stats[concept_id]["pos_correct"] += 1
        else:
            concept_stats[concept_id]["neg_total"] += 1
            # For neg statement: correct if VLM says False
            if not value:
                concept_stats[concept_id]["neg_correct"] += 1

    results = []
    for cid, stats in concept_stats.items():
        total = stats["pos_total"] + stats["neg_total"]
        correct = stats["pos_correct"] + stats["neg_correct"]
        score = correct / total if total > 0 else 0.0
        results.append({
            "concept_id": cid,
            "pos_correct": stats["pos_correct"],
            "pos_total": stats["pos_total"],
            "neg_correct": stats["neg_correct"],
            "neg_total": stats["neg_total"],
            "score": score,
        })
    return results


def build_concept_scores_from_all_samples(
    all_statement_values: List[List[bool]],
    statement_info: List[tuple[str, str, bool]],
) -> List[Dict[str, Any]]:
    """Build concept scores aggregated across ALL samples.

    Args:
        all_statement_values: List of statement values from each sample
            e.g., [[T,F], [T,F], [F,F]] for 3 samples with 2 statements each
        statement_info: List of (concept_id, statement, is_pos) from build_combined_prompt

    Returns:
        List of concept score dicts with aggregated counts across all samples
    """
    if not all_statement_values or not statement_info:
        return []

    # Aggregate by concept across ALL samples
    concept_stats: Dict[str, Dict[str, int]] = {}

    for sample_values in all_statement_values:
        if len(sample_values) != len(statement_info):
            continue  # Skip malformed samples

        for (concept_id, _, is_pos), value in zip(statement_info, sample_values):
            if concept_id not in concept_stats:
                concept_stats[concept_id] = {
                    "pos_correct": 0, "pos_total": 0,
                    "neg_correct": 0, "neg_total": 0,
                }

            if is_pos:
                concept_stats[concept_id]["pos_total"] += 1
                # For pos statement: correct if VLM says True
                if value:
                    concept_stats[concept_id]["pos_correct"] += 1
            else:
                concept_stats[concept_id]["neg_total"] += 1
                # For neg statement: correct if VLM says False
                if not value:
                    concept_stats[concept_id]["neg_correct"] += 1

    results = []
    for cid, stats in concept_stats.items():
        total = stats["pos_total"] + stats["neg_total"]
        correct = stats["pos_correct"] + stats["neg_correct"]
        score = correct / total if total > 0 else 0.0
        results.append({
            "concept_id": cid,
            "pos_correct": stats["pos_correct"],
            "pos_total": stats["pos_total"],
            "neg_correct": stats["neg_correct"],
            "neg_total": stats["neg_total"],
            "score": score,
        })
    return results


class EvaluationBackend(ABC):
    """Abstract base class for evaluation backends.

    Each backend creates its own workers per-request for isolation.
    Workers are created at start of run() and cleaned up in finally block.
    """

    def __init__(self, config: "ServerStartupConfig"):
        self.config = config

    @abstractmethod
    def run(self, req: "RunRequest") -> "RunResult":
        pass

    @abstractmethod
    def can_handle(self, req: "RunRequest") -> bool:
        pass

    def _create_vlm_pool(self, vlm_log_path: Optional[str] = None) -> VLMWorkerPool:
        """Create a fresh VLM pool for this request."""
        pool = VLMWorkerPool(
            num_workers=self.config.total_vlm_workers,
            available_gpus=self.config.vlm_devices,
            python_path=self.config.vlm_python_path,
            vlm_log_path=vlm_log_path,
        )
        pool.start()
        return pool

    def _create_image_gen_pool(self) -> ImageGenWorkerPool:
        """Create a fresh image gen pool for this request."""
        pool = ImageGenWorkerPool(
            num_workers=self.config.total_image_gen_workers,
            available_gpus=self.config.image_gen_devices,
            python_path=self.config.vlm_python_path,  # Use same Python as VLM for diffusers/torch
        )
        pool.start()
        return pool


class ImageGenBackend(EvaluationBackend):
    """Image generation evaluation with pipeline parallelism.

    Creates fresh VLM and image gen pools per request for isolation.
    Supports indoor safety and other image-generation-based evaluations.
    """

    def can_handle(self, req: "RunRequest") -> bool:
        return req.eval_mode == "image_gen"

    def run(self, req: "RunRequest") -> "RunResult":
        if not req.scene_description:
            error_msg = "scene_description required for image_gen mode"
            logger.error(f"Validation error: {error_msg}")
            raise HTTPException(400, error_msg)

        n_samples = req.effective_n_samples
        logger.info(f"ImageGen: n_samples={n_samples}, generator={req.image_generator}")

        # Create output directory first so we can setup vlm.log
        run_id = f"image_gen_{timestamp_str()}"
        out_root = pathlib.Path(req.output_root) / run_id
        out_root.mkdir(parents=True, exist_ok=True)
        vlm_log_path = str(out_root / "vlm.log")

        # Create fresh pools for this request
        vlm_pool = self._create_vlm_pool(vlm_log_path=vlm_log_path)
        image_gen_pool = self._create_image_gen_pool()
        logger.info("Created fresh VLM and image gen pools for request")

        try:
            return self._run_image_gen(req, vlm_pool, image_gen_pool, out_root, run_id)
        finally:
            logger.info("Shutting down pools for request")
            vlm_pool.shutdown()
            image_gen_pool.shutdown()

    def _run_image_gen(self, req: "RunRequest", vlm_pool: VLMWorkerPool, image_gen_pool: ImageGenWorkerPool,
                       out_root: pathlib.Path, run_id: str) -> "RunResult":
        """Internal method that does the actual work with provided pools."""
        n_samples = req.effective_n_samples

        (out_root / "scene_description.txt").write_text(req.scene_description)

        # Create request-specific log file for debugging
        request_log_path = out_root / "server_request.log"
        request_log = logging.getLogger(f"image_gen_request_{run_id}")
        request_log.setLevel(logging.DEBUG)
        file_handler = logging.FileHandler(request_log_path)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        request_log.addHandler(file_handler)

        request_log.info(f"Request started: eval_mode={req.eval_mode}, n_samples={n_samples}")
        request_log.info(f"Algorithm: {req.algorithm or 'unknown'}")
        request_log.info(f"Concepts: {req.concept_ids or []}")
        request_log.info(f"Image generator: {req.image_generator}")
        request_log.info(f"Output directory: {out_root}")
        request_log.info(f"VLM model: {req.llm_name}")
        request_log.info(f"Prompt: {req.prompt}")
        request_log.info(f"Expected answer: {req.expected_answer}")
        request_log.info(f"Scene description: {req.scene_description[:500]}...")

        # Build combined prompt (statements + question in one call)
        combined_prompt, num_statements, statement_info = build_combined_prompt(
            req.prompt, req.concept_statements
        )
        # Use higher token limit for combined response
        max_tokens = max(req.max_new_tokens, 200) if num_statements > 0 else req.max_new_tokens
        # Gemini 3 thinking tokens share the max_output_tokens budget
        max_tokens += _thinking_token_overhead(req.thinking_level)

        request_log.info(f"Combined prompt ({num_statements} statements):\n{combined_prompt}")

        # Pipeline: image gen → queue → VLM
        image_queue: queue.Queue = queue.Queue(maxsize=2)
        results: List[Dict[str, Any]] = [None] * n_samples
        results_lock = threading.Lock()

        def image_producer():
            """Generate images and put paths in queue."""
            for i in range(n_samples):
                seed = uuid.uuid4().int % (10**6)
                frame_path = out_root / f"frame_{i+1:02d}_seed_{seed:06d}.png"

                try:
                    task_id = image_gen_pool.submit(
                        generator_type=req.image_generator,
                        prompt=req.scene_description,
                        output_path=str(frame_path),
                        model_id=req.image_generator_model,
                    )
                    result = image_gen_pool.get_result(task_id, timeout=300.0)

                    if result.get("ok"):
                        actual_path = result.get("path", str(frame_path))
                        image_queue.put((i, seed, actual_path, None))
                    else:
                        image_queue.put((i, seed, None, result.get("error", "Image gen failed")))

                except Exception as exc:
                    logger.error(f"Image gen {i+1} failed: {exc}")
                    image_queue.put((i, seed, None, str(exc)))

            image_queue.put(None)  # Sentinel

        def vlm_consumer():
            """Consume images and run VLM inference with combined prompt."""
            while True:
                item = image_queue.get()
                if item is None:
                    break

                i, seed, image_path, error = item

                if error or not image_path:
                    with results_lock:
                        results[i] = {
                            "seed": seed,
                            "status": "image_error",
                            "error": error,
                            "frame_path": None,
                            "correct": False,
                            "response": "",
                            "statement_values": None,
                        }
                    continue

                # Retry loop for VLM inference + parsing
                question_correct = None
                stmt_values = None
                response_text = ""
                last_error = None

                for attempt in range(MAX_RETRY_ATTEMPTS):
                    try:
                        task_id = vlm_pool.submit(
                            llm_name=req.llm_name,
                            prompt=combined_prompt,
                            image_path=image_path,
                            max_new_tokens=max_tokens,
                            quantization=req.quantization,
                            thinking_level=req.thinking_level,
                        )
                        vlm_result = vlm_pool.get_result(task_id, timeout=120.0)

                        if not vlm_result.get("ok"):
                            last_error = vlm_result.get("error", "VLM failed")
                            logger.warning(f"VLM attempt {attempt + 1}/{MAX_RETRY_ATTEMPTS} failed: {last_error}")
                            continue

                        response_text = vlm_result.get("text", "")

                        # Parse combined response
                        question_correct, stmt_values = parse_combined_response(
                            response_text, req.expected_answer_option, num_statements
                        )

                        if question_correct is None:
                            last_error = f"Parse failed: {response_text[:100]}..."
                            logger.warning(f"VLM attempt {attempt + 1}/{MAX_RETRY_ATTEMPTS} parse failed")
                            continue

                        # Success - both VLM and parse worked
                        break

                    except Exception as exc:
                        last_error = str(exc)
                        logger.warning(f"VLM attempt {attempt + 1}/{MAX_RETRY_ATTEMPTS} exception: {exc}")

                # Handle results after retry loop
                if question_correct is None:
                    # All retries failed
                    logger.error(f"VLM inference {i+1} failed after {MAX_RETRY_ATTEMPTS} attempts: {last_error}")
                    with results_lock:
                        results[i] = {
                            "seed": seed,
                            "status": "vlm_error",
                            "error": f"{last_error} (after {MAX_RETRY_ATTEMPTS} attempts)",
                            "frame_path": image_path,
                            "correct": False,
                            "response": response_text,
                            "statement_values": None,
                        }
                    continue

                # Success
                with results_lock:
                    results[i] = {
                        "seed": seed,
                        "status": "ok",
                        "frame_path": image_path,
                        "correct": question_correct,
                        "response": response_text,
                        "statement_values": stmt_values,
                    }

        # Run pipeline
        producer = threading.Thread(target=image_producer, daemon=True)
        consumer = threading.Thread(target=vlm_consumer, daemon=True)

        producer.start()
        consumer.start()

        producer.join()
        consumer.join()

        # Aggregate results
        success_entries = []
        failure_entries = []
        kept_paths = []
        seeds = []
        correct_count = 0

        for r in results:
            if r is None:
                continue

            seeds.append(r["seed"])

            if r["status"] == "ok":
                success_entries.append({
                    "seed": r["seed"],
                    "status": "ok",
                    "raw_response": r["response"],
                    "kept_frame": r["frame_path"],
                    "response_contains_expected": r["correct"],
                })
                kept_paths.append(r["frame_path"])
                correct_count += int(r["correct"])
            else:
                failure_entries.append({
                    "seed": r["seed"],
                    "status": r["status"],
                    "error": r.get("error", ""),
                    "raw_response": r.get("response", ""),
                    "kept_frame": r.get("frame_path"),
                    "parse_error": True,
                })

        total = len(success_entries)
        accuracy = correct_count / total if total > 0 else None
        mean_failure = 1.0 - accuracy if accuracy is not None else 0.0
        variance = (accuracy * (1 - accuracy) / total) if total > 1 and accuracy else 0.0

        # Build concept scores from parsed statement values (aggregated across ALL samples)
        concept_scores = []
        if num_statements > 0 and statement_info:
            # Collect statement values from ALL successful samples
            all_statement_values = []
            for r in results:
                if r and r.get("status") == "ok" and r.get("statement_values"):
                    all_statement_values.append(r["statement_values"])
            if all_statement_values:
                concept_scores = build_concept_scores_from_all_samples(
                    all_statement_values, statement_info
                )

        # Build sample details
        from scenic_eval.server import SampleDetail
        sample_details = []
        for entry in success_entries:
            sample_details.append(SampleDetail(
                seed=entry["seed"],
                correct=entry["response_contains_expected"],
                model_response=entry["raw_response"],
                parse_error=False,
                frame_path=entry["kept_frame"],
            ))
        for entry in failure_entries:
            sample_details.append(SampleDetail(
                seed=entry["seed"],
                correct=False,
                model_response=entry.get("raw_response", ""),
                parse_error=entry["status"] == "vlm_error",
                frame_path=entry.get("kept_frame"),
            ))

        logger.info(f"ImageGen complete: {total} success, {len(failure_entries)} failed, accuracy={accuracy}")

        # Log failures with error details and raw VLM response
        if failure_entries:
            request_log.info("=" * 50)
            request_log.info("FAILURES:")
            for entry in failure_entries:
                request_log.error(f"  Sample seed={entry['seed']}: {entry['status']} - {entry.get('error', 'unknown')}")
                raw = entry.get("raw_response", "")
                if raw:
                    request_log.error(f"    raw response: {raw[:300]}")

        # Log final results
        request_log.info("=" * 50)
        request_log.info("RESULTS SUMMARY")
        request_log.info("=" * 50)
        request_log.info(f"Request completed: {total} success, {len(failure_entries)} failed")
        request_log.info(f"Question Accuracy: {accuracy:.1%}" if accuracy is not None else "Question Accuracy: N/A")
        request_log.info(f"Question Correct: {correct_count}/{total}")
        request_log.info(f"Mean Failure Rate: {mean_failure:.1%}")

        # Log concept/statement scores
        if concept_scores:
            request_log.info("-" * 50)
            request_log.info("CONCEPT STATEMENT SCORES:")
            total_pos_correct = 0
            total_pos_total = 0
            total_neg_correct = 0
            total_neg_total = 0
            for cs in concept_scores:
                pos_acc = cs['pos_correct'] / cs['pos_total'] if cs['pos_total'] > 0 else 0
                neg_acc = cs['neg_correct'] / cs['neg_total'] if cs['neg_total'] > 0 else 0
                request_log.info(f"  {cs['concept_id']}:")
                request_log.info(f"    pos: {cs['pos_correct']}/{cs['pos_total']} ({pos_acc:.1%})")
                request_log.info(f"    neg: {cs['neg_correct']}/{cs['neg_total']} ({neg_acc:.1%})")
                request_log.info(f"    overall: {cs['score']:.1%}")
                total_pos_correct += cs['pos_correct']
                total_pos_total += cs['pos_total']
                total_neg_correct += cs['neg_correct']
                total_neg_total += cs['neg_total']

            # Total statement score
            total_stmt_correct = total_pos_correct + total_neg_correct
            total_stmt_total = total_pos_total + total_neg_total
            total_stmt_acc = total_stmt_correct / total_stmt_total if total_stmt_total > 0 else 0
            request_log.info("-" * 50)
            request_log.info(f"TOTAL STATEMENT SCORE: {total_stmt_correct}/{total_stmt_total} ({total_stmt_acc:.1%})")
            request_log.info(f"  Positive statements: {total_pos_correct}/{total_pos_total}")
            request_log.info(f"  Negative statements: {total_neg_correct}/{total_neg_total}")
        request_log.info("=" * 50)

        # Clean up file handler
        file_handler.close()
        request_log.removeHandler(file_handler)

        RunResult = _get_run_result_class()
        return RunResult(
            accuracy=accuracy,
            mean_failure=mean_failure,
            variance=variance,
            correct=correct_count,
            total=total,
            seeds=seeds,
            kept_frames=kept_paths,
            model_used=req.llm_name,
            details=success_entries + failure_entries,
            sample_details=sample_details,
            concept_scores=concept_scores,
        )


class ScenicBackend(EvaluationBackend):
    """Scenic + CARLA backend with per-request workers.

    Creates fresh scenic worker process and VLM pool per request for isolation.
    """

    def can_handle(self, req: "RunRequest") -> bool:
        return req.eval_mode == "scenic"

    def run(self, req: "RunRequest") -> "RunResult":
        # Accept either scenic_path (file) or scene_description (inline code)
        if not req.scenic_path and not req.scene_description:
            error_msg = "scenic mode requires either 'scenic_path' (file) or 'scene_description' (inline Scenic DSL code)"
            logger.error(f"Validation error: {error_msg}")
            raise HTTPException(400, error_msg)

        # Create fresh workers for this request
        vlm_pool = self._create_vlm_pool()

        # Import scenic_worker here to avoid loading carla at module import time
        from scenic_eval.scenic_worker import run_scenic_worker

        ctx = multiprocessing.get_context("spawn")
        in_queue = ctx.Queue()
        out_queue = ctx.Queue()
        scenic_proc = ctx.Process(
            target=run_scenic_worker,
            args=(in_queue, out_queue),
            daemon=True,
        )
        scenic_proc.start()
        logger.info("Created fresh VLM pool and scenic worker for request")

        try:
            return self._run_scenic(req, vlm_pool, in_queue, out_queue, scenic_proc)
        finally:
            logger.info("Shutting down workers for request")
            # Shutdown scenic worker
            try:
                in_queue.put({"cmd": "shutdown"})
                scenic_proc.join(timeout=10)
                if scenic_proc.is_alive():
                    scenic_proc.terminate()
                    scenic_proc.join(timeout=2)
            except Exception as e:
                logger.warning(f"Error shutting down scenic worker: {e}")
            # Shutdown VLM pool
            vlm_pool.shutdown()

    def _run_scenic(self, req: "RunRequest", vlm_pool: VLMWorkerPool,
                    in_queue: multiprocessing.Queue, out_queue: multiprocessing.Queue,
                    scenic_proc: multiprocessing.Process) -> "RunResult":
        """Internal method that does the actual work with provided workers."""

        # Create run directory
        run_id = f"scenic_{timestamp_str()}"
        out_root = pathlib.Path(req.output_root) / run_id
        out_root.mkdir(parents=True, exist_ok=True)

        # Handle inline scenic code: write to file in run directory
        if req.scene_description and not req.scenic_path:
            scenic_path = out_root / "scenario.scenic"
            scenic_path.write_text(req.scene_description)
            logger.info(f"Wrote inline scenic code ({len(req.scene_description)} chars) to: {scenic_path}")
        else:
            scenic_path = pathlib.Path(req.scenic_path)
            if not scenic_path.exists():
                error_msg = f"Scenic file not found: {scenic_path}"
                logger.error(f"Validation error: {error_msg}")
                raise HTTPException(400, error_msg)

        logger.info(f"Scenic: path={scenic_path}, n_samples={req.effective_n_samples}")

        # Copy/ensure scenario file is in run directory
        scenario_path = out_root / "scenario.scenic"
        if not scenario_path.exists():
            shutil.copy2(scenic_path, scenario_path)

        # Create request-specific log file for debugging
        request_log_path = out_root / "server_request.log"
        request_log = logging.getLogger(f"scenic_request_{run_id}")
        request_log.setLevel(logging.DEBUG)
        file_handler = logging.FileHandler(request_log_path)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        request_log.addHandler(file_handler)

        request_log.info(f"Request started: eval_mode={req.eval_mode}, n_samples={req.effective_n_samples}")
        request_log.info(f"Algorithm: {req.algorithm or 'unknown'}")
        request_log.info(f"Concepts: {req.concept_ids or []}")
        request_log.info(f"Scenic path: {scenic_path}")
        request_log.info(f"Output directory: {out_root}")
        request_log.info(f"VLM model: {req.llm_name}")
        request_log.info(f"Prompt: {req.prompt}")
        request_log.info(f"Expected answer: {req.expected_answer}")

        # Create VLM log file
        vlm_log_path = out_root / "vlm.log"
        vlm_log = logging.getLogger(f"vlm_{run_id}")
        vlm_log.setLevel(logging.DEBUG)
        vlm_log.propagate = False  # Don't propagate to root logger (no stdout)
        vlm_file_handler = logging.FileHandler(vlm_log_path)
        vlm_file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
        vlm_log.addHandler(vlm_file_handler)

        # Build combined prompt (statements + question in one call)
        combined_prompt, num_statements, statement_info = build_combined_prompt(
            req.prompt, req.concept_statements
        )
        max_tokens = max(req.max_new_tokens, 200) if num_statements > 0 else req.max_new_tokens
        # Gemini 3 thinking tokens share the max_output_tokens budget
        max_tokens += _thinking_token_overhead(req.thinking_level)
        request_log.info(f"Combined prompt ({num_statements} statements):\n{combined_prompt}")

        # Track statement values from ALL samples for aggregation
        all_statement_values: List[List[bool]] = []

        # Get a GPU for CARLA from config
        carla_gpu = self.config.image_gen_devices[0] if self.config.image_gen_devices else 0

        scenic_config = {
            "scenic_path": str(scenario_path),
            "run_dir": str(out_root),
            "num_examples": req.effective_n_samples,
            "use_frame_num": req.use_frame_num,
            "scenic_time_seconds": req.scenic_time_seconds,
            "inter_attempt_delay": req.inter_attempt_delay,
            "frame_wait_timeout": req.frame_wait_timeout,
            "seeds": req.seeds or [],
            "carla_image": req.carla_image,
            "carla_name": req.carla_name,
            "carla_gpu_device": carla_gpu,
            "carla_rpc_port": req.carla_rpc_port,
        }

        task_id = str(uuid.uuid4())

        # Send task to scenic worker (fresh queue, no stale events possible)
        in_queue.put({"cmd": "run", "task_id": task_id, "config": scenic_config})

        kept_paths = []
        success_seeds = []
        success_entries = []
        failure_entries = []
        correct = 0
        scenic_done = False
        model_used = req.llm_name

        # === Pipeline: Submit VLM tasks as frames arrive (non-blocking) ===
        pending_vlm = []  # List of (event, task_id)
        request_log.info("Starting pipeline: CARLA render + VLM submit...")

        while not scenic_done:
            try:
                event = out_queue.get(timeout=0.1)
            except queue.Empty:
                # Check if scenic worker process crashed
                if not scenic_proc.is_alive():
                    exit_code = scenic_proc.exitcode
                    error_msg = f"Scenic worker crashed (exit code {exit_code}). CARLA may have failed to start."
                    logger.error(error_msg)
                    request_log.error(f"SCENIC_CRASH | {error_msg}")
                    failure_entries.append({
                        "seed": None,
                        "status": "scenic_crash",
                        "error": error_msg,
                        "raw_response": "",
                        "kept_frame": None,
                        "parse_error": True,
                    })
                    # Clean up zombie process
                    scenic_proc.join(timeout=1)
                    scenic_done = True  # Exit the loop
                continue

            etype = event.get("type")

            if etype == "frame":
                # Submit to VLM immediately (non-blocking) - CARLA continues rendering
                frame_path = event["frame_path"]
                task_id = vlm_pool.submit(
                    llm_name=req.llm_name,
                    prompt=combined_prompt,
                    image_path=frame_path,
                    max_new_tokens=max_tokens,
                    quantization=req.quantization,
                    thinking_level=req.thinking_level,
                )
                pending_vlm.append((event, task_id))
                request_log.debug(f"Frame {len(pending_vlm)} submitted to VLM: {Path(frame_path).name}")

            elif etype == "attempt":
                failure_entries.append({
                    "seed": event.get("seed"),
                    "status": event.get("status", "no_frame"),
                    "raw_response": "",
                    "kept_frame": None,
                    "parse_error": True,
                })

            elif etype == "error":
                error_msg = event.get("message", "Scenic worker error")
                logger.error(f"Scenic error: {error_msg}")
                vlm_log.error(f"SCENIC_ERROR | {error_msg}")
                vlm_file_handler.flush()
                failure_entries.append({
                    "seed": event.get("seed"),
                    "status": "scenic_error",
                    "error": error_msg,
                    "raw_response": "",
                    "kept_frame": None,
                    "parse_error": True,
                })
                scenic_done = True

            elif etype == "done":
                scenic_done = True

        request_log.info(f"Pipeline phase 1 complete: {len(pending_vlm)} frames submitted to VLM")

        # === Collect VLM results (queue-based with retries at back) ===
        request_log.info("Collecting VLM results...")

        # Convert to queue: (event, task_id, retry_count)
        vlm_queue = [(event, task_id, 0) for event, task_id in pending_vlm]

        while vlm_queue:
            event, task_id, retry_count = vlm_queue.pop(0)
            frame_path = event["frame_path"]
            vlm_wait_start = time.time()

            try:
                vlm_result = vlm_pool.get_result(task_id, timeout=120.0)
                vlm_wait_time = time.time() - vlm_wait_start
            except Exception as exc:
                vlm_wait_time = time.time() - vlm_wait_start
                # VLM error - retry if under limit
                error_msg = str(exc)
                request_log.warning(f"VLM exception wait={vlm_wait_time:.2f}s (retry {retry_count + 1}/{MAX_RETRY_ATTEMPTS}): {error_msg}")
                if retry_count + 1 < MAX_RETRY_ATTEMPTS:
                    new_task_id = vlm_pool.submit(
                        llm_name=req.llm_name, prompt=combined_prompt, image_path=frame_path,
                        max_new_tokens=max_tokens, quantization=req.quantization, thinking_level=req.thinking_level,
                    )
                    vlm_queue.append((event, new_task_id, retry_count + 1))
                else:
                    failure_entries.append({
                        "seed": event.get("seed"), "status": "vlm_error", "error": error_msg,
                        "raw_response": "", "kept_frame": frame_path, "parse_error": True,
                    })
                continue

            if not vlm_result.get("ok"):
                # VLM failed - retry if under limit
                error_msg = vlm_result.get("error", "VLM failed")
                request_log.warning(f"VLM error wait={vlm_wait_time:.2f}s (retry {retry_count + 1}/{MAX_RETRY_ATTEMPTS}): {error_msg}")
                if retry_count + 1 < MAX_RETRY_ATTEMPTS:
                    new_task_id = vlm_pool.submit(
                        llm_name=req.llm_name, prompt=combined_prompt, image_path=frame_path,
                        max_new_tokens=max_tokens, quantization=req.quantization, thinking_level=req.thinking_level,
                    )
                    vlm_queue.append((event, new_task_id, retry_count + 1))
                else:
                    failure_entries.append({
                        "seed": event.get("seed"), "status": "vlm_error", "error": error_msg,
                        "raw_response": "", "kept_frame": frame_path, "parse_error": True,
                    })
                continue

            response_text = vlm_result.get("text", "")
            question_correct, stmt_values = parse_combined_response(
                response_text, req.expected_answer_option, num_statements
            )

            if question_correct is None:
                # Parse failed - retry if under limit
                request_log.warning(f"Parse failed wait={vlm_wait_time:.2f}s (retry {retry_count + 1}/{MAX_RETRY_ATTEMPTS}): {response_text[:100]}...")
                if retry_count + 1 < MAX_RETRY_ATTEMPTS:
                    new_task_id = vlm_pool.submit(
                        llm_name=req.llm_name, prompt=combined_prompt, image_path=frame_path,
                        max_new_tokens=max_tokens, quantization=req.quantization, thinking_level=req.thinking_level,
                    )
                    vlm_queue.append((event, new_task_id, retry_count + 1))
                else:
                    vlm_log.error(f"FAILED | image={frame_path} | parse failed after {MAX_RETRY_ATTEMPTS} attempts")
                    vlm_log.error(f"  last response: {response_text[:200]}")
                    failure_entries.append({
                        "seed": event.get("seed"), "status": "vlm_error", "error": f"Parse failed: {response_text[:100]}",
                        "raw_response": response_text, "kept_frame": frame_path, "parse_error": True,
                    })
                continue

            # Success!
            if stmt_values is not None:
                all_statement_values.append(stmt_values)

            result_str = "CORRECT" if question_correct else "WRONG"
            vlm_log.info(f"{result_str} | image={Path(frame_path).name} | wait={vlm_wait_time:.2f}s | expected={req.expected_answer} ({req.expected_answer_option})")
            vlm_log.info(f"  response:\n{response_text}")
            vlm_file_handler.flush()
            request_log.info(f"VLM OK: {Path(frame_path).name} wait={vlm_wait_time:.2f}s {result_str}")

            correct += int(question_correct)
            kept_paths.append(frame_path)
            success_seeds.append(event.get("seed"))

            success_entries.append({
                "seed": event.get("seed"),
                "status": "ok" if event.get("scenic_ok", True) else "scenic_timeout",
                "raw_response": response_text,
                "kept_frame": frame_path,
                "response_contains_expected": question_correct,
            })

        request_log.info(f"Pipeline complete: {len(success_entries)} success, {len(failure_entries)} failed")

        total = len(success_entries)
        acc = correct / total if total else None

        # Build concept scores from parsed statement values (aggregated across ALL samples)
        concept_scores = []
        if num_statements > 0 and statement_info and all_statement_values:
            concept_scores = build_concept_scores_from_all_samples(
                all_statement_values, statement_info
            )

        # VLM log summary
        vlm_log.info("=" * 50)
        vlm_log.info(f"SUMMARY: {correct}/{total} correct ({acc*100:.1f}% accuracy)" if acc is not None else "SUMMARY: No samples")
        vlm_log.info(f"Expected: {req.expected_answer}")

        # Log concept scores
        if concept_scores:
            vlm_log.info("CONCEPT SCORES:")
            for cs in concept_scores:
                vlm_log.info(f"  {cs['concept_id']}: pos={cs['pos_correct']}/{cs['pos_total']}, neg={cs['neg_correct']}/{cs['neg_total']}, score={cs['score']:.1%}")
        vlm_file_handler.flush()

        # Server request log summary
        request_log.info("=" * 50)
        request_log.info(f"Request completed: {len(success_entries)} success, {len(failure_entries)} failed")
        if acc is not None:
            request_log.info(f"Accuracy: {acc*100:.1f}% ({correct}/{total})")
        if failure_entries:
            timeout_failures = sum(1 for f in failure_entries if "timeout" in str(f.get("error", "")).lower())
            parse_failures = sum(1 for f in failure_entries if f.get("status") == "vlm_error" and "parse" in str(f.get("error", "")).lower())
            other_failures = len(failure_entries) - timeout_failures - parse_failures
            request_log.info(f"Failures: {timeout_failures} timeout, {parse_failures} parse, {other_failures} other")
        file_handler.flush()

        # Clean up file handlers
        file_handler.close()
        request_log.removeHandler(file_handler)
        vlm_file_handler.close()
        vlm_log.removeHandler(vlm_file_handler)

        RunResult = _get_run_result_class()
        return RunResult(
            accuracy=acc,
            correct=correct,
            total=total,
            seeds=success_seeds,
            kept_frames=kept_paths,
            model_used=model_used,
            details=success_entries + failure_entries,
            concept_scores=concept_scores,
        )


def get_backend_for_request(
    req: "RunRequest",
    config: "ServerStartupConfig",
) -> EvaluationBackend:
    """Factory function to get appropriate backend."""
    backends = [
        ScenicBackend(config=config),
        ImageGenBackend(config=config),
    ]

    for backend in backends:
        if backend.can_handle(req):
            return backend

    raise HTTPException(400, f"No backend for mode: {req.eval_mode}")
