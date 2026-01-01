"""
Evaluation Backends with Pipeline Parallelism.

Backends use GPU pools for parallel execution:
- TabletopBackend: Pipeline parallel image gen → VLM
- ScenicBackend: CARLA subprocess → VLM pool
"""

from __future__ import annotations

import logging
import pathlib
import queue
import re
import shutil
import threading
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from fastapi import HTTPException

from scenic_eval.utils import evaluate_response, timestamp_str

if TYPE_CHECKING:
    from scenic_eval.server import RunRequest, RunResult
    from scenic_eval.vlm_pool import VLMWorkerPool
    from scenic_eval.image_gen_pool import ImageGenWorkerPool

logger = logging.getLogger("evaluation_backend")

MAX_RETRY_ATTEMPTS = 3


def _get_run_result_class():
    from scenic_eval.server import RunResult
    return RunResult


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


def evaluate_concept_statements_with_pool(
    concept_statements: List[Dict[str, Any]],
    frame_path: str,
    llm_name: str,
    vlm_pool: "VLMWorkerPool",
    max_new_tokens: int = 100,
) -> List[Dict[str, Any]]:
    """Evaluate concept understanding using VLM pool."""
    if not concept_statements:
        return []

    all_statements = []
    for cs in concept_statements:
        concept_id = cs.get("concept_id", "unknown")
        for stmt in cs.get("pos", []):
            all_statements.append((concept_id, stmt, True))
        for stmt in cs.get("neg", []):
            all_statements.append((concept_id, stmt, False))

    if not all_statements:
        return []

    prompt_lines = [
        "Look at the image and evaluate each statement as True (T) or False (F).",
        "",
        "Statements:",
    ]
    for idx, (_, stmt, _) in enumerate(all_statements, 1):
        prompt_lines.append(f"{idx}. {stmt}")

    prompt_lines.extend([
        "",
        "Respond in this exact format:",
        "Statements: T,F,T,...",
        "",
        f"Provide exactly {len(all_statements)} values (T or F) separated by commas.",
    ])
    prompt = "\n".join(prompt_lines)

    responses = None
    last_response = ""

    for attempt in range(MAX_RETRY_ATTEMPTS):
        try:
            task_id = vlm_pool.submit(
                llm_name=llm_name,
                prompt=prompt,
                image_path=frame_path,
                max_new_tokens=max_new_tokens,
            )
            result = vlm_pool.get_result(task_id, timeout=120.0)

            if not result.get("ok"):
                logger.warning(f"Attempt {attempt + 1}: VLM error: {result.get('error')}")
                continue

            last_response = result.get("text", "")
            parsed = parse_tf_response(last_response, len(all_statements))
            if parsed is not None:
                responses = parsed
                break

            logger.warning(f"Attempt {attempt + 1}: Could not parse: {last_response[:100]}...")

        except Exception as exc:
            logger.warning(f"Attempt {attempt + 1} failed: {exc}")

    if responses is None:
        responses = _fallback_parse_response(last_response, len(all_statements))

    if responses is None:
        logger.error(f"Could not parse concept response: {last_response}")
        return []

    concept_results = {}
    for idx, (concept_id, stmt, is_pos) in enumerate(all_statements):
        if concept_id not in concept_results:
            concept_results[concept_id] = {
                "pos_correct": 0, "pos_total": 0,
                "neg_correct": 0, "neg_total": 0
            }

        if idx >= len(responses):
            continue

        model_said_true = responses[idx]

        if is_pos:
            concept_results[concept_id]["pos_total"] += 1
            if model_said_true:
                concept_results[concept_id]["pos_correct"] += 1
        else:
            concept_results[concept_id]["neg_total"] += 1
            if not model_said_true:
                concept_results[concept_id]["neg_correct"] += 1

    scores = []
    for concept_id, counts in concept_results.items():
        total = counts["pos_total"] + counts["neg_total"]
        correct = counts["pos_correct"] + counts["neg_correct"]
        score = correct / total if total > 0 else 0.0
        scores.append({
            "concept_id": concept_id,
            "pos_correct": counts["pos_correct"],
            "pos_total": counts["pos_total"],
            "neg_correct": counts["neg_correct"],
            "neg_total": counts["neg_total"],
            "score": score,
        })

    return scores


class EvaluationBackend(ABC):
    """Abstract base class for evaluation backends."""

    def __init__(
        self,
        vlm_pool: Optional["VLMWorkerPool"] = None,
        image_gen_pool: Optional["ImageGenWorkerPool"] = None,
    ):
        self.vlm_pool = vlm_pool
        self.image_gen_pool = image_gen_pool

    @abstractmethod
    def run(self, req: "RunRequest") -> "RunResult":
        pass

    @abstractmethod
    def can_handle(self, req: "RunRequest") -> bool:
        pass


class TabletopBackend(EvaluationBackend):
    """Tabletop evaluation with pipeline parallelism."""

    def can_handle(self, req: "RunRequest") -> bool:
        return req.eval_mode == "tabletop"

    def run(self, req: "RunRequest") -> "RunResult":
        if not req.scene_description:
            raise HTTPException(400, "scene_description required for tabletop mode")

        if self.vlm_pool is None or self.image_gen_pool is None:
            raise HTTPException(500, "Pools not initialized")

        n_samples = req.effective_n_samples
        logger.info(f"Tabletop: n_samples={n_samples}, generator={req.image_generator}")

        run_id = f"tabletop_{timestamp_str()}"
        out_root = pathlib.Path(req.output_root) / run_id
        out_root.mkdir(parents=True, exist_ok=True)

        (out_root / "scene_description.txt").write_text(req.scene_description)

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
                    task_id = self.image_gen_pool.submit(
                        generator_type=req.image_generator,
                        prompt=req.scene_description,
                        output_path=str(frame_path),
                        model_id=req.image_generator_model,
                    )
                    result = self.image_gen_pool.get_result(task_id, timeout=300.0)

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
            """Consume images and run VLM inference."""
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
                        }
                    continue

                try:
                    task_id = self.vlm_pool.submit(
                        llm_name=req.llm_name,
                        prompt=req.prompt,
                        image_path=image_path,
                        max_new_tokens=req.max_new_tokens,
                    )
                    vlm_result = self.vlm_pool.get_result(task_id, timeout=120.0)

                    if vlm_result.get("ok"):
                        response_text = vlm_result.get("text", "")
                        correct = evaluate_response(
                            response_text,
                            req.expected_answer,
                            method=req.evaluation_method,
                            options=req.evaluation_options,
                        )
                        with results_lock:
                            results[i] = {
                                "seed": seed,
                                "status": "ok",
                                "frame_path": image_path,
                                "correct": correct,
                                "response": response_text,
                            }
                    else:
                        with results_lock:
                            results[i] = {
                                "seed": seed,
                                "status": "vlm_error",
                                "error": vlm_result.get("error"),
                                "frame_path": image_path,
                                "correct": False,
                                "response": "",
                            }

                except Exception as exc:
                    logger.error(f"VLM inference {i+1} failed: {exc}")
                    with results_lock:
                        results[i] = {
                            "seed": seed,
                            "status": "vlm_error",
                            "error": str(exc),
                            "frame_path": image_path,
                            "correct": False,
                            "response": "",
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
                    "kept_frame": r.get("frame_path"),
                })

        total = len(success_entries)
        accuracy = correct_count / total if total > 0 else None
        mean_failure = 1.0 - accuracy if accuracy is not None else 0.0
        variance = (accuracy * (1 - accuracy) / total) if total > 1 and accuracy else 0.0

        # Concept evaluation
        concept_scores = []
        if req.concept_statements and kept_paths:
            concept_scores = evaluate_concept_statements_with_pool(
                req.concept_statements,
                kept_paths[0],
                req.llm_name,
                self.vlm_pool,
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
                model_response="",
                parse_error=entry["status"] == "vlm_error",
                frame_path=entry.get("kept_frame"),
            ))

        logger.info(f"Tabletop complete: {total} success, {len(failure_entries)} failed, accuracy={accuracy}")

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
    """Scenic + CARLA backend using VLM pool."""

    def can_handle(self, req: "RunRequest") -> bool:
        return req.eval_mode == "scenic"

    def run(self, req: "RunRequest") -> "RunResult":
        from scenic_eval.server import _SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE

        if not req.scenic_path:
            raise HTTPException(400, "scenic_path required for scenic mode")

        if self.vlm_pool is None:
            raise HTTPException(500, "VLM pool not initialized")

        scenic_path = pathlib.Path(req.scenic_path)
        if not scenic_path.exists():
            raise HTTPException(400, f"Scenic file not found: {scenic_path}")

        logger.info(f"Scenic: path={scenic_path}, n_samples={req.num_examples}")

        run_id = f"{scenic_path.stem}_{timestamp_str()}"
        out_root = pathlib.Path(req.output_root) / run_id
        out_root.mkdir(parents=True, exist_ok=True)

        scenario_path = out_root / "scenario.scenic"
        shutil.copy2(scenic_path, scenario_path)

        # Get a GPU from image_gen pool for CARLA (if available)
        carla_gpu = 0
        if self.image_gen_pool and self.image_gen_pool.available_gpus:
            carla_gpu = self.image_gen_pool.available_gpus[0]

        config = {
            "scenic_path": str(scenario_path),
            "run_dir": str(out_root),
            "num_examples": req.num_examples,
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

        if _SCENIC_IN_QUEUE is None or _SCENIC_OUT_QUEUE is None:
            raise HTTPException(500, "Scenic worker not initialized")

        task_id = str(uuid.uuid4())
        _SCENIC_IN_QUEUE.put({"cmd": "run", "task_id": task_id, "config": config})

        kept_paths = []
        success_seeds = []
        success_entries = []
        failure_entries = []
        correct = 0
        scenic_done = False
        model_used = req.llm_name

        import queue as queue_mod
        finished = False

        while not finished:
            try:
                event = _SCENIC_OUT_QUEUE.get(timeout=0.1)
            except queue_mod.Empty:
                event = None

            if event is None:
                if scenic_done and len(success_entries) >= req.num_examples:
                    break
                continue

            if event.get("task_id") != task_id:
                continue

            etype = event.get("type")

            if etype == "frame":
                frame_path = event["frame_path"]

                try:
                    vlm_task_id = self.vlm_pool.submit(
                        llm_name=req.llm_name,
                        prompt=req.prompt,
                        image_path=frame_path,
                        max_new_tokens=req.max_new_tokens,
                    )
                    vlm_result = self.vlm_pool.get_result(vlm_task_id, timeout=120.0)

                    if not vlm_result.get("ok"):
                        raise RuntimeError(vlm_result.get("error", "VLM failed"))

                    response_text = vlm_result.get("text", "")

                except Exception as exc:
                    logger.error(f"VLM inference failed: {exc}")
                    continue

                contains = evaluate_response(
                    response_text,
                    req.expected_answer,
                    method=req.evaluation_method,
                    options=req.evaluation_options,
                )

                correct += int(contains)
                kept_paths.append(frame_path)
                success_seeds.append(event.get("seed"))

                success_entries.append({
                    "seed": event.get("seed"),
                    "status": "ok" if event.get("scenic_ok", True) else "scenic_timeout",
                    "raw_response": response_text,
                    "kept_frame": frame_path,
                    "response_contains_expected": contains,
                })

            elif etype == "attempt":
                record = {
                    "seed": event.get("seed"),
                    "status": event.get("status", "no_frame"),
                    "raw_response": "",
                    "kept_frame": None,
                }
                failure_entries.append(record)

            elif etype == "error":
                raise HTTPException(500, event.get("message", "Scenic worker error"))

            elif etype == "done":
                scenic_done = True

            if scenic_done and len(success_entries) >= req.num_examples:
                finished = True

        total = len(success_entries)
        acc = correct / total if total else None

        concept_scores = []
        if req.concept_statements and kept_paths:
            concept_scores = evaluate_concept_statements_with_pool(
                req.concept_statements,
                kept_paths[0],
                req.llm_name,
                self.vlm_pool,
            )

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
    vlm_pool: Optional["VLMWorkerPool"] = None,
    image_gen_pool: Optional["ImageGenWorkerPool"] = None,
) -> EvaluationBackend:
    """Factory function to get appropriate backend."""
    backends = [
        ScenicBackend(vlm_pool=vlm_pool, image_gen_pool=image_gen_pool),
        TabletopBackend(vlm_pool=vlm_pool, image_gen_pool=image_gen_pool),
    ]

    for backend in backends:
        if backend.can_handle(req):
            return backend

    raise HTTPException(400, f"No backend for mode: {req.eval_mode}")
