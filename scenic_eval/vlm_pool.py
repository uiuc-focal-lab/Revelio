"""VLM Worker Pool - parallel VLM inference across multiple GPUs."""

from __future__ import annotations

import logging
import multiprocessing
import os
import queue
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


@dataclass
class VLMTask:
    task_id: str
    llm_name: str
    prompt: str
    image_path: str
    max_new_tokens: int = 128
    assigned_device: Optional[int] = None


@dataclass
class VLMResult:
    task_id: str
    ok: bool
    text: str = ""
    error: str = ""
    model_used: str = ""
    device: str = ""


@dataclass
class GPUState:
    device_id: int
    worker_count: int = 0
    current_model: Optional[str] = None


def _vlm_worker_process(
    device_id: int,
    in_queue: multiprocessing.Queue,
    out_queue: multiprocessing.Queue,
):
    """Worker process for VLM inference on a single GPU."""
    from scenic_eval.vlm import VLMManager

    manager = VLMManager()
    logger.info(f"VLM worker started on cuda:{device_id}")

    while True:
        try:
            task = in_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if task is None:
            logger.info(f"VLM worker on cuda:{device_id} shutting down")
            manager.unload()
            break

        if not isinstance(task, dict):
            continue

        task_id = task.get("task_id", "unknown")
        llm_name = task.get("llm_name", "")
        prompt = task.get("prompt", "")
        image_path = task.get("image_path", "")
        max_new_tokens = task.get("max_new_tokens", 128)

        try:
            manager.load(llm_name, cuda_device=device_id)
            text = manager.infer_image(prompt, image_path, max_new_tokens=max_new_tokens)

            out_queue.put({
                "task_id": task_id,
                "ok": True,
                "text": text,
                "model_used": manager.current_name or llm_name,
                "device": f"cuda:{device_id}",
            })

        except Exception as exc:
            logger.exception(f"VLM inference failed on cuda:{device_id}: {exc}")
            out_queue.put({
                "task_id": task_id,
                "ok": False,
                "text": "",
                "error": str(exc),
                "model_used": llm_name,
                "device": f"cuda:{device_id}",
            })


class VLMWorkerPool:
    """Pool of VLM workers with greedy GPU assignment."""

    def __init__(
        self,
        num_workers: int = 1,
        available_gpus: Optional[List[int]] = None,
    ):
        self.num_workers = num_workers

        if available_gpus is None:
            if torch.cuda.is_available():
                available_gpus = list(range(torch.cuda.device_count()))
            else:
                available_gpus = []

        self.available_gpus = available_gpus
        self.gpu_states: Dict[int, GPUState] = {
            gpu_id: GPUState(device_id=gpu_id) for gpu_id in available_gpus
        }
        self._workers: List[Tuple[multiprocessing.Process, int, multiprocessing.Queue]] = []
        self._ctx = multiprocessing.get_context("spawn")
        self._out_queue: Optional[multiprocessing.Queue] = None
        self._pending: Dict[str, threading.Event] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._result_thread: Optional[threading.Thread] = None
        self._shutdown = False

    def _greedy_assign_gpu(self) -> int:
        """Return GPU with fewest workers."""
        if not self.available_gpus:
            raise RuntimeError("No GPUs available")
        return min(self.available_gpus, key=lambda g: self.gpu_states[g].worker_count)

    def start(self):
        """Start all worker processes."""
        if self._workers:
            return
        if not self.available_gpus:
            logger.warning("No GPUs available")
            return

        self._out_queue = self._ctx.Queue()
        self._shutdown = False

        for _ in range(self.num_workers):
            gpu_id = self._greedy_assign_gpu()
            self.gpu_states[gpu_id].worker_count += 1

            in_queue = self._ctx.Queue()
            proc = self._ctx.Process(
                target=_vlm_worker_process,
                args=(gpu_id, in_queue, self._out_queue),
                daemon=True,
            )
            proc.start()
            self._workers.append((proc, gpu_id, in_queue))

        self._result_thread = threading.Thread(target=self._collect_results, daemon=True)
        self._result_thread.start()
        logger.info(f"VLM pool started: {self.num_workers} workers")

    def _collect_results(self):
        """Background thread to collect results from workers."""
        while not self._shutdown:
            try:
                result = self._out_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            except Exception:
                if self._shutdown:
                    break
                continue

            if result is None:
                continue

            task_id = result.get("task_id")
            if task_id:
                with self._lock:
                    self._results[task_id] = result
                    if task_id in self._pending:
                        self._pending[task_id].set()

    def submit(
        self,
        llm_name: str,
        prompt: str,
        image_path: str,
        max_new_tokens: int = 128,
    ) -> str:
        """Submit a VLM inference task. Returns task ID."""
        if not self._workers:
            raise RuntimeError("Pool not started")

        task_id = str(uuid.uuid4())
        worker = self._workers[hash(task_id) % len(self._workers)]
        _, _, in_queue = worker

        with self._lock:
            self._pending[task_id] = threading.Event()

        in_queue.put({
            "task_id": task_id,
            "llm_name": llm_name,
            "prompt": prompt,
            "image_path": image_path,
            "max_new_tokens": max_new_tokens,
        })
        return task_id

    def get_result(self, task_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Get result for a task (blocking). Returns dict with ok, text, error keys."""
        with self._lock:
            if task_id in self._results:
                return self._results.pop(task_id)
            event = self._pending.get(task_id)
            if event is None:
                raise KeyError(f"Unknown task_id: {task_id}")

        if not event.wait(timeout=timeout):
            raise TimeoutError(f"Timeout waiting for task {task_id}")

        with self._lock:
            self._pending.pop(task_id, None)
            return self._results.pop(task_id, {"ok": False, "error": "Result not found"})

    def shutdown(self, wait: bool = True, timeout: float = 5.0):
        """Shutdown all workers."""
        self._shutdown = True

        for _, _, in_queue in self._workers:
            try:
                in_queue.put(None)
            except Exception:
                pass

        if wait:
            for proc, gpu_id, _ in self._workers:
                proc.join(timeout=timeout)
                if proc.is_alive():
                    proc.terminate()

        self._workers.clear()
        for gpu_id in self.gpu_states:
            self.gpu_states[gpu_id].worker_count = 0
        logger.info("VLM pool shutdown")

    def get_gpu_usage(self) -> Dict[int, int]:
        """Return worker count per GPU."""
        return {gpu_id: state.worker_count for gpu_id, state in self.gpu_states.items()}

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False


def parallel_vlm_infer(
    tasks: List[Dict[str, Any]],
    num_workers: int = 1,
    available_gpus: Optional[List[int]] = None,
    timeout: float = 300.0,
) -> List[Dict[str, Any]]:
    """Run multiple VLM tasks in parallel. Returns results in same order as tasks."""
    with VLMWorkerPool(num_workers=num_workers, available_gpus=available_gpus) as pool:
        task_ids = [
            pool.submit(
                llm_name=t["llm_name"],
                prompt=t["prompt"],
                image_path=t["image_path"],
                max_new_tokens=t.get("max_new_tokens", 128),
            )
            for t in tasks
        ]

        results = []
        for tid in task_ids:
            try:
                results.append(pool.get_result(tid, timeout=timeout))
            except (TimeoutError, Exception) as exc:
                results.append({"ok": False, "error": str(exc)})
        return results
