"""Image Generator Worker Pool - parallel image generation across GPUs."""

from __future__ import annotations

import logging
import multiprocessing
import queue
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ImageGenTask:
    task_id: str
    generator_type: str
    prompt: str
    output_path: str
    model_id: Optional[str] = None


def _image_gen_worker_process(
    device_id: int,
    in_queue: multiprocessing.Queue,
    out_queue: multiprocessing.Queue,
):
    """Worker process for image generation on a single GPU."""
    from scenic_eval.image_generator import ImageGeneratorManager

    manager = ImageGeneratorManager()
    current_type: Optional[str] = None
    logger.info(f"Image gen worker started on cuda:{device_id}")

    while True:
        try:
            task = in_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if task is None:
            logger.info(f"Image gen worker on cuda:{device_id} shutting down")
            break

        if not isinstance(task, dict):
            continue

        task_id = task.get("task_id", "unknown")
        generator_type = task.get("generator_type", "placeholder")
        prompt = task.get("prompt", "")
        output_path = task.get("output_path", "")
        model_id = task.get("model_id")

        try:
            if current_type != generator_type:
                kwargs = {"device": f"cuda:{device_id}"}
                if model_id:
                    kwargs["model_id"] = model_id
                manager.load(generator_type, **kwargs)
                current_type = generator_type

            result_path = manager.generate_image(prompt, Path(output_path))

            out_queue.put({
                "task_id": task_id,
                "ok": True,
                "path": str(result_path),
                "generator": manager.current_name,
                "device": f"cuda:{device_id}",
            })

        except Exception as exc:
            logger.exception(f"Image generation failed: {exc}")
            out_queue.put({
                "task_id": task_id,
                "ok": False,
                "path": "",
                "error": str(exc),
                "generator": generator_type,
                "device": f"cuda:{device_id}",
            })


class ImageGenWorkerPool:
    """Pool of image generator workers with GPU assignment."""

    def __init__(
        self,
        num_workers: int = 1,
        available_gpus: Optional[List[int]] = None,
    ):
        self.num_workers = num_workers

        if available_gpus is None:
            import torch
            if torch.cuda.is_available():
                available_gpus = list(range(torch.cuda.device_count()))
            else:
                available_gpus = [0]

        self.available_gpus = available_gpus
        self._workers: List[Tuple[multiprocessing.Process, int, multiprocessing.Queue]] = []
        self._ctx = multiprocessing.get_context("spawn")
        self._out_queue: Optional[multiprocessing.Queue] = None
        self._pending: Dict[str, threading.Event] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._result_thread: Optional[threading.Thread] = None
        self._shutdown = False
        self._worker_index = 0

    def start(self):
        """Start all worker processes."""
        if self._workers:
            return

        self._out_queue = self._ctx.Queue()
        self._shutdown = False

        gpu_worker_count: Dict[int, int] = {g: 0 for g in self.available_gpus}

        for _ in range(self.num_workers):
            gpu_id = min(self.available_gpus, key=lambda g: gpu_worker_count[g])
            gpu_worker_count[gpu_id] += 1

            in_queue = self._ctx.Queue()
            proc = self._ctx.Process(
                target=_image_gen_worker_process,
                args=(gpu_id, in_queue, self._out_queue),
                daemon=True,
            )
            proc.start()
            self._workers.append((proc, gpu_id, in_queue))

        self._result_thread = threading.Thread(target=self._collect_results, daemon=True)
        self._result_thread.start()
        logger.info(f"Image gen pool started: {self.num_workers} workers")

    def _collect_results(self):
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
        generator_type: str,
        prompt: str,
        output_path: str,
        model_id: Optional[str] = None,
    ) -> str:
        """Submit an image generation task. Returns task ID."""
        if not self._workers:
            raise RuntimeError("Pool not started")

        task_id = str(uuid.uuid4())
        worker = self._workers[self._worker_index % len(self._workers)]
        self._worker_index += 1

        with self._lock:
            self._pending[task_id] = threading.Event()

        worker[2].put({
            "task_id": task_id,
            "generator_type": generator_type,
            "prompt": prompt,
            "output_path": output_path,
            "model_id": model_id,
        })
        return task_id

    def get_result(self, task_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Get result for a task (blocking)."""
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
            for proc, _, _ in self._workers:
                proc.join(timeout=timeout)
                if proc.is_alive():
                    proc.terminate()

        self._workers.clear()
        logger.info("Image gen pool shutdown")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        return False
