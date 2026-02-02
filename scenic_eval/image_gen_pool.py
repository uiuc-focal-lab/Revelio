"""Image Generator Worker Pool - parallel image generation across GPUs."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import queue
import subprocess
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Path to standalone worker script
_WORKER_SCRIPT = Path(__file__).parent / "image_gen_worker_standalone.py"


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
    """Pool of image generator workers with GPU assignment.

    Supports running workers in a different Python environment by specifying
    python_path. This is useful when the server runs in one environment but
    image generation requires a different environment with diffusers/torch.
    """

    def __init__(
        self,
        num_workers: int = 1,
        available_gpus: Optional[List[int]] = None,
        python_path: Optional[str] = None,
    ):
        """Initialize image gen worker pool.

        Args:
            num_workers: Number of worker processes to spawn
            available_gpus: List of GPU device IDs to use
            python_path: Path to Python interpreter for workers. If None, uses
                         multiprocessing (same Python as server). If specified,
                         spawns standalone worker processes with that interpreter.
        """
        self.num_workers = num_workers
        self.python_path = python_path

        if available_gpus is None:
            try:
                import torch
                if torch.cuda.is_available():
                    available_gpus = list(range(torch.cuda.device_count()))
                else:
                    available_gpus = [0]
            except ImportError:
                available_gpus = [0]

        self.available_gpus = available_gpus
        self._workers: List[Tuple[Any, int, Any]] = []
        self._ctx = multiprocessing.get_context("spawn")
        self._out_queue: Optional[multiprocessing.Queue] = None
        self._pending: Dict[str, threading.Event] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._result_thread: Optional[threading.Thread] = None
        self._shutdown = False
        self._worker_index = 0
        self._use_subprocess = python_path is not None

    def _greedy_assign_gpu(self) -> int:
        """Return GPU with fewest workers."""
        gpu_worker_count = {g: 0 for g in self.available_gpus}
        for _, gpu_id, _ in self._workers:
            if gpu_id in gpu_worker_count:
                gpu_worker_count[gpu_id] += 1
        return min(self.available_gpus, key=lambda g: gpu_worker_count[g])

    def start(self):
        """Start all worker processes."""
        if self._workers:
            return

        self._shutdown = False

        if self._use_subprocess:
            self._start_subprocess_workers()
        else:
            self._start_multiprocessing_workers()

        self._result_thread = threading.Thread(target=self._collect_results, daemon=True)
        self._result_thread.start()

        mode = "subprocess" if self._use_subprocess else "multiprocessing"
        logger.info(f"Image gen pool started: {self.num_workers} workers ({mode} mode)")
        if self._use_subprocess:
            logger.info(f"Image gen workers using Python: {self.python_path}")

    def _start_multiprocessing_workers(self):
        """Start workers using multiprocessing (same Python interpreter)."""
        self._out_queue = self._ctx.Queue()

        for _ in range(self.num_workers):
            gpu_id = self._greedy_assign_gpu()

            in_queue = self._ctx.Queue()
            proc = self._ctx.Process(
                target=_image_gen_worker_process,
                args=(gpu_id, in_queue, self._out_queue),
                daemon=True,
            )
            proc.start()
            self._workers.append((proc, gpu_id, in_queue))

    def _start_subprocess_workers(self):
        """Start workers using subprocess (different Python interpreter)."""
        project_root = Path(__file__).parent.parent

        for _ in range(self.num_workers):
            gpu_id = self._greedy_assign_gpu()

            # Set up environment with PYTHONPATH
            env = os.environ.copy()
            existing_pythonpath = env.get("PYTHONPATH", "")
            if existing_pythonpath:
                env["PYTHONPATH"] = f"{project_root}:{existing_pythonpath}"
            else:
                env["PYTHONPATH"] = str(project_root)

            proc = subprocess.Popen(
                [self.python_path, str(_WORKER_SCRIPT), "--device", str(gpu_id)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,  # Line buffered
                env=env,
            )

            # Start stderr reader thread for logging
            stderr_thread = threading.Thread(
                target=self._read_worker_stderr,
                args=(proc, gpu_id),
                daemon=True,
            )
            stderr_thread.start()

            # Start stdout reader thread for results
            stdout_thread = threading.Thread(
                target=self._read_worker_stdout,
                args=(proc,),
                daemon=True,
            )
            stdout_thread.start()

            self._workers.append((proc, gpu_id, proc.stdin))

    def _read_worker_stderr(self, proc: subprocess.Popen, gpu_id: int):
        """Read and log stderr from worker process."""
        prefix = f"[ImageGen-cuda:{gpu_id}]"
        try:
            for line in proc.stderr:
                logger.info(f"{prefix} {line.rstrip()}")
        except Exception:
            pass

    def _read_worker_stdout(self, proc: subprocess.Popen):
        """Read results from worker stdout."""
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    result = json.loads(line)
                    task_id = result.get("task_id")
                    if task_id:
                        with self._lock:
                            self._results[task_id] = result
                            if task_id in self._pending:
                                self._pending[task_id].set()
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON from worker: {line}")
        except Exception:
            pass

    def _collect_results(self):
        """Collect results from multiprocessing workers."""
        if self._use_subprocess:
            # Subprocess mode uses stdout reader threads
            while not self._shutdown:
                threading.Event().wait(0.5)
            return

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

        task_data = {
            "task_id": task_id,
            "generator_type": generator_type,
            "prompt": prompt,
            "output_path": output_path,
            "model_id": model_id,
        }

        if self._use_subprocess:
            # Write JSON to stdin
            stdin = worker[2]
            try:
                stdin.write(json.dumps(task_data) + "\n")
                stdin.flush()
            except Exception as e:
                logger.error(f"Failed to write to worker stdin: {e}")
                with self._lock:
                    self._results[task_id] = {"task_id": task_id, "ok": False, "error": str(e)}
                    self._pending[task_id].set()
        else:
            # Put in multiprocessing queue
            worker[2].put(task_data)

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

        for proc, gpu_id, queue_or_stdin in self._workers:
            try:
                if self._use_subprocess:
                    # Send shutdown command via stdin
                    queue_or_stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    queue_or_stdin.flush()
                else:
                    queue_or_stdin.put(None)
            except Exception:
                pass

        if wait:
            for proc, _, _ in self._workers:
                if self._use_subprocess:
                    proc.wait(timeout=timeout)
                    if proc.poll() is None:
                        proc.terminate()
                else:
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
