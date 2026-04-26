"""VLM Worker Pool - parallel VLM inference across multiple GPUs."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)

# PID file for tracking worker processes (allows cleanup of orphans)
_PID_FILE = Path("/tmp/vlm_worker_pids.txt")


def _cleanup_orphaned_workers():
    """Kill any orphaned VLM workers from previous runs."""
    if not _PID_FILE.exists():
        return

    try:
        pids_text = _PID_FILE.read_text().strip()
        if not pids_text:
            _PID_FILE.unlink()
            return

        pids = [int(p) for p in pids_text.split('\n') if p.strip()]
        killed = []

        for pid in pids:
            try:
                # Check if process exists
                os.kill(pid, 0)
                # Process exists - kill it
                logger.warning(f"Killing orphaned VLM worker (PID {pid})")
                os.kill(pid, 9)  # SIGKILL
                killed.append(pid)
            except ProcessLookupError:
                # Process doesn't exist - already dead
                pass
            except PermissionError:
                # Can't kill - not our process
                logger.warning(f"Cannot kill PID {pid} - permission denied (not our process)")

        if killed:
            logger.info(f"Cleaned up {len(killed)} orphaned VLM workers")

        # Clear the PID file
        _PID_FILE.unlink()

    except Exception as e:
        logger.warning(f"Error cleaning up orphaned workers: {e}")
        try:
            _PID_FILE.unlink()
        except Exception:
            pass


def _register_worker_pid(pid: int):
    """Add a worker PID to the tracking file."""
    try:
        with open(_PID_FILE, 'a') as f:
            f.write(f"{pid}\n")
    except Exception as e:
        logger.warning(f"Failed to register worker PID {pid}: {e}")


def _unregister_worker_pid(pid: int):
    """Remove a worker PID from the tracking file."""
    try:
        if not _PID_FILE.exists():
            return
        pids_text = _PID_FILE.read_text().strip()
        pids = [p for p in pids_text.split('\n') if p.strip() and int(p) != pid]
        if pids:
            _PID_FILE.write_text('\n'.join(pids) + '\n')
        else:
            _PID_FILE.unlink()
    except Exception as e:
        logger.warning(f"Failed to unregister worker PID {pid}: {e}")


@dataclass
class TaskInfo:
    """Tracks metadata about a submitted task for debugging."""
    task_id: str
    worker_idx: int
    submit_time: float
    image_path: str
    llm_name: str
    prompt: str = ""

# Path to standalone worker script
_WORKER_SCRIPT = Path(__file__).parent / "vlm_worker_standalone.py"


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
    from scenic_eval.vlm import UnifiedVLM

    manager = UnifiedVLM()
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
    """Pool of VLM workers with greedy GPU assignment.

    Supports running VLM workers in a different Python environment by specifying
    python_path. This is useful when the server runs in one environment (e.g., for
    CARLA compatibility) but VLM inference requires a different environment (e.g.,
    for newer transformers with gemma3 support).
    """

    # Timeout for writing to worker stdin (detects stuck workers)
    WRITE_TIMEOUT = 10.0

    def __init__(
        self,
        num_workers: int = 1,
        available_gpus: Optional[List[int]] = None,
        python_path: Optional[str] = None,
        vlm_log_path: Optional[str] = None,
    ):
        """Initialize VLM worker pool.

        Args:
            num_workers: Number of worker processes to spawn
            available_gpus: List of GPU device IDs to use
            python_path: Path to Python interpreter for workers. If None, uses
                         multiprocessing (same Python as server). If specified,
                         spawns standalone worker processes with that interpreter.
            vlm_log_path: Path to write VLM responses log. If None, no logging.
        """
        self.num_workers = num_workers
        self.python_path = python_path

        # Setup per-request VLM logger
        self._vlm_log: Optional[logging.Logger] = None
        self._vlm_log_handler: Optional[logging.FileHandler] = None
        if vlm_log_path:
            self._vlm_log = logging.getLogger(f"vlm_{id(self)}")
            self._vlm_log.setLevel(logging.DEBUG)
            self._vlm_log.propagate = False
            self._vlm_log_handler = logging.FileHandler(vlm_log_path)
            self._vlm_log_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
            self._vlm_log.addHandler(self._vlm_log_handler)

        if available_gpus is None:
            if torch.cuda.is_available():
                available_gpus = list(range(torch.cuda.device_count()))
            else:
                available_gpus = []

        self.available_gpus = available_gpus
        self.gpu_states: Dict[int, GPUState] = {
            gpu_id: GPUState(device_id=gpu_id) for gpu_id in available_gpus
        }

        # Workers can be either multiprocessing.Process or subprocess.Popen
        self._workers: List[Tuple[Any, int, Any]] = []  # (process, gpu_id, queue_or_stdin)
        self._worker_lock = threading.Lock()  # Protects _workers list during restart
        self._ctx = multiprocessing.get_context("spawn")
        self._out_queue: Optional[multiprocessing.Queue] = None
        self._pending: Dict[str, threading.Event] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        self._task_info: Dict[str, TaskInfo] = {}  # Track task metadata for debugging
        self._lock = threading.Lock()
        self._result_thread: Optional[threading.Thread] = None
        self._shutdown = False
        self._use_subprocess = python_path is not None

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

        # Clean up any orphaned workers from previous runs (subprocess mode only)
        if self._use_subprocess:
            _cleanup_orphaned_workers()

        self._shutdown = False

        if self._use_subprocess:
            self._start_subprocess_workers()
        else:
            self._start_multiprocessing_workers()

        self._result_thread = threading.Thread(target=self._collect_results, daemon=True)
        self._result_thread.start()

        mode = "subprocess" if self._use_subprocess else "multiprocessing"
        logger.info(f"VLM pool started: {self.num_workers} workers ({mode} mode)")
        if self._use_subprocess:
            logger.info(f"VLM workers using Python: {self.python_path}")

    def _start_multiprocessing_workers(self):
        """Start workers using multiprocessing (same Python interpreter)."""
        self._out_queue = self._ctx.Queue()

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

    def _start_subprocess_workers(self):
        """Start workers using subprocess (different Python interpreter)."""
        # Get the project root to set PYTHONPATH
        project_root = Path(__file__).parent.parent

        for _ in range(self.num_workers):
            gpu_id = self._greedy_assign_gpu()
            self.gpu_states[gpu_id].worker_count += 1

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
            _register_worker_pid(proc.pid)

    def _create_subprocess_worker(self, gpu_id: int) -> Tuple[subprocess.Popen, int, Any]:
        """Create a single subprocess worker on the specified GPU."""
        project_root = Path(__file__).parent.parent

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
            bufsize=1,
            env=env,
        )

        # Start stderr reader thread
        stderr_thread = threading.Thread(
            target=self._read_worker_stderr,
            args=(proc, gpu_id),
            daemon=True,
        )
        stderr_thread.start()

        # Start stdout reader thread
        stdout_thread = threading.Thread(
            target=self._read_worker_stdout,
            args=(proc,),
            daemon=True,
        )
        stdout_thread.start()

        _register_worker_pid(proc.pid)
        return (proc, gpu_id, proc.stdin)

    def _write_with_timeout(self, stdin, data: str, timeout: float) -> bool:
        """Write to stdin with timeout. Returns True if successful, False if timed out.

        Uses a separate thread to perform the write, allowing the main thread to
        timeout if the worker's pipe buffer is full (worker stuck).
        """
        result = {"success": False, "error": None}

        def do_write():
            try:
                stdin.write(data)
                stdin.flush()
                result["success"] = True
            except Exception as e:
                result["error"] = e

        write_thread = threading.Thread(target=do_write, daemon=True)
        write_thread.start()
        write_thread.join(timeout=timeout)

        if write_thread.is_alive():
            # Write is blocked - worker not reading (stuck)
            logger.warning(f"Write to VLM worker timed out after {timeout}s - worker may be stuck")
            return False

        if result["error"]:
            raise result["error"]

        return result["success"]

    def _restart_worker(self, worker_idx: int) -> None:
        """Kill a stuck worker and start a fresh one in its place."""
        with self._worker_lock:
            if worker_idx >= len(self._workers):
                logger.error(f"Invalid worker index {worker_idx}")
                return

            proc, gpu_id, stdin = self._workers[worker_idx]
            logger.warning(f"Restarting stuck VLM worker {worker_idx} on cuda:{gpu_id}")

            # Kill the stuck worker
            old_pid = proc.pid
            try:
                stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except Exception:
                pass
            # Unregister the old worker PID
            _unregister_worker_pid(old_pid)

            # Start a fresh worker on the same GPU
            new_worker = self._create_subprocess_worker(gpu_id)
            self._workers[worker_idx] = new_worker
            logger.info(f"VLM worker {worker_idx} restarted on cuda:{gpu_id}")

    def _read_worker_stderr(self, proc: subprocess.Popen, gpu_id: int):
        """Read and log worker stderr."""
        try:
            for line in proc.stderr:
                line = line.strip()
                if line:
                    logger.info(f"[VLM-cuda:{gpu_id}] {line}")
        except Exception:
            pass

    def _read_worker_stdout(self, proc: subprocess.Popen):
        """Read worker stdout and collect results."""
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
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON from worker: {e}")
        except Exception:
            pass

    def _collect_results(self):
        """Background thread to collect results from workers (multiprocessing mode only)."""
        # In subprocess mode, results are collected by _read_worker_stdout threads
        if self._use_subprocess:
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
        llm_name: str,
        prompt: str,
        image_path: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 50,
        quantization: str = "fp16",
        thinking_level: str = "minimal",
    ) -> str:
        """Submit a VLM inference task. Returns task ID.

        Args:
            llm_name: Model name (e.g., "gemini:gemini-3-flash-preview")
            prompt: Text prompt
            image_path: Path to image file
            max_new_tokens: Max output tokens
            temperature: Sampling temperature
            top_k: Top-k sampling (for HF models)
            quantization: Quantization type (for HF models)
            thinking_level: For Gemini 3 models ("minimal", "low", "medium", "high")
        """
        if not self._workers:
            raise RuntimeError("Pool not started")

        task_id = str(uuid.uuid4())
        worker_idx = hash(task_id) % len(self._workers)

        with self._worker_lock:
            worker = self._workers[worker_idx]
        _, _, queue_or_stdin = worker

        with self._lock:
            self._pending[task_id] = threading.Event()
            # Track task metadata for debugging timeouts
            self._task_info[task_id] = TaskInfo(
                task_id=task_id,
                worker_idx=worker_idx,
                submit_time=time.time(),
                image_path=image_path,
                llm_name=llm_name,
                prompt=prompt,
            )

        logger.debug(f"Submitting task {task_id[:8]} to worker {worker_idx}: {image_path}")

        task_data = {
            "task_id": task_id,
            "llm_name": llm_name,
            "prompt": prompt,
            "image_path": image_path,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "quantization": quantization,
            "thinking_level": thinking_level,
        }

        if self._use_subprocess:
            # Write JSON line to stdin with timeout to detect stuck workers
            try:
                data = json.dumps(task_data) + "\n"
                write_ok = self._write_with_timeout(queue_or_stdin, data, self.WRITE_TIMEOUT)

                if not write_ok:
                    # Worker is stuck (not reading from stdin)
                    # Restart the worker and return error for this task
                    logger.error(f"VLM worker {worker_idx} is unresponsive, restarting...")
                    self._restart_worker(worker_idx)

                    with self._lock:
                        self._results[task_id] = {
                            "ok": False,
                            "error": "Worker was unresponsive and has been restarted. Please retry.",
                            "task_id": task_id,
                        }
                        self._pending[task_id].set()

            except Exception as e:
                logger.error(f"Failed to send task to worker: {e}")
                with self._lock:
                    self._results[task_id] = {"ok": False, "error": str(e), "task_id": task_id}
                    self._pending[task_id].set()
        else:
            # Put to multiprocessing queue
            queue_or_stdin.put(task_data)

        return task_id

    def get_result(self, task_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Get result for a task (blocking). Returns dict with ok, text, error keys.

        If timeout occurs, the worker that had this task is automatically restarted.
        """
        with self._lock:
            if task_id in self._results:
                # Clean up task info
                self._task_info.pop(task_id, None)
                return self._results.pop(task_id)
            event = self._pending.get(task_id)
            task_info = self._task_info.get(task_id)
            if event is None:
                raise KeyError(f"Unknown task_id: {task_id}")

        if not event.wait(timeout=timeout):
            # Timeout occurred - get diagnostic info and restart worker
            elapsed = time.time() - task_info.submit_time if task_info else 0
            worker_idx = task_info.worker_idx if task_info else (hash(task_id) % len(self._workers))
            image_path = task_info.image_path if task_info else "unknown"

            logger.error(
                f"VLM inference timed out after {elapsed:.1f}s | "
                f"worker={worker_idx} | image={image_path} | task={task_id[:8]}"
            )

            # Restart the stuck worker
            if self._use_subprocess and self._workers:
                logger.warning(f"Restarting worker {worker_idx} due to inference timeout")
                self._restart_worker(worker_idx)

            # Clean up task info
            with self._lock:
                self._task_info.pop(task_id, None)
                self._pending.pop(task_id, None)

            raise TimeoutError(
                f"VLM inference timed out after {elapsed:.1f}s (worker {worker_idx} restarted)"
            )

        with self._lock:
            self._pending.pop(task_id, None)
            task_info = self._task_info.pop(task_id, None)
            result = self._results.pop(task_id, {"ok": False, "error": "Result not found"})

        # Log VLM response (if logging enabled)
        if self._vlm_log:
            image_name = Path(task_info.image_path).name if task_info else "unknown"
            prompt_text = task_info.prompt if task_info else ""

            self._vlm_log.info("=" * 60)
            self._vlm_log.info(f"IMAGE: {image_name} | MODEL: {task_info.llm_name if task_info else '?'} | DEVICE: {result.get('device', '?')}")
            self._vlm_log.info(f"PROMPT:\n{prompt_text}")
            self._vlm_log.info("-" * 40)

            if result.get("ok"):
                response_text = result.get("text", "")
                self._vlm_log.info(f"STATUS: OK")
                self._vlm_log.info(f"RESPONSE:\n{response_text}")
            else:
                self._vlm_log.error(f"STATUS: FAILED | ERROR: {result.get('error', 'unknown')}")

        return result

    def shutdown(self, wait: bool = True, timeout: float = 5.0):
        """Shutdown all workers."""
        self._shutdown = True

        for proc, gpu_id, queue_or_stdin in self._workers:
            try:
                if self._use_subprocess:
                    # Send shutdown command via stdin
                    queue_or_stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    queue_or_stdin.flush()
                    queue_or_stdin.close()
                else:
                    # Send None to multiprocessing queue
                    queue_or_stdin.put(None)
            except Exception:
                pass

        if wait:
            for proc, gpu_id, _ in self._workers:
                if self._use_subprocess:
                    try:
                        proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        # SIGTERM - give process time to clean up
                        logger.warning(f"VLM worker on cuda:{gpu_id} didn't exit gracefully, sending SIGTERM")
                        proc.terminate()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            # SIGKILL - force kill if SIGTERM didn't work
                            logger.warning(f"VLM worker on cuda:{gpu_id} didn't respond to SIGTERM, sending SIGKILL")
                            proc.kill()
                            proc.wait()  # SIGKILL always works
                    # Unregister the worker PID
                    _unregister_worker_pid(proc.pid)
                else:
                    proc.join(timeout=timeout)
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=2.0)
                        if proc.is_alive():
                            proc.kill()

        self._workers.clear()
        for gpu_id in self.gpu_states:
            self.gpu_states[gpu_id].worker_count = 0

        # Clean up VLM log handler
        if self._vlm_log_handler:
            self._vlm_log_handler.close()
            if self._vlm_log:
                self._vlm_log.removeHandler(self._vlm_log_handler)

        logger.info("VLM pool shutdown")

    def flush_pending(self) -> int:
        """Clear all pending tasks and results. Returns count of cleared items.

        Call this between requests to ensure clean state.
        """
        with self._lock:
            count = len(self._pending) + len(self._results)
            # Signal all pending events so any waiting threads unblock
            for event in self._pending.values():
                event.set()
            self._pending.clear()
            self._results.clear()
            self._task_info.clear()
        if count > 0:
            logger.info(f"VLM pool flushed {count} pending/completed tasks")
        return count

    def restart(self, timeout: float = 5.0):
        """Restart all workers. Guarantees clean state between requests."""
        logger.info("Restarting VLM pool workers...")
        self.shutdown(wait=True, timeout=timeout)
        self._shutdown = False
        self._workers.clear()
        self.start()
        logger.info("VLM pool workers restarted")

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
