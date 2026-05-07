from __future__ import annotations

import logging
import os
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

from .capture_ego import capture_frames_for_ego
from .carla_manager import restart_carla
from .scenic_runner import start_scenic_process, stop_scenic_process
from .utils import clean_keep_frame

logger = logging.getLogger("scenic_worker")


def _wait_for_frame(
    frames_dir: Path, target_index: int, timeout: float, scenic_proc
) -> Path | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        frames = sorted(frames_dir.glob("ego_*.png"))
        if len(frames) >= target_index:
            return frames[target_index - 1]
        if scenic_proc.poll() is not None:
            frames = sorted(frames_dir.glob("ego_*.png"))
            if len(frames) >= target_index:
                return frames[target_index - 1]
            break
        time.sleep(0.05)
    return None


_PNG_IEND = b'\x00\x00\x00\x00IEND\xae\x42\x60\x82'  # 12-byte PNG end marker


def _wait_for_complete(path: Path, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists() and path.stat().st_size > 12:
            with open(path, 'rb') as f:
                f.seek(-12, 2)
                if f.read(12) == _PNG_IEND:
                    return True
        time.sleep(0.1)
    return False


def run_scenic_worker(in_queue, out_queue):
    while True:
        message: Dict[str, Any] = in_queue.get()
        cmd = message.get("cmd")
        if cmd == "shutdown":
            break
        if cmd == "flush":
            # Acknowledge that worker is idle and ready for new task
            # This is used for synchronization before starting a new request
            out_queue.put({"type": "flush_ack", "task_id": message.get("task_id", "flush")})
            continue
        if cmd != "run":
            continue

        task_id = message["task_id"]
        cfg = message["config"]
        try:
            _execute_task(task_id, cfg, out_queue)
        except Exception as exc:
            logger.exception("Scenic worker task failed")
            out_queue.put(
                {
                    "task_id": task_id,
                    "type": "error",
                    "message": str(exc),
                }
            )


def _log_to_file(log_path: Path, message: str, level: str = "INFO") -> None:
    """Log message to both file and logger."""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] [{level}] {message}\n"
    with log_path.open("a") as f:
        f.write(log_line)
    if level == "ERROR":
        logger.error(message)
    elif level == "WARNING":
        logger.warning(message)
    else:
        logger.info(message)


def _ensure_scenic_installed(log_path: Path) -> bool:
    """
    Ensure Scenic is importable in the configured runtime env.
    If missing, run editable install and verify.
    """
    scenic_python = os.getenv(
        "SCENIC_RUNTIME_PYTHON",
        "carla_scenic_isolated/bin/python",
    )
    _DEFAULT_SCENIC_REPO = str(Path(__file__).resolve().parent.parent / "Scenic")
    scenic_repo = os.getenv("SCENIC_REPO_PATH", _DEFAULT_SCENIC_REPO)
    check_cmd = [scenic_python, "-c", "import scenic"]
    check = subprocess.run(check_cmd, capture_output=True, text=True)
    if check.returncode == 0:
        return True

    _log_to_file(
        log_path,
        "[SCENIC] scenic import failed; attempting automatic reinstall.",
        "WARNING",
    )
    install_cmd = [scenic_python, "-m", "pip", "install", "-e", scenic_repo]
    install = subprocess.run(install_cmd, capture_output=True, text=True)
    if install.returncode != 0:
        _log_to_file(
            log_path,
            f"[SCENIC] auto-reinstall failed.\n"
            f"cmd: {' '.join(install_cmd)}\n"
            f"stdout:\n{install.stdout}\n"
            f"stderr:\n{install.stderr}",
            "ERROR",
        )
        return False

    recheck = subprocess.run(check_cmd, capture_output=True, text=True)
    if recheck.returncode != 0:
        _log_to_file(
            log_path,
            "[SCENIC] auto-reinstall ran but import still fails.\n"
            f"stdout:\n{recheck.stdout}\n"
            f"stderr:\n{recheck.stderr}",
            "ERROR",
        )
        return False

    _log_to_file(log_path, "[SCENIC] auto-reinstall succeeded.", "INFO")
    return True


def _execute_task(task_id: str, cfg: Dict[str, Any], out_queue) -> None:
    scenic_path = Path(cfg["scenic_path"])
    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    num_examples = int(cfg["num_examples"])
    use_frame_num = int(cfg["use_frame_num"])
    scenic_time_seconds = float(cfg["scenic_time_seconds"])
    inter_attempt_delay = float(cfg.get("inter_attempt_delay", 0.5))
    frame_wait_timeout = float(cfg.get("frame_wait_timeout", 30.0))
    provided_seeds = list(cfg.get("seeds", []))
    carla_image = cfg["carla_image"]
    carla_name = cfg["carla_name"]
    carla_gpu_device = int(cfg["carla_gpu_device"])
    carla_rpc_port = int(cfg["carla_rpc_port"])
    output_root = run_dir

    capture_log_path = run_dir / "capture.log"
    scenic_log_path = run_dir / "scenic.log"

    for path in (capture_log_path, scenic_log_path):
        if path.exists():
            path.unlink()

    success_count = 0
    attempts = 0
    max_attempts = max(num_examples * 3, num_examples + 2)
    carla_restarts = 0
    max_carla_restarts = 3  # Max total CARLA restarts per request

    # Start CARLA once at the beginning
    carla_start_time = time.time()
    _log_to_file(scenic_log_path, f"[CARLA] Starting CARLA (restart 1/{max_carla_restarts})")
    restart_carla(
        name=carla_name,
        image=carla_image,
        rpc_port=carla_rpc_port,
        gpu_device=carla_gpu_device,
    )
    carla_restarts = 1
    _log_to_file(scenic_log_path, f"[CARLA] Started in {time.time() - carla_start_time:.1f}s")

    while success_count < num_examples and attempts < max_attempts:
        frame_start_time = time.time()
        if attempts < len(provided_seeds):
            seed = provided_seeds[attempts]
        else:
            seed = random.randrange(1_000_000)
        attempts += 1

        attempt_frames = run_dir / f"tmp_frames_attempt_{attempts:02d}"
        if attempt_frames.exists():
            shutil.rmtree(attempt_frames)
        attempt_frames.mkdir(parents=True, exist_ok=True)

        with capture_log_path.open("a") as cap_hdr:
            cap_hdr.write(f"\n=== Attempt {attempts} seed {seed} ===\n")
        with scenic_log_path.open("a") as scen_hdr:
            scen_hdr.write(f"\n=== Attempt {attempts} seed {seed} ===\n")

        max_frames = max(use_frame_num, 3)
        cap_proc, cap_log_fh = capture_frames_for_ego(
            rpc_port=carla_rpc_port,
            out_dir=str(attempt_frames),
            num_frames=max_frames,
            log_path=str(capture_log_path),
        )

        scenic_proc = start_scenic_process(
            str(scenic_path), scenic_time_seconds, seed, rpc_port=carla_rpc_port
        )

        kept = _wait_for_frame(
            attempt_frames, use_frame_num, frame_wait_timeout, scenic_proc
        )
        scenic_stdout, scenic_stderr = stop_scenic_process(scenic_proc)
        scenic_ok_flag = (scenic_proc.returncode == 0) or (kept is not None)

        with scenic_log_path.open("a") as logf:
            logf.write(
                "[STDOUT]\n" + scenic_stdout + "\n[STDERR]\n" + scenic_stderr + "\n"
            )
        # Wait for PNG to be fully written before killing capture subprocess
        if kept is not None and kept.exists():
            if not _wait_for_complete(kept, timeout=15.0):
                _log_to_file(scenic_log_path, f"[CARLA] PNG incomplete after timeout: {kept.name}", "WARNING")
                kept = None  # Treat as no frame

        if cap_proc.poll() is None:
            try:
                cap_proc.terminate()
                cap_proc.wait(timeout=2)
            except Exception:
                cap_proc.kill()
        if cap_log_fh:
            cap_log_fh.close()

        if kept is None:
            if "No module named 'scenic'" in (scenic_stderr or ""):
                if _ensure_scenic_installed(scenic_log_path):
                    _log_to_file(
                        scenic_log_path,
                        "[SCENIC] recovered missing Scenic dependency; retrying attempt.",
                        "WARNING",
                    )
                    time.sleep(inter_attempt_delay)
                    continue
            frame_time = time.time() - frame_start_time
            _log_to_file(scenic_log_path, f"[CARLA] Attempt {attempts} FAILED (no frame) in {frame_time:.1f}s, seed {seed}", "WARNING")
            out_queue.put(
                {
                    "task_id": task_id,
                    "type": "attempt",
                    "status": "no_frame",
                    "seed": seed,
                    "attempt": attempts,
                    "scenic_ok": scenic_ok_flag,
                    "scenic_stdout": scenic_stdout,
                    "scenic_stderr": scenic_stderr,
                }
            )
            # Restart CARLA on failure (if we haven't hit max restarts)
            if carla_restarts < max_carla_restarts:
                carla_restarts += 1
                _log_to_file(scenic_log_path, f"[CARLA] Restarting CARLA ({carla_restarts}/{max_carla_restarts})", "WARNING")
                carla_start_time = time.time()
                restart_carla(
                    name=carla_name,
                    image=carla_image,
                    rpc_port=carla_rpc_port,
                    gpu_device=carla_gpu_device,
                )
                _log_to_file(scenic_log_path, f"[CARLA] Restarted in {time.time() - carla_start_time:.1f}s")
                time.sleep(inter_attempt_delay)
                continue
            else:
                # Max restarts exhausted - give up on this request
                _log_to_file(scenic_log_path, f"[CARLA] Max restarts ({max_carla_restarts}) exhausted, giving up", "ERROR")
                break

        kept_final = clean_keep_frame(attempt_frames, use_frame_num)
        if kept_final is None:
            frame_time = time.time() - frame_start_time
            _log_to_file(scenic_log_path, f"[CARLA] Attempt {attempts} FAILED (clean_keep_frame) in {frame_time:.1f}s, seed {seed}", "WARNING")
            out_queue.put(
                {
                    "task_id": task_id,
                    "type": "attempt",
                    "status": "no_frame",
                    "seed": seed,
                    "attempt": attempts,
                    "scenic_ok": False,
                    "scenic_stdout": scenic_stdout,
                    "scenic_stderr": scenic_stderr,
                }
            )
            if carla_restarts < max_carla_restarts:
                carla_restarts += 1
                _log_to_file(scenic_log_path, f"[CARLA] Restarting CARLA ({carla_restarts}/{max_carla_restarts})", "WARNING")
                carla_start_time = time.time()
                restart_carla(
                    name=carla_name,
                    image=carla_image,
                    rpc_port=carla_rpc_port,
                    gpu_device=carla_gpu_device,
                )
                _log_to_file(scenic_log_path, f"[CARLA] Restarted in {time.time() - carla_start_time:.1f}s")
                time.sleep(inter_attempt_delay)
                continue
            else:
                _log_to_file(scenic_log_path, f"[CARLA] Max restarts ({max_carla_restarts}) exhausted, giving up", "ERROR")
                break

        if not _wait_for_complete(kept_final):
            frame_time = time.time() - frame_start_time
            _log_to_file(scenic_log_path, f"[CARLA] Attempt {attempts} FAILED (wait_for_complete) in {frame_time:.1f}s, seed {seed}", "WARNING")
            out_queue.put(
                {
                    "task_id": task_id,
                    "type": "attempt",
                    "status": "no_frame",
                    "seed": seed,
                    "attempt": attempts,
                    "scenic_ok": False,
                    "scenic_stdout": scenic_stdout,
                    "scenic_stderr": scenic_stderr,
                }
            )
            if carla_restarts < max_carla_restarts:
                carla_restarts += 1
                _log_to_file(scenic_log_path, f"[CARLA] Restarting CARLA ({carla_restarts}/{max_carla_restarts})", "WARNING")
                carla_start_time = time.time()
                restart_carla(
                    name=carla_name,
                    image=carla_image,
                    rpc_port=carla_rpc_port,
                    gpu_device=carla_gpu_device,
                )
                _log_to_file(scenic_log_path, f"[CARLA] Restarted in {time.time() - carla_start_time:.1f}s")
                time.sleep(inter_attempt_delay)
                continue
            else:
                _log_to_file(scenic_log_path, f"[CARLA] Max restarts ({max_carla_restarts}) exhausted, giving up", "ERROR")
                break

        # Success!
        frame_time = time.time() - frame_start_time
        success_count += 1
        _log_to_file(scenic_log_path, f"[CARLA] Sample {success_count}/{num_examples} captured in {frame_time:.1f}s (attempt {attempts}, seed {seed})")
        final_frame = output_root / f"frame_{success_count:02d}_seed_{seed}.png"
        shutil.copy2(kept_final, final_frame)

        out_queue.put(
            {
                "task_id": task_id,
                "type": "frame",
                "seed": seed,
                "attempt": attempts,
                "frame_path": str(final_frame),
                "scenic_ok": scenic_ok_flag,
                "scenic_stdout": scenic_stdout,
                "scenic_stderr": scenic_stderr,
            }
        )

        time.sleep(inter_attempt_delay)

    # Clean up tmp_frames_attempt_XX folders to save storage (regardless of success/failure)
    for tmp_dir in output_root.glob("tmp_frames_attempt_*"):
        try:
            shutil.rmtree(tmp_dir)
        except Exception as e:
            _log_to_file(scenic_log_path, f"[CLEANUP] Failed to remove {tmp_dir}: {e}", "WARNING")

    if success_count < num_examples:
        _log_to_file(scenic_log_path, f"[CARLA] Failed: {success_count}/{num_examples} samples after {attempts} attempts, {carla_restarts} CARLA restarts", "ERROR")
        out_queue.put(
            {
                "task_id": task_id,
                "type": "error",
                "message": (
                    f"Captured frames for {success_count} runs after {attempts} attempts "
                    f"and {carla_restarts} CARLA restarts; required {num_examples}."
                ),
            }
        )
    else:
        _log_to_file(scenic_log_path, f"[CARLA] Success: {success_count}/{num_examples} samples in {attempts} attempts, {carla_restarts} CARLA restart(s)")
        out_queue.put(
            {
                "task_id": task_id,
                "type": "done",
                "frames": success_count,
                "carla_restarts": carla_restarts,
            }
        )
