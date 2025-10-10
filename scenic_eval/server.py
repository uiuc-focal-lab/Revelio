import json
import logging
import multiprocessing
import os
import pathlib
import queue
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .carla_manager import fetch_carla_logs
from .scenic_worker import run_scenic_worker
from .utils import evaluate_response, timestamp_str

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("scenic_eval_service")

app = FastAPI(title="Scenic→CARLA Eval Service", version="0.3.0")

_SCENIC_CTX = multiprocessing.get_context("spawn")

_VLM_SERVICE_URL = os.environ.get("VLM_SERVICE_URL", "http://127.0.0.1:38201/infer")
_VLM_SERVICE_TIMEOUT = float(os.environ.get("VLM_SERVICE_TIMEOUT", "600"))
logger.info("Expecting VLM service at %s", _VLM_SERVICE_URL)

_SCENIC_IN_QUEUE = None
_SCENIC_OUT_QUEUE = None
_SCENIC_PROCESS = None


@app.on_event("startup")
def startup_event():
    global _SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE, _SCENIC_PROCESS

    _SCENIC_IN_QUEUE = _SCENIC_CTX.Queue()
    _SCENIC_OUT_QUEUE = _SCENIC_CTX.Queue()
    _SCENIC_PROCESS = _SCENIC_CTX.Process(
        target=run_scenic_worker,
        args=(_SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE),
        daemon=True,
    )
    _SCENIC_PROCESS.start()


@app.on_event("shutdown")
def shutdown_event():
    if _SCENIC_IN_QUEUE is not None:
        _SCENIC_IN_QUEUE.put({"cmd": "shutdown"})
    if _SCENIC_PROCESS is not None:
        _SCENIC_PROCESS.join(timeout=5)


class RunRequest(BaseModel):
    scenic_path: str
    use_frame_num: int = Field(1, ge=1)
    prompt: str
    expected_answer: str
    evaluation_method: str = Field(
        "answer-in-response",
        description="Evaluation heuristic for comparing model output",
    )
    evaluation_options: Optional[List[str]] = Field(
        None,
        description="Optional list of answer choices when using MCQ prompts",
    )
    llm_name: str = Field(
        ..., description="Hugging Face repo id, e.g. hf:google/gemma-3-27b-it"
    )
    num_examples: int = 5
    scenic_time_seconds: int = 20
    seeds: Optional[List[int]] = None

    carla_image: str = "carlasim/carla:0.9.12"
    carla_rpc_port: int = 2000
    carla_name: str = "carla-sim"
    carla_gpu_device: int = Field(0, description="CUDA device index for CARLA")

    vlm_cuda_device: int = Field(0, description="CUDA device index for the VLM")

    output_root: str = "runs"
    inter_attempt_delay: float = 0.5
    frame_wait_timeout: float = 30.0


class RunResult(BaseModel):
    accuracy: Optional[float]
    correct: int
    total: int
    seeds: List[int]
    kept_frames: List[str]
    model_used: str
    details: List[Dict[str, Any]]


def _call_vlm_inference(
    llm_name: str,
    prompt: str,
    frame_path: str,
    *,
    cuda_device: int,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    payload = {
        "llm_name": llm_name,
        "prompt": prompt,
        "image_path": frame_path,
        "vlm_cuda_device": cuda_device,
        "max_new_tokens": max_new_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        _VLM_SERVICE_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=_VLM_SERVICE_TIMEOUT) as resp:
            body = resp.read().decode("utf-8") or "{}"
    except urllib_error.HTTPError as exc:
        message = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(500, f"VLM service HTTP {exc.code}: {message}") from exc
    except urllib_error.URLError as exc:
        raise HTTPException(500, f"VLM service unreachable: {exc.reason}") from exc
    except Exception as exc:  # pragma: no cover - safety net
        raise HTTPException(500, f"VLM service error: {exc}") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise HTTPException(500, f"VLM service returned invalid JSON: {exc}") from exc

    text = parsed.get("text")
    if not isinstance(text, str):
        raise HTTPException(500, "VLM service response missing text field")
    return parsed


def _run_impl(req: RunRequest) -> RunResult:
    scenic_path = pathlib.Path(req.scenic_path)
    if not scenic_path.exists():
        raise HTTPException(400, f"scenic file not found: {scenic_path}")

    logger.info(
        "Starting run: scenic=%s num_examples=%d carla_gpu=%d vlm_gpu=%d",
        scenic_path,
        req.num_examples,
        req.carla_gpu_device,
        req.vlm_cuda_device,
    )

    run_id = f"{scenic_path.stem}_{timestamp_str()}"
    out_root = pathlib.Path(req.output_root) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    scenario_path = out_root / "scenario.scenic"
    shutil.copy2(scenic_path, scenario_path)

    config: Dict[str, Any] = {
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
        "carla_gpu_device": req.carla_gpu_device,
        "carla_rpc_port": req.carla_rpc_port,
    }

    if None in (_SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE):
        raise HTTPException(500, "Worker queues not initialized")

    task_id = str(uuid.uuid4())
    _SCENIC_IN_QUEUE.put({"cmd": "run", "task_id": task_id, "config": config})

    vlm_log_path = out_root / "vlm.log"
    if vlm_log_path.exists():
        vlm_log_path.unlink()
    vlm_log_path.touch()

    kept_paths: List[str] = []
    success_seeds: List[int] = []
    success_entries: List[Dict[str, Any]] = []
    failure_entries: List[Dict[str, Any]] = []
    non_formable_records: List[Dict[str, Any]] = []
    correct = 0
    scenic_done = False
    model_used_value = req.llm_name

    finished = False
    while not finished:
        try:
            event = _SCENIC_OUT_QUEUE.get(timeout=0.1)
        except queue.Empty:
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
                vlm_result = _call_vlm_inference(
                    req.llm_name,
                    req.prompt,
                    frame_path,
                    cuda_device=req.vlm_cuda_device,
                )
            except HTTPException as exc:
                array_path = event.get("array_path")
                if array_path:
                    try:
                        arr = np.load(array_path)
                        Path(array_path + ".txt").write_text(str(arr.tolist()))
                    except Exception as arr_exc:
                        logger.warning(
                            "Failed to dump array for debugging: %s", arr_exc
                        )
                with vlm_log_path.open("a") as vlog:
                    vlog.write(
                        f"ERROR seed={event.get('seed')} attempt={event.get('attempt')}\n"
                    )
                    vlog.write(f"Prompt: {req.prompt}\n")
                    detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
                    vlog.write(f"Error: {detail}\n\n")
                raise

            response_text = vlm_result.get("text", "")
            contains = evaluate_response(
                response_text,
                req.expected_answer,
                method=req.evaluation_method,
                options=req.evaluation_options,
            )
            correct += int(contains)
            kept_paths.append(frame_path)
            success_seeds.append(event.get("seed"))
            model_used_value = vlm_result.get("model_used", model_used_value)
            success_entries.append(
                {
                    "seed": event.get("seed"),
                    "status": "ok"
                    if event.get("scenic_ok", True)
                    else "scenic_timeout",
                    "scenic_ok": event.get("scenic_ok", True),
                    "kept_frame": frame_path,
                    "model": vlm_result.get("model_used"),
                    "device": vlm_result.get("device"),
                    "response_contains_expected": contains,
                    "raw_response": response_text,
                    "evaluation_method": req.evaluation_method,
                    "logs": {
                        "scenic": str(out_root / "scenic.log"),
                        "capture": str(out_root / "capture.log"),
                    },
                    "scenic_stdout": event.get("scenic_stdout", ""),
                    "scenic_stderr": event.get("scenic_stderr", ""),
                    "attempt": event.get("attempt"),
                }
            )
            with vlm_log_path.open("a") as vlog:
                vlog.write(
                    f"OK seed={event.get('seed')} attempt={event.get('attempt')}\n"
                )
                vlog.write(f"Prompt: {req.prompt}\n")
                vlog.write(f"Response: {response_text}\n")
                vlog.write(
                    f"Evaluation method: {req.evaluation_method} -> {contains}\n\n"
                )

        elif etype == "attempt":
            record = {
                "seed": event.get("seed"),
                "status": event.get("status", "no_frame"),
                "scenic_ok": event.get("scenic_ok", False),
                "kept_frame": None,
                "model": None,
                "device": None,
                "response_contains_expected": False,
                "raw_response": "",
                "evaluation_method": req.evaluation_method,
                "logs": {
                    "scenic": str(out_root / "scenic.log"),
                    "capture": str(out_root / "capture.log"),
                },
                "scenic_stdout": event.get("scenic_stdout", ""),
                "scenic_stderr": event.get("scenic_stderr", ""),
                "attempt": event.get("attempt"),
            }
            failure_entries.append(record)
            if record["status"] == "no_frame":
                non_formable_records.append(record)
        elif etype == "error":
            raise HTTPException(500, event.get("message", "scenic worker error"))
        elif etype == "done":
            scenic_done = True

        if scenic_done and len(success_entries) >= req.num_examples:
            finished = True

    total = len(success_entries)
    acc = correct / total if total else 0.0
    results = success_entries + failure_entries

    if total == 0 and success_entries == [] and non_formable_records:
        acc = None

        failure_dir = out_root / "non_formable"
        failure_dir.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(scenario_path, failure_dir / "scenario.scenic")
        except Exception:
            pass
        for idx, rec in enumerate(non_formable_records, start=1):
            (failure_dir / f"attempt_{idx:02d}_seed_{rec['seed']}.stdout").write_text(
                rec.get("scenic_stdout", "")
            )
            (failure_dir / f"attempt_{idx:02d}_seed_{rec['seed']}.stderr").write_text(
                rec.get("scenic_stderr", "")
            )

    try:
        carla_log_text = fetch_carla_logs(req.carla_name, tail=400)
        (out_root / "carla.log").write_text(carla_log_text)
    except Exception as log_exc:
        logger.warning("Failed to fetch CARLA logs: %s", log_exc)

    logger.info(
        "Run complete: scenic=%s accuracy=%.3f correct=%d/%d",
        scenic_path,
        acc,
        correct,
        total,
    )
    return RunResult(
        accuracy=acc,
        correct=correct,
        total=total,
        seeds=success_seeds,
        kept_frames=kept_paths,
        model_used=model_used_value,
        details=results,
    )


@app.post("/run_scenic_eval", response_model=RunResult)
def run_scenic_eval(req: RunRequest):
    try:
        return _run_impl(req)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error in run_scenic_eval")
        raise HTTPException(500, f"unexpected server error: {exc}") from exc
