# ======================================================================
# Scenic → CARLA → VLM Evaluation Service
# Now extended to support TABLETOP mode (text → image → VLM)
# All additions are clearly marked with "### TABLETOP ADDITION"
# ======================================================================

import base64
import json
import logging
import multiprocessing
import os
import pathlib
import queue
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Literal
from urllib import error as urllib_error
from urllib import request as urllib_request

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .carla_manager import fetch_carla_logs
from .scenic_worker import run_scenic_worker
from .utils import evaluate_response, timestamp_str, _call_vlm_inference as _call_vlm_inference_utils
from .evaluation_backend import get_backend_for_request

# Re-export for backward compatibility
_call_vlm_inference = _call_vlm_inference_utils

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("scenic_eval_service")

app = FastAPI(title="Scenic→CARLA Eval Service", version="0.4.0")

_SCENIC_CTX = multiprocessing.get_context("spawn")

_VLM_SERVICE_URL = os.environ.get("VLM_SERVICE_URL", "http://127.0.0.1:38201/infer")
_VLM_SERVICE_TIMEOUT = float(os.environ.get("VLM_SERVICE_TIMEOUT", "600"))

logger.info("Expecting VLM service at %s", _VLM_SERVICE_URL)

_SCENIC_IN_QUEUE = None
_SCENIC_OUT_QUEUE = None
_SCENIC_PROCESS = None


# ----------------------------------------------------------------------
# Worker Process Init
# ----------------------------------------------------------------------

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


# ----------------------------------------------------------------------
# Request / Response Models
# ----------------------------------------------------------------------

class RunRequest(BaseModel):
    scenic_path: Optional[str] = Field(None, description="Path to scenic file (required for scenic mode)")
    use_frame_num: int = Field(1, ge=1)
    prompt: str
    expected_answer: str

    evaluation_method: str = Field(
        "answer-in-response",
        description="Evaluation heuristic used for comparing model output.",
    )
    evaluation_options: Optional[List[str]] = None

    llm_name: str
    num_examples: int = 5
    scenic_time_seconds: int = 20
    seeds: Optional[List[int]] = None

    carla_image: str = "carlasim/carla:0.9.12"
    carla_rpc_port: int = 2000
    carla_name: str = "carla-sim"
    carla_gpu_device: int = 0
    vlm_cuda_device: int = 0

    output_root: str = "runs"
    inter_attempt_delay: float = 0.5
    frame_wait_timeout: float = 30.0

    # ================================================================
    # TABLETOP ADDITION: new API parameters
    # ================================================================
    eval_mode: Literal["scenic", "tabletop"] = Field(
        "scenic",
        description="Backend evaluation mode: 'scenic' uses CARLA, 'tabletop' uses text→image."
    )
    scene_description: Optional[str] = Field(
        None,
        description="Textual scene description when eval_mode='tabletop'."
    )
    image_generator: str = Field(
        "placeholder",
        description="Image generator type: 'dalle3', 'stable-diffusion', 'flux', or 'placeholder'."
    )
    image_generator_device: int = Field(
        0,
        description="CUDA device for local image generators (stable-diffusion, flux)."
    )
    image_generator_model: Optional[str] = Field(
        None,
        description="Model ID override for image generators (e.g., 'runwayml/stable-diffusion-v1-5')."
    )


class RunResult(BaseModel):
    accuracy: Optional[float]
    correct: int
    total: int
    seeds: List[int]
    kept_frames: List[str]
    model_used: str
    details: List[Dict[str, Any]]


# ----------------------------------------------------------------------
# VLM Inference Helper (shared)
# ----------------------------------------------------------------------

def _call_vlm_inference(
    llm_name: str,
    prompt: str,
    frame_path: Optional[str],
    *,
    cuda_device: int,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """
    Calls the VLM worker with an image and prompt.
    Used for BOTH scenic+CARLA mode and tabletop mode.
    """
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
    except Exception as exc:
        raise HTTPException(500, f"VLM service error: {exc}") from exc

    try:
        parsed = json.loads(body)
    except Exception as exc:
        raise HTTPException(500, f"VLM service invalid response JSON: {exc}")

    if not isinstance(parsed.get("text"), str):
        raise HTTPException(500, "Invalid VLM service response: missing 'text'")

    return parsed


# ----------------------------------------------------------------------
# Backend implementations moved to evaluation_backend.py
# Using factory pattern - NO IF STATEMENTS!
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Main Entry: Route Dispatch
# ----------------------------------------------------------------------

@app.post("/run_scenic_eval", response_model=RunResult)
def run_scenic_eval(req: RunRequest):
    """
    Dispatches request using factory pattern - NO IF STATEMENTS!
    Backends handle their own mode checking via can_handle().
    """
    try:
        logger.info(f"Received evaluation request: eval_mode={req.eval_mode}, scene_description length={len(req.scene_description) if req.scene_description else 0}")
        print(f"[SERVER] Received request: eval_mode={req.eval_mode}, image_generator={req.image_generator if hasattr(req, 'image_generator') else 'N/A'}")
        # Factory pattern - polymorphism handles mode selection
        backend = get_backend_for_request(req)
        print(f"[SERVER] Selected backend: {type(backend).__name__}")
        return backend.run(req)

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Unhandled error in run_scenic_eval")
        raise HTTPException(500, f"unexpected server error: {exc}") from exc
