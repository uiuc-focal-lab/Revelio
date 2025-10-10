"""Client helpers for invoking the Scenic → CARLA eval FastAPI service."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error, request


@dataclass
class ScenicEvalConfig:
    """Configuration for calling the Scenic evaluation service.

    Attributes mirror the FastAPI request body. Optional overrides can be
    provided via ``extra_payload`` to future-proof against API additions.
    """

    endpoint: str  # e.g. "http://localhost:18123/run_scenic_eval"
    llm_name: str
    num_examples: int = 5
    use_frame_num: int = 1
    scenic_time_seconds: int = 20
    carla_image: str = "carlasim/carla:0.9.12"
    carla_rpc_port: int = 2000
    carla_name: str = "carla-sim"
    carla_gpu_device: int = 0
    vlm_cuda_device: int = 0
    output_root: str = "runs"
    seeds: Optional[List[int]] = None
    extra_payload: Dict[str, Any] = field(default_factory=dict)
    timeout_seconds: int = 600
    default_prompt: Optional[str] = None
    default_expected_answer: Optional[str] = None
    default_evaluation_method: str = "answer-in-response"


@dataclass
class ScenicEvalResult:
    accuracy: Optional[float]
    details: Dict[str, Any] = field(default_factory=dict)


def _build_payload(
    config: ScenicEvalConfig,
    scenic_path: Path,
    prompt: Optional[str],
    expected_answer: Optional[str],
    evaluation_method: Optional[str],
) -> Dict[str, Any]:
    prompt_value = prompt if prompt is not None else config.default_prompt
    expected_value = (
        expected_answer
        if expected_answer is not None
        else config.default_expected_answer
    )
    method_value = (
        evaluation_method
        if evaluation_method is not None
        else config.default_evaluation_method
    )
    if not prompt_value or not expected_value:
        raise ValueError("Scenic evaluation requires a prompt and expected_answer")
    payload: Dict[str, Any] = {
        "scenic_path": str(scenic_path),
        "use_frame_num": config.use_frame_num,
        "prompt": prompt_value,
        "expected_answer": expected_value,
        "evaluation_method": method_value,
        "llm_name": config.llm_name,
        "num_examples": config.num_examples,
        "scenic_time_seconds": config.scenic_time_seconds,
        "carla_image": config.carla_image,
        "carla_rpc_port": config.carla_rpc_port,
        "carla_name": config.carla_name,
        "carla_gpu_device": config.carla_gpu_device,
        "vlm_cuda_device": config.vlm_cuda_device,
        "output_root": config.output_root,
    }
    if config.seeds is not None:
        payload["seeds"] = config.seeds
    if config.extra_payload:
        payload.update(config.extra_payload)
    return payload


def call_scenic_eval(
    config: ScenicEvalConfig,
    scenic_path: Path,
    *,
    prompt: Optional[str] = None,
    expected_answer: Optional[str] = None,
    evaluation_method: Optional[str] = None,
) -> ScenicEvalResult:
    """Invoke the Scenic eval service and normalise error handling.

    ``accuracy`` is ``-1`` when the request fails or returns a non-success
    response; ``details`` always contains the raw JSON or error metadata.
    """

    payload = _build_payload(
        config,
        scenic_path.resolve(),
        prompt,
        expected_answer,
        evaluation_method,
    )
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        config.endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=config.timeout_seconds) as resp:
            body = resp.read().decode("utf-8") or "{}"
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                return ScenicEvalResult(-1.0, {"error": "invalid_json", "body": body})
            acc = parsed.get("accuracy")
            if isinstance(acc, (int, float)):
                return ScenicEvalResult(float(acc), parsed)
            if acc is None:
                return ScenicEvalResult(None, parsed)
            return ScenicEvalResult(
                -1.0, {"error": "unexpected_accuracy", "payload": parsed}
            )
    except error.HTTPError as exc:
        message = exc.read().decode("utf-8", errors="replace")
        return ScenicEvalResult(
            -1.0, {"error": "http_error", "status": exc.code, "body": message}
        )
    except error.URLError as exc:
        return ScenicEvalResult(-1.0, {"error": "url_error", "reason": str(exc.reason)})
    except Exception as exc:  # pragma: no cover - catch-all for robustness
        return ScenicEvalResult(-1.0, {"error": "exception", "message": str(exc)})
