"""Client helpers for invoking the Scenic → CARLA or Tabletop eval FastAPI service."""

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

    # <<< ADDED FOR TABLETOP >>>
    eval_mode: str = "scenic"  # either "scenic" or "tabletop"
    scene_description: Optional[str] = None
    image_generator: str = "placeholder"  # "dalle3", "stable-diffusion", "flux", "placeholder"
    image_generator_device: int = 0  # CUDA device for local generators
    image_generator_model: Optional[str] = None  # Optional model ID override
    # <<< END ADDITION >>>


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
        raise ValueError("Evaluation requires a prompt and expected_answer")

    payload: Dict[str, Any] = {}

    # ---------------------------------------------------------
    # <<< ADDED FOR TABLETOP MODE >>>
    # We branch the payload shape based on eval_mode.
    # Tabletop mode *does not* require scenic_path or any CARLA fields.
    # ---------------------------------------------------------
    if config.eval_mode == "tabletop":
        if not config.scene_description:
            raise ValueError(f"scene_description is required for tabletop mode. Config has: eval_mode={config.eval_mode}, scene_description={config.scene_description}")
        payload = {
            "eval_mode": "tabletop",
            "scene_description": config.scene_description,
            "prompt": prompt_value,
            "expected_answer": expected_value,
            "evaluation_method": method_value,
            "llm_name": config.llm_name,
            "num_examples": config.num_examples,
            "vlm_cuda_device": config.vlm_cuda_device,
            "output_root": config.output_root,
            "image_generator": config.image_generator,
            "image_generator_device": config.image_generator_device,
        }
        if config.image_generator_model:
            payload["image_generator_model"] = config.image_generator_model
        print(f"[_build_payload] Tabletop payload: scene_description length={len(config.scene_description) if config.scene_description else 0}, image_generator={config.image_generator}")
        # Add any user supplied extra payloads
        if config.extra_payload:
            payload.update(config.extra_payload)
        return payload
    # <<< END ADDITION >>>
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # Scenic mode (existing behavior)
    # ---------------------------------------------------------
    payload = {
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
        # <<< ADDED FOR TABLETOP COMPATIBILITY >>>
        "eval_mode": "scenic",
        "scene_description": None,
        # <<< END ADDITION >>>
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
    """Invoke the Scenic or Tabletop eval service and normalise error handling.

    accuracy = -1 when the request fails.
    """

    payload = _build_payload(
        config,
        scenic_path.resolve(),  # ignored in tabletop mode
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
        print(f"[CLIENT] Calling evaluation service: {config.endpoint}, mode={config.eval_mode}")
        with request.urlopen(req, timeout=config.timeout_seconds) as resp:
            body = resp.read().decode("utf-8") or "{}"
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                print(f"[CLIENT] Invalid JSON response: {body[:200]}")
                return ScenicEvalResult(
                    -1.0, {"error": "invalid_json", "body": body}
                )

            acc = parsed.get("accuracy")
            print(f"[CLIENT] Service response: accuracy={acc}, total={parsed.get('total', 'N/A')}, details keys={list(parsed.keys())}")
            if isinstance(acc, (int, float)):
                return ScenicEvalResult(float(acc), parsed)
            if acc is None:
                return ScenicEvalResult(None, parsed)

            return ScenicEvalResult(
                -1.0, {"error": "unexpected_accuracy", "payload": parsed}
            )

    except error.HTTPError as exc:
        message = exc.read().decode("utf-8", errors="replace")
        print(f"[CLIENT] HTTP Error {exc.code}: {message[:200]}")
        return ScenicEvalResult(
            -1.0, {"error": "http_error", "status": exc.code, "body": message}
        )
    except error.URLError as exc:
        print(f"[CLIENT] URL Error: {exc.reason}")
        return ScenicEvalResult(
            -1.0, {"error": "url_error", "reason": str(exc.reason)}
        )
    except Exception as exc:  # catch-all
        print(f"[CLIENT] Exception: {exc}")
        import traceback
        traceback.print_exc()
        return ScenicEvalResult(
            -1.0, {"error": "exception", "message": str(exc)}
        )
