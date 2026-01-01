"""
Scenic Evaluation Server with GPU Pool Management.

Supports two evaluation modes:
- scenic: CARLA simulation → VLM
- tabletop: Text → Image generation → VLM

GPU pools are initialized at startup based on environment variables:
- VLM_DEVICES: Comma-separated GPU IDs for VLM (default: "0")
- IMAGE_GEN_DEVICES: Comma-separated GPU IDs for image gen (default: "0")

Example:
    VLM_DEVICES=0,1 IMAGE_GEN_DEVICES=2,3 uvicorn scenic_eval.server:app --port 8000
"""

import logging
import multiprocessing
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .scenic_worker import run_scenic_worker
from .server_config import ServerStartupConfig, ConfigurationError
from .vlm_pool import VLMWorkerPool
from .image_gen_pool import ImageGenWorkerPool

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("scenic_eval_service")

app = FastAPI(title="Scenic Eval Service", version="0.5.0")

# Global state
_CONFIG: Optional[ServerStartupConfig] = None
_VLM_POOL: Optional[VLMWorkerPool] = None
_IMAGE_GEN_POOL: Optional[ImageGenWorkerPool] = None
_SCENIC_CTX = multiprocessing.get_context("spawn")
_SCENIC_IN_QUEUE = None
_SCENIC_OUT_QUEUE = None
_SCENIC_PROCESS = None


def get_vlm_pool() -> VLMWorkerPool:
    if _VLM_POOL is None:
        raise HTTPException(500, "VLM pool not initialized")
    return _VLM_POOL


def get_image_gen_pool() -> ImageGenWorkerPool:
    if _IMAGE_GEN_POOL is None:
        raise HTTPException(500, "Image gen pool not initialized")
    return _IMAGE_GEN_POOL


@app.on_event("startup")
def startup_event():
    global _CONFIG, _VLM_POOL, _IMAGE_GEN_POOL
    global _SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE, _SCENIC_PROCESS

    # Load config from environment
    _CONFIG = ServerStartupConfig.from_env()

    # Validate configuration (no GPU overlap)
    try:
        _CONFIG.validate()
    except ConfigurationError as e:
        logger.error(f"Configuration error: {e}")
        raise RuntimeError(f"Server startup failed: {e}")

    logger.info(
        f"Starting server with VLM devices={_CONFIG.vlm_devices}, "
        f"Image-gen devices={_CONFIG.image_gen_devices}"
    )

    # Initialize VLM pool
    _VLM_POOL = VLMWorkerPool(
        num_workers=_CONFIG.total_vlm_workers,
        available_gpus=_CONFIG.vlm_devices,
    )
    _VLM_POOL.start()
    logger.info(f"VLM pool started: {_CONFIG.total_vlm_workers} workers")

    # Initialize image gen pool
    _IMAGE_GEN_POOL = ImageGenWorkerPool(
        num_workers=_CONFIG.total_image_gen_workers,
        available_gpus=_CONFIG.image_gen_devices,
    )
    _IMAGE_GEN_POOL.start()
    logger.info(f"Image gen pool started: {_CONFIG.total_image_gen_workers} workers")

    # Initialize scenic worker for CARLA mode
    _SCENIC_IN_QUEUE = _SCENIC_CTX.Queue()
    _SCENIC_OUT_QUEUE = _SCENIC_CTX.Queue()
    _SCENIC_PROCESS = _SCENIC_CTX.Process(
        target=run_scenic_worker,
        args=(_SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE),
        daemon=True,
    )
    _SCENIC_PROCESS.start()
    logger.info("Scenic worker started")


@app.on_event("shutdown")
def shutdown_event():
    global _VLM_POOL, _IMAGE_GEN_POOL

    if _VLM_POOL is not None:
        _VLM_POOL.shutdown()
        _VLM_POOL = None

    if _IMAGE_GEN_POOL is not None:
        _IMAGE_GEN_POOL.shutdown()
        _IMAGE_GEN_POOL = None

    if _SCENIC_IN_QUEUE is not None:
        _SCENIC_IN_QUEUE.put({"cmd": "shutdown"})
    if _SCENIC_PROCESS is not None:
        _SCENIC_PROCESS.join(timeout=5)

    logger.info("Server shutdown complete")


# Request / Response Models

class RunRequest(BaseModel):
    """Evaluation request."""
    # Mode selection
    eval_mode: Literal["scenic", "tabletop"] = Field(
        "scenic",
        description="'scenic' uses CARLA, 'tabletop' uses text→image."
    )

    # Common fields
    prompt: str
    expected_answer: str
    llm_name: str
    n_samples: Optional[int] = Field(None, description="Number of stochastic samples")
    num_examples: int = 5  # Legacy, use n_samples

    @property
    def effective_n_samples(self) -> int:
        return self.n_samples if self.n_samples is not None else self.num_examples

    # VLM parameters
    quantization: str = Field("fp16", description="'fp16', 'int8', or 'int4'")
    temperature: float = Field(0.7, description="Sampling temperature")
    top_k: int = Field(50, description="Top-k sampling")
    max_new_tokens: int = Field(128, description="Max tokens to generate")

    # Evaluation
    evaluation_method: str = Field("answer-in-response")
    evaluation_options: Optional[List[str]] = None
    concept_statements: Optional[List[Dict[str, Any]]] = Field(
        None, description="Concept pos/neg statements for understanding eval"
    )

    # Output
    output_root: str = "runs"

    # Tabletop mode
    scene_description: Optional[str] = Field(None, description="Text scene description")
    image_generator: str = Field("placeholder", description="Image generator type")
    image_generator_model: Optional[str] = Field(None, description="Model ID override")

    # Scenic/CARLA mode
    scenic_path: Optional[str] = Field(None, description="Path to .scenic file")
    use_frame_num: int = Field(1, ge=1)
    scenic_time_seconds: int = 20
    seeds: Optional[List[int]] = None
    carla_image: str = "carlasim/carla:0.9.12"
    carla_rpc_port: int = 2000
    carla_name: str = "carla-sim"
    inter_attempt_delay: float = 0.5
    frame_wait_timeout: float = 30.0

    # Deprecated - server manages devices now
    vlm_cuda_device: int = Field(0, description="Deprecated: server manages GPU assignment")
    carla_gpu_device: int = Field(0, description="Deprecated: server manages GPU assignment")
    image_generator_device: int = Field(0, description="Deprecated: server manages GPU assignment")


class ConceptScoreResult(BaseModel):
    concept_id: str
    pos_correct: int
    pos_total: int
    neg_correct: int
    neg_total: int
    score: float


class SampleDetail(BaseModel):
    seed: int
    correct: bool
    model_response: str
    parse_error: bool = False
    frame_path: Optional[str] = None


class RunResult(BaseModel):
    accuracy: Optional[float]
    mean_failure: float = Field(0.0)
    variance: float = Field(0.0)
    correct: int
    total: int
    seeds: List[int]
    kept_frames: List[str]
    model_used: str
    details: List[Dict[str, Any]]
    sample_details: List[SampleDetail] = Field(default_factory=list)
    concept_scores: List[ConceptScoreResult] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    vlm_pool: Dict[str, Any]
    image_gen_pool: Dict[str, Any]
    config: Dict[str, Any]


@app.get("/health", response_model=HealthResponse)
def health():
    """Health check with pool status."""
    return HealthResponse(
        status="ok",
        vlm_pool={
            "workers": _VLM_POOL.num_workers if _VLM_POOL else 0,
            "devices": _CONFIG.vlm_devices if _CONFIG else [],
            "gpu_usage": _VLM_POOL.get_gpu_usage() if _VLM_POOL else {},
        },
        image_gen_pool={
            "workers": _IMAGE_GEN_POOL.num_workers if _IMAGE_GEN_POOL else 0,
            "devices": _CONFIG.image_gen_devices if _CONFIG else [],
        },
        config={
            "vlm_devices": _CONFIG.vlm_devices if _CONFIG else [],
            "image_gen_devices": _CONFIG.image_gen_devices if _CONFIG else [],
        },
    )


@app.post("/run_scenic_eval", response_model=RunResult)
def run_scenic_eval(req: RunRequest):
    """Run evaluation using the appropriate backend."""
    from .evaluation_backend import get_backend_for_request

    try:
        logger.info(f"Request: eval_mode={req.eval_mode}, n_samples={req.effective_n_samples}")

        backend = get_backend_for_request(
            req,
            vlm_pool=get_vlm_pool(),
            image_gen_pool=get_image_gen_pool(),
        )
        return backend.run(req)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error")
        raise HTTPException(500, f"Server error: {exc}") from exc


# CLI entry point for running with pools
def main():
    import argparse
    import uvicorn
    from .server_config import create_parser

    parser = create_parser()
    args = parser.parse_args()

    # Set environment variables from args (uvicorn will use these)
    os.environ["VLM_DEVICES"] = args.vlm_devices
    os.environ["IMAGE_GEN_DEVICES"] = args.image_gen_devices
    os.environ["VLM_WORKERS_PER_DEVICE"] = str(args.vlm_workers_per_device)
    os.environ["IMAGE_GEN_WORKERS_PER_DEVICE"] = str(args.image_gen_workers_per_device)
    if args.default_vlm_model:
        os.environ["DEFAULT_VLM_MODEL"] = args.default_vlm_model
    os.environ["DEFAULT_IMAGE_GENERATOR"] = args.default_image_generator

    uvicorn.run(
        "scenic_eval.server:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
