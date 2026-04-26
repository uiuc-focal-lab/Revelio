"""
Scenic Evaluation Server.

Supports two evaluation modes:
- scenic: CARLA simulation → VLM
- image_gen: Text → Image generation → VLM (for indoor safety, etc.)

Each request creates its own workers for complete isolation.
Configuration is loaded from environment variables at startup.

Example:
    VLM_DEVICES=0,1 IMAGE_GEN_DEVICES=2,3 uvicorn scenic_eval.server:app --port 8000
"""

import logging
import os
from typing import Any, Dict, List, Optional, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .server_config import ServerStartupConfig, ConfigurationError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("scenic_eval_service")

app = FastAPI(title="Scenic Eval Service", version="0.6.0")

# Global config only - no global workers
_CONFIG: Optional[ServerStartupConfig] = None

# GPU memory holders (to prevent other users from hijacking GPUs)
_GPU_HOLDERS: List[Any] = []


def _hold_gpu_memory(gpu_ids: List[int], gb_per_gpu: int = 10) -> List[Any]:
    """Reserve GPU memory to prevent other users from taking GPUs.

    Creates large tensors on specified GPUs that persist for the server lifetime.
    This is useful on shared clusters where GPUs can be hijacked between requests.

    Args:
        gpu_ids: GPU device IDs to hold
        gb_per_gpu: GB of memory to reserve per GPU (default 10)

    Returns:
        List of tensor holders (keep references to prevent garbage collection)
    """
    try:
        import torch
    except ImportError:
        logger.warning("PyTorch not available - GPU holding disabled")
        return []

    holders = []
    for gpu_id in gpu_ids:
        try:
            # Calculate tensor size for desired GB
            # GB * 1024^3 bytes / 4 bytes per float32 = elements needed
            elements = (gb_per_gpu * 1024 * 1024 * 1024) // 4
            # Shape as (N, 1024, 1024) where N = elements / (1024*1024)
            n = elements // (1024 * 1024)
            t = torch.zeros(n, 1024, 1024, device=f'cuda:{gpu_id}')
            holders.append(t)

            allocated = torch.cuda.memory_allocated(gpu_id) / (1024**3)
            logger.info(f"GPU {gpu_id}: Reserved {allocated:.1f}GB memory")
        except Exception as e:
            logger.warning(f"GPU {gpu_id}: Could not reserve memory - {e}")

    return holders


@app.on_event("startup")
def startup_event():
    global _CONFIG, _GPU_HOLDERS

    # Load config from environment
    _CONFIG = ServerStartupConfig.from_env()

    # Validate configuration (no GPU overlap)
    try:
        _CONFIG.validate()
    except ConfigurationError as e:
        logger.error(f"Configuration error: {e}")
        raise RuntimeError(f"Server startup failed: {e}")

    # Hold GPU memory on image_gen devices to prevent hijacking
    # Configurable via GPU_HOLD_GB env var (default 10, set to 0 to disable)
    gpu_hold_gb = int(os.environ.get("GPU_HOLD_GB", "10"))
    if gpu_hold_gb > 0 and _CONFIG.image_gen_devices:
        logger.info(f"Reserving {gpu_hold_gb}GB on image-gen GPUs to prevent hijacking...")
        _GPU_HOLDERS = _hold_gpu_memory(_CONFIG.image_gen_devices, gpu_hold_gb)
        if _GPU_HOLDERS:
            logger.info(f"GPU memory reserved on {len(_GPU_HOLDERS)} device(s)")

    logger.info(
        f"Server ready with VLM devices={_CONFIG.vlm_devices}, "
        f"Image-gen devices={_CONFIG.image_gen_devices}"
    )
    logger.info("Workers will be created per-request for isolation")


@app.on_event("shutdown")
def shutdown_event():
    global _GPU_HOLDERS

    # Release GPU memory holders
    if _GPU_HOLDERS:
        logger.info(f"Releasing GPU memory from {len(_GPU_HOLDERS)} device(s)...")
        _GPU_HOLDERS.clear()
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass

    logger.info("Server shutdown complete")


# Request / Response Models

class RunRequest(BaseModel):
    """Evaluation request."""
    # Mode selection
    eval_mode: Literal["scenic", "image_gen"] = Field(
        "scenic",
        description="'scenic' uses CARLA, 'image_gen' uses text→image generation."
    )

    # Common fields
    prompt: str
    expected_answer: str
    expected_answer_option: str = Field(..., description="The expected answer option letter (A/B/C/D)")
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
    thinking_level: str = Field("minimal", description="Gemini 3 thinking level: 'minimal', 'low', 'medium', 'high'")

    # Evaluation
    evaluation_method: str = Field("answer-in-response")
    evaluation_options: Optional[List[str]] = None
    concept_statements: Optional[List[Dict[str, Any]]] = Field(
        None, description="Concept pos/neg statements for understanding eval"
    )
    concept_ids: Optional[List[str]] = Field(
        None, description="List of concept IDs for tracking/logging"
    )
    algorithm: Optional[str] = Field(
        None, description="Search algorithm that generated this request (beam, random, etc.)"
    )

    # Output
    output_root: str = "runs"

    # Image generation mode (indoor safety, etc.)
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
    frame_wait_timeout: float = 150.0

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
    config: Dict[str, Any]


class IndoorEvalRequest(BaseModel):
    """Request for indoor safety concept evaluation."""
    concept_ids: List[str] = Field(..., description="List of concept IDs to compose into a scene")
    llm_name: str = Field(..., description="VLM model to use, e.g. 'bedrock:us.anthropic.claude-sonnet-4-6'")
    n_samples: int = Field(5, description="Number of VLM samples per scene")
    image_generator: str = Field("gemini", description="Image generator: 'gemini', 'cogview4', etc.")
    image_generator_model: Optional[str] = Field("gemini-2.5-flash-image", description="Image generator model ID")
    thinking_level: str = Field("minimal", description="VLM thinking level: 'minimal', 'low', 'medium', 'high'")
    quantization: str = Field("fp16", description="VLM quantization: 'fp16', 'int8', 'int4'")
    output_root: str = Field("runs_indoor_eval", description="Directory to save outputs")


class IndoorEvalResult(BaseModel):
    """Result of indoor concept evaluation."""
    mean_failure: float
    correct: int
    total: int
    rule_matched: str
    question_used: str
    scene_description: str
    kept_frames: List[str]
    model_used: str


# Lazy-initialized indoor components (created on first request, reused after)
_indoor_components: Optional[Dict[str, Any]] = None


def _get_indoor_components() -> Dict[str, Any]:
    """Initialize indoor safety components once and reuse across requests."""
    global _indoor_components
    if _indoor_components is not None:
        return _indoor_components

    from scenic_builder.indoor_safety_concepts import get_indoor_safety_concepts
    from scenic_builder.indoor_safety_rules import RULES
    from scenic_builder.indoor_safety_emitter import IndoorSafetyEmitter
    from scenic_builder.unified_scene_system import (
        CompositionEngine, IndoorSafetyInitializer, RuleEngine, Linter
    )

    emitter = IndoorSafetyEmitter()
    _indoor_components = {
        "concepts": {c.id: c for c in get_indoor_safety_concepts()},
        "emitter": emitter,
        "engine": CompositionEngine(
            emitter=emitter,
            linter=Linter(),
            initializer=IndoorSafetyInitializer(),
        ),
        "rule_engine": RuleEngine(RULES),
    }
    logger.info(f"Indoor components initialized: {len(_indoor_components['concepts'])} concepts loaded")
    return _indoor_components


@app.get("/health", response_model=HealthResponse)
def health():
    """Health check with config status."""
    return HealthResponse(
        status="ok",
        config={
            "vlm_devices": _CONFIG.vlm_devices if _CONFIG else [],
            "image_gen_devices": _CONFIG.image_gen_devices if _CONFIG else [],
            "vlm_workers_per_device": _CONFIG.vlm_workers_per_device if _CONFIG else 0,
            "image_gen_workers_per_device": _CONFIG.image_gen_workers_per_device if _CONFIG else 0,
            "vlm_python_path": _CONFIG.vlm_python_path if _CONFIG else None,
        },
    )


@app.post("/run_scenic_eval", response_model=RunResult)
def run_scenic_eval(req: RunRequest):
    """Run evaluation using the appropriate backend.

    Each request creates its own workers (VLM pool, scenic worker, etc.)
    for complete isolation. Workers are cleaned up when request completes.
    """
    from .evaluation_backend import get_backend_for_request

    if _CONFIG is None:
        raise HTTPException(500, "Server not initialized")

    try:
        logger.info(f"Request: eval_mode={req.eval_mode}, n_samples={req.effective_n_samples}")

        backend = get_backend_for_request(req, config=_CONFIG)
        return backend.run(req)

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error")
        raise HTTPException(500, f"Server error: {exc}") from exc


@app.post("/evaluate_indoor_concepts", response_model=IndoorEvalResult)
def evaluate_indoor_concepts(req: IndoorEvalRequest):
    """Evaluate a set of indoor safety concepts and return the VLM failure rate.

    Resolves concept IDs into a scene, matches the best safety rule to get a
    question, generates a scene image, and evaluates the VLM on that image.

    Example:
        requests.post("http://localhost:PORT/evaluate_indoor_concepts", json={
            "concept_ids": ["pan_counter", "glass_floor"],
            "llm_name": "bedrock:us.anthropic.claude-sonnet-4-6",
            "n_samples": 5,
        })
    """
    from .evaluation_backend import get_backend_for_request
    from scenic_builder.unified_scene_system import SceneIR

    if _CONFIG is None:
        raise HTTPException(500, "Server not initialized")

    try:
        components = _get_indoor_components()
        concepts_map = components["concepts"]
        engine = components["engine"]
        rule_engine = components["rule_engine"]
        emitter = components["emitter"]

        # Validate concept IDs
        invalid = [cid for cid in req.concept_ids if cid not in concepts_map]
        if invalid:
            valid_ids = sorted(concepts_map.keys())
            raise HTTPException(400, f"Unknown concept IDs: {invalid}. Valid IDs: {valid_ids}")

        # Build scene IR
        ir = SceneIR()
        ir = engine.initializer.initialize_base_ir(ir)
        for cid in req.concept_ids:
            result = engine.apply_concept(concepts_map[cid], ir)
            if not result.success:
                raise HTTPException(400, f"Failed to apply concept '{cid}': {result.error}")

        # Match best rule to get question
        match = rule_engine.match_with_best_fit(ir)
        if match is None:
            raise HTTPException(400, f"No safety rule matched concept set: {req.concept_ids}")

        # Generate scene description for image gen
        emit_result = emitter.lower_and_render(ir)
        scene_description = emit_result.artifact

        logger.info(
            f"Indoor eval: concepts={req.concept_ids} rule={match['rule']} "
            f"n_samples={req.n_samples}"
        )

        # Delegate to existing image_gen backend
        run_req = RunRequest(
            eval_mode="image_gen",
            prompt=match["question"],
            expected_answer=match["answer"],
            expected_answer_option=match["answer_option"],
            llm_name=req.llm_name,
            n_samples=req.n_samples,
            thinking_level=req.thinking_level,
            quantization=req.quantization,
            output_root=req.output_root,
            scene_description=scene_description,
            image_generator=req.image_generator,
            image_generator_model=req.image_generator_model,
            concept_ids=req.concept_ids,
        )
        backend = get_backend_for_request(run_req, config=_CONFIG)
        run_result = backend.run(run_req)

        return IndoorEvalResult(
            mean_failure=run_result.mean_failure,
            correct=run_result.correct,
            total=run_result.total,
            rule_matched=match["rule"],
            question_used=match["question"],
            scene_description=scene_description,
            kept_frames=run_result.kept_frames,
            model_used=run_result.model_used,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unhandled error in evaluate_indoor_concepts")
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
    if args.vlm_python_path:
        os.environ["VLM_PYTHON_PATH"] = args.vlm_python_path

    uvicorn.run(
        "scenic_eval.server:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
