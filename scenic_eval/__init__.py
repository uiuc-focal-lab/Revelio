"""
Scenic Evaluation Service
=========================

FastAPI-based evaluation service for testing VLM understanding of scenes.

Main components:
- server: FastAPI app with /run_scenic_eval endpoint
- evaluation_backend: Backend implementations (Scenic/CARLA, Tabletop)
- vlm_pool: VLM worker pool for parallel inference
- image_gen_pool: Image generation worker pool
- server_config: Server startup configuration

Usage:
    # Start with environment variables:
    VLM_DEVICES=0,1 IMAGE_GEN_DEVICES=2,3 uvicorn scenic_eval.server:app --port 8000

    # Or with CLI:
    python -m scenic_eval.server --vlm-devices 0,1 --image-gen-devices 2,3
"""

__all__ = [
    # Main server
    "server",
    "server_config",
    "evaluation_backend",
    # Worker pools
    "vlm_pool",
    "image_gen_pool",
    # VLM inference
    "vlm",
    # Image generation
    "image_generator",
    # Utilities
    "utils",
    # CARLA/Scenic specific
    "scenic_worker",
    "scenic_runner",
    "carla_manager",
    "capture_ego",
]
