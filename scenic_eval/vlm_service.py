from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .vlm import VLMManager

logger = logging.getLogger("vlm_service")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="VLM Inference Service", version="0.1.0")

_MANAGER = VLMManager()


class InferRequest(BaseModel):
    llm_name: str
    prompt: str
    image_path: str
    vlm_cuda_device: int = 0
    max_new_tokens: int = 128


class InferResponse(BaseModel):
    ok: bool
    text: str
    model_used: str
    device: str


@app.get("/health")
def health() -> dict[str, Optional[str]]:
    return {
        "status": "ok",
        "model": _MANAGER.current_name,
        "device": _MANAGER.current_device,
    }


@app.post("/infer", response_model=InferResponse)
def infer(req: InferRequest) -> InferResponse:
    image_path = Path(req.image_path)
    if not image_path.exists():
        raise HTTPException(400, f"image path not found: {image_path}")

    try:
        _MANAGER.load(req.llm_name, cuda_device=req.vlm_cuda_device)
    except Exception as exc:
        logger.exception("Failed to load model %s", req.llm_name)
        raise HTTPException(500, f"failed to load model: {exc}") from exc

    try:
        text = _MANAGER.infer_image(
            req.prompt,
            str(image_path),
            max_new_tokens=req.max_new_tokens,
        )
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(500, f"inference failed: {exc}") from exc

    return InferResponse(
        ok=True,
        text=text,
        model_used=_MANAGER.current_name or req.llm_name,
        device=_MANAGER.current_device or "unknown",
    )
