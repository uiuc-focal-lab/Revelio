"""
Evaluation Backend - Abstract base classes for different evaluation modes.
Eliminates if statements by using polymorphism.
"""

from __future__ import annotations

import base64
import logging
import pathlib
import shutil
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import HTTPException

from scenic_eval.image_generator import ImageGeneratorManager
from scenic_eval.utils import evaluate_response, timestamp_str, _call_vlm_inference

# Import types using TYPE_CHECKING to avoid circular import
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from scenic_eval.server import RunRequest, RunResult
else:
    # Runtime: import lazily when needed to avoid circular imports
    # Import at runtime inside methods that need them
    pass

# Runtime import for actual usage (avoiding circular import by importing inside methods)
def _get_run_result_class():
    """Lazy import to avoid circular dependency."""
    from scenic_eval.server import RunResult
    return RunResult

logger = logging.getLogger("evaluation_backend")


class EvaluationBackend(ABC):
    """Abstract base class for evaluation backends."""
    
    @abstractmethod
    def run(self, req: "RunRequest") -> "RunResult":  # type: ignore
        """Execute evaluation and return results."""
        pass
    
    @abstractmethod
    def can_handle(self, req: "RunRequest") -> bool:  # type: ignore
        """Check if this backend can handle the request."""
        pass


class ScenicBackend(EvaluationBackend):
    """Scenic + CARLA evaluation backend."""
    
    def can_handle(self, req: "RunRequest") -> bool:  # type: ignore
        return req.eval_mode == "scenic"
    
    def run(self, req: "RunRequest") -> "RunResult":  # type: ignore
        """Execute scenic evaluation using CARLA."""
        from scenic_eval.server import _SCENIC_IN_QUEUE, _SCENIC_OUT_QUEUE
        
        if not req.scenic_path:
            raise HTTPException(400, "scenic_path is required for scenic mode")
        
        scenic_path = pathlib.Path(req.scenic_path)
        if not scenic_path.exists():
            raise HTTPException(400, f"scenic file not found: {scenic_path}")
        
        logger.info(
            "Starting Scenic run: %s num_examples=%d carla_gpu=%d vlm_gpu=%d",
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
        vlm_log_path.touch()
        
        kept_paths: List[str] = []
        success_seeds: List[int] = []
        success_entries: List[Dict[str, Any]] = []
        failure_entries: List[Dict[str, Any]] = []
        non_formable_records: List[Dict[str, Any]] = []
        correct = 0
        scenic_done = False
        model_used_value = req.llm_name
        
        import queue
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
            
            # FRAME EVENT HANDLING
            if etype == "frame":
                frame_path = event["frame_path"]
                
                try:
                    vlm_result = _call_vlm_inference(
                        req.llm_name,
                        req.prompt,
                        frame_path,
                        cuda_device=req.vlm_cuda_device,
                    )
                except Exception as exc:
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
                
                success_entries.append(
                    {
                        "seed": event.get("seed"),
                        "status": "ok" if event.get("scenic_ok", True) else "scenic_timeout",
                        "raw_response": response_text,
                        "kept_frame": frame_path,
                        "response_contains_expected": contains,
                    }
                )
            
            # ATTEMPT FAILURES
            elif etype == "attempt":
                record = {
                    "seed": event.get("seed"),
                    "status": event.get("status", "no_frame"),
                    "raw_response": "",
                    "kept_frame": None,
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
        acc = correct / total if total else None
        
        RunResult = _get_run_result_class()
        return RunResult(
            accuracy=acc,
            correct=correct,
            total=total,
            seeds=success_seeds,
            kept_frames=kept_paths,
            model_used=model_used_value,
            details=success_entries + failure_entries,
        )


class TabletopBackend(EvaluationBackend):
    """Tabletop evaluation backend (text → image → VLM)."""
    
    def __init__(self):
        self.image_generator_manager = ImageGeneratorManager()
    
    def can_handle(self, req: "RunRequest") -> bool:  # type: ignore
        return req.eval_mode == "tabletop"
    
    def run(self, req: "RunRequest") -> "RunResult":  # type: ignore
        """Execute tabletop evaluation using image generation."""
        if not req.scene_description:
            raise HTTPException(400, "scene_description is required in tabletop mode")
        
        logger.info(
            "Starting TABLETOP run: num_examples=%d vlm_gpu=%d image_generator=%s",
            req.num_examples,
            req.vlm_cuda_device,
            req.image_generator,
        )
        print(f"[EVAL BACKEND] Starting TABLETOP run: num_examples={req.num_examples}, image_generator={req.image_generator}")
        
        run_id = f"tabletop_{timestamp_str()}"
        out_root = pathlib.Path(req.output_root) / run_id
        out_root.mkdir(parents=True, exist_ok=True)
        
        # Save description for debugging
        desc_path = out_root / "scene_description.txt"
        desc_path.write_text(req.scene_description)
        
        vlm_log_path = out_root / "vlm.log"
        vlm_log_path.touch()
        
        correct = 0
        kept_paths: List[str] = []
        seeds: List[int] = []
        success_entries = []
        failure_entries = []
        
        for i in range(req.num_examples):
            seed = uuid.uuid4().int % (10**6)
            seeds.append(seed)
            
            # Start with .png extension, but generator may change it (e.g., Gemini uses .jpg)
            frame_path = out_root / f"frame_{i+1:02d}_seed_{seed:06d}.png"
            
            # 1. Generate image
            try:
                logger.info(f"Generating image {i+1}/{req.num_examples} with {req.image_generator}")
                actual_image_path = self._generate_tabletop_image_from_text(
                    req.scene_description,
                    frame_path,
                    generator_type=req.image_generator,
                    device=f"cuda:{req.image_generator_device}" if req.image_generator_device >= 0 else "cpu",
                    model_id=req.image_generator_model,
                )
                # Update frame_path to the actual saved path (may have different extension)
                frame_path = pathlib.Path(actual_image_path)
                logger.info(f"Image generation successful: {frame_path.name} (saved to {frame_path})")
            except Exception as exc:
                logger.error(f"Image generation failed for frame {i+1}: {exc}")
                record = {
                    "seed": seed,
                    "status": "image_error",
                    "raw_response": "",
                    "kept_frame": None,
                    "error": str(exc),
                }
                failure_entries.append(record)
                continue
            
            # 2. VLM inference
            try:
                logger.info(f"Calling VLM inference for frame {i+1}/{req.num_examples}: {frame_path.name}")
                vlm_resp = _call_vlm_inference(
                    req.llm_name,
                    req.prompt,
                    str(frame_path),
                    cuda_device=req.vlm_cuda_device,
                )
                logger.info(f"VLM inference successful for frame {i+1}")
            except Exception as exc:
                logger.error(f"VLM inference failed for frame {i+1}: {exc}")
                record = {
                    "seed": seed,
                    "status": "vlm_error",
                    "raw_response": "",
                    "kept_frame": str(frame_path),
                    "error": str(exc),
                }
                failure_entries.append(record)
                continue
            
            # 3. Evaluate text response
            resp_text = vlm_resp.get("text", "")
            contains = evaluate_response(
                resp_text,
                req.expected_answer,
                method=req.evaluation_method,
                options=req.evaluation_options,
            )
            
            correct += int(contains)
            kept_paths.append(str(frame_path))
            
            success_entries.append(
                {
                    "seed": seed,
                    "status": "ok",
                    "raw_response": resp_text,
                    "kept_frame": str(frame_path),
                    "response_contains_expected": contains,
                }
            )
        
        total = len(success_entries)
        accuracy = (correct / total) if total > 0 else None
        
        # Log summary
        logger.info(
            f"Tabletop evaluation complete: success={len(success_entries)}, "
            f"failures={len(failure_entries)}, accuracy={accuracy}"
        )
        if len(failure_entries) > 0:
            logger.warning(f"Failed evaluations: {[e.get('status') for e in failure_entries]}")
            # Log detailed error information
            for i, entry in enumerate(failure_entries):
                logger.warning(
                    f"  Failure {i+1}: status={entry.get('status')}, "
                    f"error={entry.get('error', 'N/A')}, "
                    f"kept_frame={entry.get('kept_frame', 'N/A')}"
                )
        if total == 0:
            logger.error(
                "No successful evaluations! Check: "
                "1) Image generator is working, 2) VLM service is running, "
                "3) Images are being saved correctly"
            )
            logger.error(f"Total attempts: {req.num_examples}, Success: {len(success_entries)}, Failures: {len(failure_entries)}")
            if len(failure_entries) > 0:
                image_errors = sum(1 for e in failure_entries if e.get('status') == 'image_error')
                vlm_errors = sum(1 for e in failure_entries if e.get('status') == 'vlm_error')
                logger.error(f"  Image generation errors: {image_errors}")
                logger.error(f"  VLM inference errors: {vlm_errors}")
        
        RunResult = _get_run_result_class()
        return RunResult(
            accuracy=accuracy,
            correct=correct,
            total=total,
            seeds=seeds,
            kept_frames=kept_paths,
            model_used=req.llm_name,
            details=success_entries + failure_entries,
        )
    
    def _generate_tabletop_image_from_text(
        self,
        scene_description: str,
        out_path: Path,
        generator_type: str = "placeholder",
        device: str = "cuda:0",
        model_id: Optional[str] = None,
    ) -> str:
        """
        Generate an image from the textual description using the specified generator.
        
        Args:
            scene_description: Text description of the scene
            out_path: Path to save the generated image
            generator_type: Type of generator ('dalle3', 'stable-diffusion', 'flux', 'placeholder')
            device: Device for local generators ('cuda:0', 'cpu', etc.)
            model_id: Optional model ID override
        """
        # Prepare kwargs for generator
        generator_kwargs = {}
        if model_id:
            generator_kwargs["model_id"] = model_id
        if device and generator_type not in ("dalle3", "dall-e-3", "openai", "placeholder"):
            generator_kwargs["device"] = device
        
        # Load and use generator
        try:
            generator = self.image_generator_manager.load(generator_type, **generator_kwargs)
            logger.info(f"Using image generator: {self.image_generator_manager.current_name} (type: {generator_type})")
            # Generate may return a different path (e.g., .jpg instead of .png)
            actual_path = generator.generate(scene_description, out_path)
            logger.info(f"Successfully generated image with {self.image_generator_manager.current_name}: {actual_path}")
            return str(actual_path)
        except Exception as exc:
            logger.exception(f"Image generation failed with {generator_type}, falling back to placeholder")
            # Fallback to placeholder
            placeholder = self.image_generator_manager.load("placeholder")
            logger.info(f"Fell back to placeholder generator")
            actual_path = placeholder.generate(scene_description, out_path)
            return str(actual_path)


def get_backend_for_request(req: "RunRequest") -> EvaluationBackend:  # type: ignore
    """Factory function to get appropriate backend (NO IF STATEMENTS!)."""
    backends: List[EvaluationBackend] = [
        ScenicBackend(),
        TabletopBackend(),
    ]
    
    for backend in backends:
        if backend.can_handle(req):
            return backend
    
    raise HTTPException(400, f"No backend for mode: {req.eval_mode}")

