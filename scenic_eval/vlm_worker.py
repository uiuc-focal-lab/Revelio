from __future__ import annotations

import logging
from typing import Any, Dict

from .vlm import VLMManager
from .utils import evaluate_response

logger = logging.getLogger("vlm_worker")


def run_vlm_worker(in_queue, out_queue):
    manager = VLMManager()
    while True:
        message: Dict[str, Any] = in_queue.get()
        cmd = message.get("cmd")
        if cmd == "shutdown":
            break
        if cmd != "infer":
            continue

        task_id = message["task_id"]
        frame_path = message["frame_path"]
        prompt = message["prompt"]
        expected_answer = message["expected_answer"]
        evaluation_method = message.get("evaluation_method", "answer-in-response")
        evaluation_options = message.get("evaluation_options")
        llm_name = message["llm_name"]
        cuda_device = int(message["vlm_cuda_device"])
        seed = message["seed"]
        attempt = message["attempt"]

        try:
            manager.load(llm_name, cuda_device=cuda_device)
            response_text = manager.infer_image(prompt, frame_path)
            contains = evaluate_response(
                response_text,
                expected_answer,
                method=evaluation_method,
                options=evaluation_options,
            )
            out_queue.put(
                {
                    "task_id": task_id,
                    "type": "result",
                    "frame_path": frame_path,
                    "seed": seed,
                    "attempt": attempt,
                    "raw_response": response_text,
                    "contains_expected": contains,
                    "evaluation_method": evaluation_method,
                    "model_used": manager.current_name,
                    "device": manager.current_device,
                    "prompt": prompt,
                }
            )
        except Exception as exc:
            logger.exception("VLM inference failed")
            out_queue.put(
                {
                    "task_id": task_id,
                    "type": "error",
                    "frame_path": frame_path,
                    "seed": seed,
                    "attempt": attempt,
                    "message": str(exc),
                    "array_path": message.get("array_path"),
                    "evaluation_method": evaluation_method,
                    "prompt": prompt,
                }
            )
