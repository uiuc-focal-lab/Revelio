#!/usr/bin/env python
"""
Standalone VLM Worker - runs in a separate Python environment.

Communicates via stdin/stdout using JSON lines.
Can be invoked with any Python interpreter that has the required dependencies.

Usage:
    /path/to/python vlm_worker_standalone.py --device 0

Protocol:
    Input (stdin): JSON lines with task data
    Output (stdout): JSON lines with results
    Shutdown: Send {"cmd": "shutdown"} or close stdin
"""

import argparse
import json
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [VLM-Worker-%(process)d] %(levelname)s: %(message)s",
    stream=sys.stderr,  # Log to stderr, results to stdout
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Standalone VLM Worker")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ID")
    args = parser.parse_args()

    device_id = args.device
    logger.info(f"VLM worker starting on cuda:{device_id}")

    # Import here to avoid loading torch before setting device
    from scenic_eval.vlm import UnifiedVLM, is_api_model

    manager = UnifiedVLM()

    # Read JSON lines from stdin
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            task = json.loads(line)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON: {e}")
            continue

        # Check for shutdown command
        if task.get("cmd") == "shutdown":
            logger.info("Shutdown command received")
            break

        task_id = task.get("task_id", "unknown")
        llm_name = task.get("llm_name", "")
        prompt = task.get("prompt", "")
        image_path = task.get("image_path", "")
        max_new_tokens = task.get("max_new_tokens", 128)
        temperature = task.get("temperature", 0.7)
        top_k = task.get("top_k", 50)
        quantization = task.get("quantization", "fp16")
        thinking_level = task.get("thinking_level", "minimal")

        try:
            # Load model (API models ignore cuda_device and quantization)
            manager.load(llm_name, cuda_device=device_id, quantization=quantization)

            # Determine device string for result
            device_str = "api" if is_api_model(llm_name) else f"cuda:{device_id}"

            text = manager.infer_image(
                prompt,
                image_path,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                thinking_level=thinking_level,
            )

            result = {
                "task_id": task_id,
                "ok": True,
                "text": text,
                "model_used": manager.current_name or llm_name,
                "device": device_str,
            }

        except Exception as exc:
            logger.exception(f"VLM inference failed: {exc}")
            device_str = "api" if is_api_model(llm_name) else f"cuda:{device_id}"
            result = {
                "task_id": task_id,
                "ok": False,
                "text": "",
                "error": str(exc),
                "model_used": llm_name,
                "device": device_str,
            }

        # Write result to stdout as JSON line
        print(json.dumps(result), flush=True)

    # Cleanup
    manager.unload()
    logger.info("VLM worker shutdown complete")


if __name__ == "__main__":
    main()
