#!/usr/bin/env python
"""
Standalone Image Generator Worker - runs in a separate Python environment.

Communicates via stdin/stdout using JSON lines.
Can be invoked with any Python interpreter that has the required dependencies.

Usage:
    /path/to/python image_gen_worker_standalone.py --device 0

Protocol:
    Input (stdin): JSON lines with task data
    Output (stdout): JSON lines with results
    Shutdown: Send {"cmd": "shutdown"} or close stdin
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ImageGen-Worker-%(process)d] %(levelname)s: %(message)s",
    stream=sys.stderr,  # Log to stderr, results to stdout
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Standalone Image Generator Worker")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ID")
    args = parser.parse_args()

    device_id = args.device
    logger.info(f"Image gen worker starting on cuda:{device_id}")

    # Import here to avoid loading torch before setting device
    from scenic_eval.image_generator import ImageGeneratorManager

    manager = ImageGeneratorManager()
    current_type = None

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
        generator_type = task.get("generator_type", "placeholder")
        prompt = task.get("prompt", "")
        output_path = task.get("output_path", "")
        model_id = task.get("model_id")

        try:
            # Load generator if needed
            if current_type != generator_type:
                kwargs = {"device": f"cuda:{device_id}"}
                if model_id:
                    kwargs["model_id"] = model_id
                manager.load(generator_type, **kwargs)
                current_type = generator_type

            result_path = manager.generate_image(prompt, Path(output_path))

            result = {
                "task_id": task_id,
                "ok": True,
                "path": str(result_path),
                "generator": manager.current_name,
                "device": f"cuda:{device_id}",
            }

        except Exception as exc:
            logger.exception(f"Image generation failed: {exc}")
            result = {
                "task_id": task_id,
                "ok": False,
                "path": "",
                "error": str(exc),
                "generator": generator_type,
                "device": f"cuda:{device_id}",
            }

        # Write result to stdout as JSON line
        print(json.dumps(result), flush=True)

    logger.info("Image gen worker shutdown complete")


if __name__ == "__main__":
    main()
