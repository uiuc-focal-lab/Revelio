"""
Server Configuration - Startup config for device pools and validation.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional, Set

import torch

logger = logging.getLogger(__name__)


class ConfigurationError(Exception):
    """Raised when server configuration is invalid."""
    pass


@dataclass
class ServerStartupConfig:
    """Configuration for server startup."""
    vlm_devices: List[int] = field(default_factory=lambda: [0])
    image_gen_devices: List[int] = field(default_factory=lambda: [0])
    vlm_workers_per_device: int = 1
    image_gen_workers_per_device: int = 1
    default_vlm_model: Optional[str] = None
    default_image_generator: str = "placeholder"
    port: int = 8000
    host: str = "0.0.0.0"
    vlm_python_path: Optional[str] = None  # Custom Python for VLM workers

    @property
    def total_vlm_workers(self) -> int:
        return len(self.vlm_devices) * self.vlm_workers_per_device

    @property
    def total_image_gen_workers(self) -> int:
        return len(self.image_gen_devices) * self.image_gen_workers_per_device

    def validate(self) -> None:
        """Validate configuration, raise ConfigurationError if invalid."""
        # Check device overlap
        vlm_set = set(self.vlm_devices)
        image_gen_set = set(self.image_gen_devices)
        overlap = vlm_set & image_gen_set

        if overlap:
            raise ConfigurationError(
                f"VLM and image-gen devices must not overlap. "
                f"VLM: {sorted(vlm_set)}, Image-gen: {sorted(image_gen_set)}, "
                f"Overlap: {sorted(overlap)}"
            )

        # Check devices exist
        if torch.cuda.is_available():
            available = set(range(torch.cuda.device_count()))
            all_requested = vlm_set | image_gen_set

            missing = all_requested - available
            if missing:
                raise ConfigurationError(
                    f"Requested GPUs not available. "
                    f"Requested: {sorted(all_requested)}, "
                    f"Available: {sorted(available)}, "
                    f"Missing: {sorted(missing)}"
                )
        else:
            logger.warning("CUDA not available, GPU validation skipped")

        logger.info(
            f"Config validated: VLM devices={self.vlm_devices}, "
            f"Image-gen devices={self.image_gen_devices}"
        )

    @classmethod
    def from_env(cls) -> "ServerStartupConfig":
        """Create config from environment variables."""
        def parse_int_list(s: str) -> List[int]:
            if not s:
                return [0]
            return [int(x.strip()) for x in s.split(",") if x.strip()]

        return cls(
            vlm_devices=parse_int_list(os.environ.get("VLM_DEVICES", "0")),
            image_gen_devices=parse_int_list(os.environ.get("IMAGE_GEN_DEVICES", "0")),
            vlm_workers_per_device=int(os.environ.get("VLM_WORKERS_PER_DEVICE", "1")),
            image_gen_workers_per_device=int(os.environ.get("IMAGE_GEN_WORKERS_PER_DEVICE", "1")),
            default_vlm_model=os.environ.get("DEFAULT_VLM_MODEL"),
            default_image_generator=os.environ.get("DEFAULT_IMAGE_GENERATOR", "placeholder"),
            port=int(os.environ.get("PORT", "8000")),
            host=os.environ.get("HOST", "0.0.0.0"),
            vlm_python_path=os.environ.get("VLM_PYTHON_PATH"),
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ServerStartupConfig":
        """Create config from parsed command line arguments."""
        def parse_int_list(s: str) -> List[int]:
            if not s:
                return [0]
            return [int(x.strip()) for x in s.split(",") if x.strip()]

        return cls(
            vlm_devices=parse_int_list(args.vlm_devices),
            image_gen_devices=parse_int_list(args.image_gen_devices),
            vlm_workers_per_device=args.vlm_workers_per_device,
            image_gen_workers_per_device=args.image_gen_workers_per_device,
            default_vlm_model=args.default_vlm_model,
            default_image_generator=args.default_image_generator,
            port=args.port,
            host=args.host,
            vlm_python_path=getattr(args, 'vlm_python_path', None),
        )


def add_server_args(parser: argparse.ArgumentParser) -> None:
    """Add server configuration arguments to parser."""
    parser.add_argument(
        "--vlm-devices", type=str, default="0",
        help="Comma-separated list of GPU devices for VLM (e.g., '0,1')"
    )
    parser.add_argument(
        "--image-gen-devices", type=str, default="0",
        help="Comma-separated list of GPU devices for image generation (e.g., '2,3')"
    )
    parser.add_argument(
        "--vlm-workers-per-device", type=int, default=1,
        help="Number of VLM workers per GPU device"
    )
    parser.add_argument(
        "--image-gen-workers-per-device", type=int, default=1,
        help="Number of image gen workers per GPU device"
    )
    parser.add_argument(
        "--default-vlm-model", type=str, default=None,
        help="Default VLM model to pre-load (e.g., 'hf:google/gemma-3-4b-it')"
    )
    parser.add_argument(
        "--default-image-generator", type=str, default="placeholder",
        help="Default image generator type"
    )
    parser.add_argument(
        "--port", type=int, default=8000,
        help="Server port"
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="Server host"
    )
    parser.add_argument(
        "--vlm-python-path", type=str, default=None,
        help="Path to Python interpreter for VLM workers (for using a different env)"
    )


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for server."""
    parser = argparse.ArgumentParser(
        description="Scenic Evaluation Server with GPU Pool Management"
    )
    add_server_args(parser)
    return parser
