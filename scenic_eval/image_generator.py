"""
Image Generator Manager - Handles image generation backends.
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("image_generator")

# Try to import optional dependencies
try:
    from google import genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

# Lazy import for CogView4 - only import when actually needed to avoid diffusers loading all pipelines
try:
    import torch
    HAS_COGVIEW4 = True
except ImportError:
    HAS_COGVIEW4 = False


class ImageGenerator:
    """Base class for image generators."""
    
    def generate(self, prompt: str, output_path: Path, **kwargs) -> Path:
        """Generate image from text prompt and save to output_path."""
        raise NotImplementedError


class GeminiGenerator(ImageGenerator):
    """Google Gemini image generator."""

    def __init__(self, model_id: str = "gemini-3-pro-image-preview", api_key: Optional[str] = None, image_size: str = "1K"):
        if not HAS_GEMINI:
            raise ImportError("google-genai package required. Install with: pip install google-genai")
        self.model_id = model_id
        self.image_size = image_size
        # Get API keys from parameter, GEMINI_API_KEY, or GOOGLE_API_KEYS (comma-separated)
        if api_key:
            self.api_keys = [api_key]
        elif os.environ.get("GEMINI_API_KEY"):
            self.api_keys = [os.environ.get("GEMINI_API_KEY")]
        elif os.environ.get("GOOGLE_API_KEYS"):
            keys_str = os.environ.get("GOOGLE_API_KEYS", "")
            self.api_keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        else:
            self.api_keys = []
        if not self.api_keys:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEYS environment variable or api_key parameter required")
        self.api_key = random.choice(self.api_keys)
        self.client = genai.Client(api_key=self.api_key)
        logger.info(f"GeminiGenerator using key ...{self.api_key[-6:]}")

    def _switch_key(self, failed_key: str, keys_tried: set) -> bool:
        """Switch to an untried API key. Returns True if a new key was found."""
        untried = [k for k in self.api_keys if k not in keys_tried]
        if not untried:
            return False
        self.api_key = random.choice(untried)
        self.client = genai.Client(api_key=self.api_key)
        logger.info(f"Switched to key ...{self.api_key[-6:]} after quota error on ...{failed_key[-6:]}")
        return True

    def generate(self, prompt: str, output_path: Path, **kwargs) -> Path:
        """Generate image using Google Gemini API with streaming, retrying on quota errors."""
        from google.genai import types
        import mimetypes

        keys_tried = set()
        last_exc = None

        while True:
            current_key = self.api_key
            if current_key in keys_tried:
                raise RuntimeError(f"Gemini generation failed: all keys exhausted. Last error: {last_exc}") from last_exc
            keys_tried.add(current_key)

            try:
                # Create content with text prompt
                contents = [
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=prompt)],
                    ),
                ]

                # Configure for image generation
                try:
                    generate_content_config = types.GenerateContentConfig(
                        response_modalities=["IMAGE", "TEXT"],
                    )
                except Exception:
                    generate_content_config = types.GenerateContentConfig()

                # Use streaming to get image chunks
                image_found = False
                file_index = 0

                for chunk in self.client.models.generate_content_stream(
                    model=self.model_id,
                    contents=contents,
                    config=generate_content_config,
                ):
                    if (
                        chunk.candidates is None
                        or len(chunk.candidates) == 0
                        or chunk.candidates[0].content is None
                        or chunk.candidates[0].content.parts is None
                        or len(chunk.candidates[0].content.parts) == 0
                    ):
                        continue

                    part = chunk.candidates[0].content.parts[0]

                    if hasattr(part, 'inline_data') and part.inline_data is not None:
                        if hasattr(part.inline_data, 'data') and part.inline_data.data:
                            data_buffer = part.inline_data.data
                            mime_type = getattr(part.inline_data, 'mime_type', 'image/png')
                            file_extension = mimetypes.guess_extension(mime_type) or '.png'
                            final_output_path = output_path
                            if not str(output_path).endswith(file_extension):
                                final_output_path = output_path.with_suffix(file_extension)
                            with open(final_output_path, 'wb') as f:
                                f.write(data_buffer)
                            output_path = final_output_path
                            image_found = True
                            file_index += 1
                            logger.info(f"Received image chunk {file_index}, size: {len(data_buffer)} bytes")
                            break
                    elif hasattr(part, 'text') and part.text:
                        logger.debug(f"Gemini text response: {part.text[:100]}")

                if not image_found:
                    raise RuntimeError("No image data found in Gemini response stream")

                logger.info(f"Gemini generated image: {output_path}")
                return output_path

            except Exception as exc:
                exc_str = str(exc)
                # On quota/rate-limit errors, try switching to another key
                if "429" in exc_str or "RESOURCE_EXHAUSTED" in exc_str or "quota" in exc_str.lower():
                    last_exc = exc
                    if self._switch_key(current_key, keys_tried):
                        continue  # retry with new key
                # Non-quota error or no other key available — raise immediately
                logger.exception("Gemini generation failed")
                raise RuntimeError(f"Gemini generation failed: {exc}") from exc


class CogView4Generator(ImageGenerator):
    """CogView4 image generator using diffusers."""

    def __init__(
        self,
        model_id: str = "THUDM/CogView4-6B",
        device: Optional[str] = None,
        height: int = 1024,
        width: int = 1024,
        guidance_scale: float = 5.0,
        num_inference_steps: int = 50,
    ):
        if not HAS_COGVIEW4:
            raise ImportError(
                "diffusers and torch packages required. "
                "Install with: pip install diffusers torch"
            )

        self.model_id = model_id
        self.device = device
        self.height = height
        self.width = width
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps

        # Load pipeline (lazy loading)
        self._pipe = None

    def _load_pipeline(self):
        """Load the CogView4 pipeline."""
        if self._pipe is None:
            # Lazy import to avoid loading diffusers pipelines when not using CogView4
            from diffusers import CogView4Pipeline
            logger.info(f"Loading CogView4 model: {self.model_id}")
            self._pipe = CogView4Pipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16,
            )
            self._pipe.enable_model_cpu_offload()
            self._pipe.vae.enable_slicing()
            self._pipe.vae.enable_tiling()
            logger.info("CogView4 model loaded successfully")

    def generate(self, prompt: str, output_path: Path, **kwargs) -> Path:
        """Generate image using CogView4."""
        self._load_pipeline()

        seed = kwargs.get("seed", 42)
        height = kwargs.get("height", self.height)
        width = kwargs.get("width", self.width)
        guidance_scale = kwargs.get("guidance_scale", self.guidance_scale)
        num_inference_steps = kwargs.get("num_inference_steps", self.num_inference_steps)

        logger.info(f"Generating image with CogView4 (seed={seed})")

        try:
            image = self._pipe(
                prompt,
                height=height,
                width=width,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=torch.Generator("cpu").manual_seed(seed),
            ).images[0]

            image.save(output_path)
            logger.info(f"CogView4 generated image: {output_path}")

            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            return output_path

        except Exception as exc:
            logger.exception("CogView4 generation failed")
            raise RuntimeError(f"CogView4 generation failed: {exc}") from exc


class PlaceholderGenerator(ImageGenerator):
    """Placeholder generator that creates text-on-image."""
    
    def generate(self, prompt: str, output_path: Path, **kwargs) -> Path:
        """Create a placeholder image with text."""
        width = kwargs.get("width", 1024)
        height = kwargs.get("height", 1024)
        
        img = Image.new("RGB", (width, height), color="white")
        draw = ImageDraw.Draw(img)
        
        # Try to load a font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Wrap text
        words = prompt.split()
        lines = []
        current_line = []
        for word in words:
            test_line = " ".join(current_line + [word])
            bbox = draw.textbbox((0, 0), test_line, font=font)
            if bbox[2] - bbox[0] < width - 100:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(" ".join(current_line))
                current_line = [word]
        if current_line:
            lines.append(" ".join(current_line))
        
        # Draw text
        y = 50
        for line in lines[:20]:  # Limit to 20 lines
            draw.text((50, y), line, fill="black", font=font)
            y += 30
        
        img.save(output_path)
        logger.info(f"Placeholder image created: {output_path}")
        return output_path


class ImageGeneratorManager:
    """Manages image generator instances with lazy loading."""
    
    def __init__(self):
        self.current_generator: Optional[ImageGenerator] = None
        self.current_name: Optional[str] = None
    
    def load(self, generator_type: str, **kwargs) -> ImageGenerator:
        """
        Load an image generator by type.

        Supported types:
        - "cogview4": CogView4-6B local model (requires GPU)
        - "gemini": Google Gemini image generation (requires GEMINI_API_KEY)
        - "placeholder": Text-on-image placeholder (always works)

        Additional kwargs are passed to the generator constructor.
        """
        generator_type = generator_type.lower()

        if generator_type == "cogview4":
            generator = CogView4Generator(
                model_id=kwargs.get("model_id", "THUDM/CogView4-6B"),
                device=kwargs.get("device"),
                height=kwargs.get("height", 1024),
                width=kwargs.get("width", 1024),
                guidance_scale=kwargs.get("guidance_scale", 5.0),
                num_inference_steps=kwargs.get("num_inference_steps", 50),
            )
            name = "cogview4"

        elif generator_type == "gemini":
            # API key resolution is handled inside GeminiGenerator (with rotation)
            api_key = kwargs.get("api_key")
            generator = GeminiGenerator(
                model_id=kwargs.get("model_id", "gemini-3-pro-image-preview"),
                api_key=api_key,
                image_size=kwargs.get("image_size", "1K"),
            )
            name = f"gemini-{kwargs.get('model_id', '3-pro-image-preview')}"

        elif generator_type == "placeholder":
            generator = PlaceholderGenerator()
            name = "placeholder"

        else:
            raise ValueError(
                f"Unknown image generator type: {generator_type}. "
                f"Supported: cogview4, gemini, placeholder"
            )
        
        self.current_generator = generator
        self.current_name = name
        logger.info(f"Loaded image generator: {name}")
        return generator
    
    def generate_image(self, prompt: str, output_path: Path, **kwargs) -> Path:
        """Generate image using current generator."""
        if self.current_generator is None:
            # Default to placeholder if nothing loaded
            logger.warning("No image generator loaded, using placeholder")
            self.load("placeholder")
        
        return self.current_generator.generate(prompt, output_path, **kwargs)
