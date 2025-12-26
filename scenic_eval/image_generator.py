"""
Image Generator Manager - Handles image generation backends.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("image_generator")

# Try to import optional dependencies
try:
    from google import genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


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
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY environment variable or api_key parameter required")
        self.client = genai.Client(api_key=self.api_key)
    
    def generate(self, prompt: str, output_path: Path, **kwargs) -> Path:
        """Generate image using Google Gemini API with streaming."""
        try:
            from google.genai import types
            import mimetypes
            
            logger.info(f"Generating image with Gemini model: {self.model_id}")
            
            # Create content with text prompt
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prompt)],
                ),
            ]
            
            # Configure for image generation
            # Try to create config with response_modalities
            try:
                generate_content_config = types.GenerateContentConfig(
                    response_modalities=["IMAGE", "TEXT"],
                )
            except Exception:
                # Fallback if response_modalities not supported
                generate_content_config = types.GenerateContentConfig()
            
            # Use streaming to get image chunks
            image_found = False
            file_index = 0
            
            for chunk in self.client.models.generate_content_stream(
                model=self.model_id,
                contents=contents,
                config=generate_content_config,
            ):
                # Check if chunk has image data
                if (
                    chunk.candidates is None
                    or len(chunk.candidates) == 0
                    or chunk.candidates[0].content is None
                    or chunk.candidates[0].content.parts is None
                    or len(chunk.candidates[0].content.parts) == 0
                ):
                    continue
                
                part = chunk.candidates[0].content.parts[0]
                
                # Check for inline_data (image) - inline_data is a Blob object
                if hasattr(part, 'inline_data') and part.inline_data is not None:
                    # Check if it has data attribute (Blob object)
                    if hasattr(part.inline_data, 'data') and part.inline_data.data:
                        # Data is already bytes (not base64)
                        data_buffer = part.inline_data.data
                        
                        # Determine file extension from mime_type
                        mime_type = getattr(part.inline_data, 'mime_type', 'image/png')
                        file_extension = mimetypes.guess_extension(mime_type) or '.png'
                        
                        # Update output path with correct extension if needed
                        final_output_path = output_path
                        if not str(output_path).endswith(file_extension):
                            final_output_path = output_path.with_suffix(file_extension)
                        
                        # Save image
                        with open(final_output_path, 'wb') as f:
                            f.write(data_buffer)
                        
                        # Update output_path to the actual saved path
                        output_path = final_output_path
                        
                        image_found = True
                        file_index += 1
                        logger.info(f"Received image chunk {file_index}, size: {len(data_buffer)} bytes")
                        break  # Got the image, no need to continue streaming
                elif hasattr(part, 'text') and part.text:
                    # Log any text responses (debugging)
                    logger.debug(f"Gemini text response: {part.text[:100]}")
            
            if not image_found:
                raise RuntimeError("No image data found in Gemini response stream")
            
            logger.info(f"Gemini generated image: {output_path}")
            return output_path
        except Exception as exc:
            logger.exception("Gemini generation failed")
            raise RuntimeError(f"Gemini generation failed: {exc}") from exc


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
        - "gemini": Google Gemini image generation (requires GEMINI_API_KEY)
        - "placeholder": Text-on-image placeholder (always works)
        
        Additional kwargs are passed to the generator constructor.
        """
        generator_type = generator_type.lower()
        
        if generator_type == "gemini":
            generator = GeminiGenerator(
                model_id=kwargs.get("model_id", "gemini-3-pro-image-preview"),
                api_key=kwargs.get("api_key") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                image_size=kwargs.get("image_size", "1K"),
            )
            name = f"gemini-{kwargs.get('model_id', '3-pro-image-preview')}"
        
        elif generator_type == "placeholder":
            generator = PlaceholderGenerator()
            name = "placeholder"
        
        else:
            raise ValueError(
                f"Unknown image generator type: {generator_type}. "
                f"Supported: gemini, placeholder"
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

