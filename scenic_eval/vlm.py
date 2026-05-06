import base64
import logging
import os
import random
import time
from typing import List, Optional, Set

import torch
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    LlavaForConditionalGeneration,
)
from transformers import (
    pipeline as hf_pipeline,
)

try:
    import huggingface_hub
except ImportError:  # pragma: no cover - optional dependency at runtime
    huggingface_hub = None

# Optional API clients
try:
    from google import genai as google_genai
    from google.genai import types as genai_types
    HAS_GOOGLE_GENAI = True
except ImportError:
    google_genai = None
    genai_types = None
    HAS_GOOGLE_GENAI = False

# Legacy genai import for backward compatibility
try:
    import google.generativeai as genai_legacy
except ImportError:
    genai_legacy = None

try:
    import anthropic
except ImportError:
    anthropic = None


logger = logging.getLogger(__name__)


# =============================================================================
# API Model Support (Gemini, Claude)
# =============================================================================

# Default model mappings for API providers
API_MODEL_DEFAULTS = {
    "gemini": "gemini-2.5-flash",  # Current stable
    "claude": "claude-haiku-4-5-20251015",  # Latest Haiku
    "vllm": "zai-org/GLM-4.6V-Flash",  # Default vLLM-served model
}

# Available API models
API_MODELS = {
    # Gemini models (Google)
    "gemini-2.5-flash": "gemini-2.5-flash",
    "gemini-2.5-flash-lite": "gemini-2.5-flash-lite",
    "gemini-3-flash": "gemini-3-flash-preview",
    "gemini-3-pro": "gemini-3-pro-preview",
    # Claude models (Anthropic)
    "claude-haiku": "claude-haiku-4-5-20251015",
    "claude-haiku-4.5": "claude-haiku-4-5-20251015",
    "claude-sonnet": "claude-sonnet-4-5-20250929",
    "claude-sonnet-4.5": "claude-sonnet-4-5-20250929",
    "claude-opus": "claude-opus-4-5-20251101",
    "claude-opus-4.5": "claude-opus-4-5-20251101",
    # vLLM-served models (OpenAI-compatible HTTP endpoint)
    "glm-4.6v-flash": "zai-org/GLM-4.6V-Flash",
}


def _resolve_api_model(provider: str, model_name: str) -> str:
    """Resolve model name to actual API model ID."""
    # Check if it's an alias
    if model_name in API_MODELS:
        return API_MODELS[model_name]
    # Check if it's already a full model ID
    return model_name


class GeminiAPIManager:
    """Manages Gemini API calls with multiple key rotation and retry logic.

    Features:
    - Random key selection from pool
    - Exponential backoff on rate limit (429) errors
    - Stale key marking after repeated failures
    - Support for Gemini 3 thinking_level parameter
    """

    def __init__(self):
        self.api_keys: Set[str] = set()
        self.stale_keys: Set[str] = set()
        self._clients: dict = {}  # key -> genai.Client

        # Retry configuration
        self.max_retries = 5
        self.base_delay = 1.0  # seconds
        self.max_delay = 30.0  # seconds

    def configure(self, api_keys: Optional[List[str]] = None):
        """Configure with API keys.

        Args:
            api_keys: List of API keys. If None, reads from GOOGLE_API_KEYS env var
                     (comma-separated) or falls back to GOOGLE_API_KEY.
        """
        if api_keys:
            self.api_keys = set(api_keys)
        else:
            # Try GOOGLE_API_KEYS first (comma-separated), then GOOGLE_API_KEY
            keys_str = os.environ.get("GOOGLE_API_KEYS", "")
            if keys_str:
                self.api_keys = set(k.strip() for k in keys_str.split(",") if k.strip())
            else:
                single_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
                if single_key:
                    self.api_keys = {single_key}

        if not self.api_keys:
            raise EnvironmentError(
                "No Gemini API keys found. Set GOOGLE_API_KEYS (comma-separated) "
                "or GOOGLE_API_KEY environment variable."
            )

        self.stale_keys = set()
        logger.info(f"GeminiAPIManager configured with {len(self.api_keys)} API key(s)")

    def _get_client(self, api_key: str):
        """Get or create a genai.Client for the given API key."""
        if api_key not in self._clients:
            self._clients[api_key] = google_genai.Client(api_key=api_key)
        return self._clients[api_key]

    def _get_available_key(self) -> str:
        """Get a random available (non-stale) API key."""
        available = self.api_keys - self.stale_keys
        if not available:
            raise RuntimeError(
                f"All {len(self.api_keys)} Gemini API keys are exhausted/stale. "
                "Add more keys or wait for rate limits to reset."
            )
        return random.choice(list(available))

    def infer(
        self,
        model_id: str,
        prompt: str,
        image_path: str,
        max_new_tokens: int = 150,
        temperature: float = 1.0,
        thinking_level: str = "minimal",
    ) -> str:
        """Run inference with automatic retry and key rotation.

        Args:
            model_id: Gemini model ID (e.g., "gemini-3-flash-preview")
            prompt: Text prompt
            image_path: Path to image file
            max_new_tokens: Max output tokens
            temperature: Sampling temperature (Gemini 3 recommends 1.0)
            thinking_level: Thinking level for Gemini 3 ("minimal", "low", "medium", "high")

        Returns:
            Generated text response
        """
        if not HAS_GOOGLE_GENAI:
            raise ImportError(
                "google-genai not installed. Run: pip install --upgrade google-genai"
            )

        if not self.api_keys:
            self.configure()

        # Read image bytes
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        # Determine mime type
        ext = image_path.lower().split(".")[-1]
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif"}
        mime_type = mime_map.get(ext, "image/png")

        return self._infer_with_retry(
            model_id, prompt, image_bytes, mime_type,
            max_new_tokens, temperature, thinking_level
        )

    def _infer_with_retry(
        self,
        model_id: str,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        max_new_tokens: int,
        temperature: float,
        thinking_level: str,
    ) -> str:
        """Internal method with retry logic."""
        api_key = self._get_available_key()
        call_start = time.time()
        total_retry_delay = 0.0

        for attempt in range(self.max_retries):
            try:
                api_start = time.time()
                result = self._call_api(
                    api_key, model_id, prompt, image_bytes, mime_type,
                    max_new_tokens, temperature, thinking_level
                )
                api_time = time.time() - api_start
                total_time = time.time() - call_start

                # Log timing details
                logger.info(
                    f"[GEMINI] OK: api_time={api_time:.2f}s, total={total_time:.2f}s, "
                    f"retries={attempt}, retry_delay={total_retry_delay:.1f}s, "
                    f"key={api_key[:8]}..."
                )
                return result

            except Exception as e:
                error_str = str(e).lower()

                # Check for rate limit or quota errors
                is_rate_limit = any(x in error_str for x in [
                    "429", "rate limit", "quota", "resource exhausted",
                    "too many requests", "overloaded"
                ])

                if is_rate_limit:
                    delay = min(self.base_delay * (2 ** attempt), self.max_delay)
                    total_retry_delay += delay
                    logger.warning(
                        f"[GEMINI RETRY] rate_limit key={api_key[:8]}..., "
                        f"attempt={attempt+1}/{self.max_retries}, delay={delay:.1f}s, "
                        f"error={str(e)[:100]}"
                    )
                    time.sleep(delay)
                else:
                    # Non-rate-limit error - log and retry once
                    logger.error(f"[GEMINI ERROR] {e}")
                    if attempt == 0:
                        time.sleep(1)
                        total_retry_delay += 1.0
                        continue
                    raise

        # All retries exhausted - mark key as stale and try another
        total_time = time.time() - call_start
        logger.warning(
            f"[GEMINI STALE] key={api_key[:8]}... marked stale after {self.max_retries} failures, "
            f"total_time={total_time:.1f}s, retry_delay={total_retry_delay:.1f}s"
        )
        self.stale_keys.add(api_key)

        # Recursive call with different key
        return self._infer_with_retry(
            model_id, prompt, image_bytes, mime_type,
            max_new_tokens, temperature, thinking_level
        )

    def _call_api(
        self,
        api_key: str,
        model_id: str,
        prompt: str,
        image_bytes: bytes,
        mime_type: str,
        max_new_tokens: int,
        temperature: float,
        thinking_level: str,
    ) -> str:
        """Make actual API call."""
        client = self._get_client(api_key)

        # Build config with thinking level for Gemini 3 models
        config_kwargs = {
            "max_output_tokens": max_new_tokens,
            "temperature": temperature,
        }

        # Add thinking config for Gemini 3 models
        if "gemini-3" in model_id:
            config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                thinking_level=thinking_level
            )

        response = client.models.generate_content(
            model=model_id,
            contents=[
                genai_types.Content(
                    parts=[
                        genai_types.Part(text=prompt),
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                mime_type=mime_type,
                                data=image_bytes,
                            )
                        ),
                    ]
                )
            ],
            config=genai_types.GenerateContentConfig(**config_kwargs),
        )

        return response.text.strip() if response.text else ""


# Singleton instance for Gemini API
_gemini_manager: Optional[GeminiAPIManager] = None

def get_gemini_manager() -> GeminiAPIManager:
    """Get singleton GeminiAPIManager instance."""
    global _gemini_manager
    if _gemini_manager is None:
        _gemini_manager = GeminiAPIManager()
    return _gemini_manager


class APIVLMManager:
    """Manager for API-based VLM inference (Gemini, Claude)."""

    def __init__(self):
        self.provider: Optional[str] = None
        self.model_id: Optional[str] = None
        self._gemini_manager: Optional[GeminiAPIManager] = None
        self._anthropic_client = None

    def _ensure_gemini(self):
        """Ensure Gemini API manager is configured."""
        if self._gemini_manager is None:
            self._gemini_manager = get_gemini_manager()
            self._gemini_manager.configure()

    def _ensure_anthropic(self):
        """Ensure Anthropic client is initialized."""
        if anthropic is None:
            raise ImportError("anthropic not installed. Run: pip install anthropic")
        if self._anthropic_client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise EnvironmentError("ANTHROPIC_API_KEY environment variable required for Claude")
            self._anthropic_client = anthropic.Anthropic(api_key=api_key)

    def load(self, name: str, **kwargs):
        """Load/configure an API model.

        Args:
            name: Model name in format "provider:model" e.g., "gemini:gemini-2.5-flash"
        """
        if ":" not in name:
            raise ValueError(f"API model name must be in format 'provider:model', got: {name}")

        provider, model_name = name.split(":", 1)
        provider = provider.lower()

        if provider not in ("gemini", "claude", "bedrock", "vllm"):
            raise ValueError(
                f"Unknown API provider: {provider}. Supported: gemini, claude, bedrock, vllm"
            )

        # Use default model if none specified
        if not model_name:
            model_name = API_MODEL_DEFAULTS[provider]

        self.provider = provider
        self.model_id = _resolve_api_model(provider, model_name)

        # Validate API access
        if provider == "gemini":
            self._ensure_gemini()
        elif provider == "claude":
            self._ensure_anthropic()
        elif provider == "bedrock":
            self._ensure_bedrock()
        elif provider == "vllm":
            self._ensure_vllm()

        logger.info(f"Configured API model: {provider}:{self.model_id}")

    def unload(self):
        """Reset API configuration."""
        self.provider = None
        self.model_id = None

    def infer_image(
        self,
        prompt: str,
        image_path: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        thinking_level: str = "minimal",
        **kwargs,
    ) -> str:
        """Run inference using API.

        Args:
            prompt: Text prompt for the model
            image_path: Path to image file
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0 = deterministic)
            thinking_level: For Gemini 3 models ("minimal", "low", "medium", "high")

        Returns:
            Generated text response
        """
        if self.provider is None:
            raise RuntimeError("API model not configured. Call load() first.")

        if self.provider == "gemini":
            return self._infer_gemini(prompt, image_path, max_new_tokens, temperature, thinking_level)
        elif self.provider == "claude":
            return self._infer_claude(prompt, image_path, max_new_tokens, temperature)
        elif self.provider == "bedrock":
            return self._infer_bedrock(prompt, image_path, max_new_tokens, temperature)
        elif self.provider == "vllm":
            return self._infer_vllm(prompt, image_path, max_new_tokens, temperature)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def _infer_gemini(
        self,
        prompt: str,
        image_path: str,
        max_new_tokens: int,
        temperature: float,
        thinking_level: str = "minimal",
    ) -> str:
        """Inference using Google Gemini API with retry and key rotation."""
        self._ensure_gemini()

        return self._gemini_manager.infer(
            model_id=self.model_id,
            prompt=prompt,
            image_path=image_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            thinking_level=thinking_level,
        )

    def _infer_claude(self, prompt: str, image_path: str, max_new_tokens: int, temperature: float) -> str:
        """Inference using Anthropic Claude API."""
        self._ensure_anthropic()

        # Read and encode image
        with open(image_path, "rb") as f:
            image_data = base64.standard_b64encode(f.read()).decode("utf-8")

        # Determine media type
        ext = image_path.lower().split(".")[-1]
        media_type_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "webp": "image/webp"}
        media_type = media_type_map.get(ext, "image/png")

        # Create message
        message = self._anthropic_client.messages.create(
            model=self.model_id,
            max_tokens=max_new_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_data,
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt,
                        },
                    ],
                }
            ],
        )

        return message.content[0].text.strip()

    def _ensure_bedrock(self):
        """Ensure Bedrock bearer token is available."""
        if not hasattr(self, "_bedrock_token") or self._bedrock_token is None:
            token = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
            if not token:
                raise EnvironmentError("AWS_BEARER_TOKEN_BEDROCK environment variable required for Bedrock")
            self._bedrock_token = token.replace("\n", "").replace("\r", "").strip()
            self._bedrock_region = os.environ.get("AWS_BEDROCK_REGION", "us-east-1")
            self._bedrock_endpoint = f"https://bedrock-runtime.{self._bedrock_region}.amazonaws.com"

    def _infer_bedrock(self, prompt: str, image_path: str, max_new_tokens: int, temperature: float) -> str:
        """Inference using AWS Bedrock Converse REST API with bearer token."""
        import requests as http_requests

        self._ensure_bedrock()

        # Read and encode image
        with open(image_path, "rb") as f:
            image_b64 = base64.standard_b64encode(f.read()).decode("utf-8")

        ext = image_path.lower().split(".")[-1]
        fmt = "jpeg" if ext == "jpg" else ext

        url = f"{self._bedrock_endpoint}/model/{self.model_id}/converse"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._bedrock_token}",
        }
        payload = {
            "messages": [{
                "role": "user",
                "content": [
                    {"text": prompt},
                    {"image": {"format": fmt, "source": {"bytes": image_b64}}},
                ],
            }],
            "inferenceConfig": {"maxTokens": max_new_tokens, "temperature": temperature},
        }

        # Retry with exponential backoff (match Gemini pattern)
        for attempt in range(3):
            try:
                resp = http_requests.post(url, json=payload, headers=headers, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                return data["output"]["message"]["content"][0]["text"].strip()
            except Exception as e:
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning(f"Bedrock attempt {attempt + 1} failed: {e}. Retrying in {wait}s...")
                    import time
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"Bedrock API failed after 3 attempts: {e}") from e

    def _ensure_vllm(self):
        """Resolve vLLM server URL and fail fast if it is unreachable."""
        import requests as http_requests

        if not hasattr(self, "_vllm_server_url") or self._vllm_server_url is None:
            self._vllm_server_url = os.environ.get(
                "VLLM_SERVER_URL", "http://localhost:18080"
            ).rstrip("/")
            try:
                resp = http_requests.get(f"{self._vllm_server_url}/health", timeout=5)
                resp.raise_for_status()
            except Exception as e:
                raise EnvironmentError(
                    f"vLLM server not reachable at {self._vllm_server_url}: {e}. "
                    f"Start it with `python -m vllm.entrypoints.openai.api_server "
                    f"--model {self.model_id} --port 18080 --trust-remote-code`, "
                    f"or set VLLM_SERVER_URL."
                ) from e

    def _infer_vllm(self, prompt: str, image_path: str, max_new_tokens: int, temperature: float) -> str:
        """Inference against a vLLM OpenAI-compatible chat-completions endpoint."""
        import requests as http_requests

        self._ensure_vllm()

        with open(image_path, "rb") as f:
            image_b64 = base64.standard_b64encode(f.read()).decode("utf-8")

        ext = image_path.lower().rsplit(".", 1)[-1]
        mime = "jpeg" if ext == "jpg" else ext
        data_url = f"data:image/{mime};base64,{image_b64}"

        payload = {
            "model": self.model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
        }

        for attempt in range(3):
            try:
                resp = http_requests.post(
                    f"{self._vllm_server_url}/v1/chat/completions",
                    json=payload,
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception as e:
                if attempt < 2:
                    wait = 2 ** attempt
                    logger.warning(f"vLLM attempt {attempt + 1} failed: {e}. Retrying in {wait}s...")
                    import time
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"vLLM API failed after 3 attempts: {e}") from e


def _get_quantization_config(quantization: str, device: str):
    """Get BitsAndBytesConfig for quantization."""
    if not device.startswith("cuda"):
        return None, torch.float32

    if quantization == "int8":
        return BitsAndBytesConfig(load_in_8bit=True), None
    elif quantization == "int4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,  # Extra memory savings
            bnb_4bit_quant_type="nf4",  # Better quality quantization
        ), None
    else:  # fp16
        return None, torch.float16

def _is_llava(name: str) -> bool:
    n = name.lower()
    return "llava" in n


def _is_qwen_vl(name: str) -> bool:
    n = name.lower()
    return "qwen" in n and "vl" in n


def _is_qwen3_vl(name: str) -> bool:
    """Check for Qwen3-VL specifically."""
    n = name.lower()
    return "qwen3-vl" in n or "qwen/qwen3-vl" in n


def _is_qwen25_vl(name: str) -> bool:
    """Check for Qwen2.5-VL specifically."""
    n = name.lower()
    return "qwen2.5-vl" in n or "qwen/qwen2.5-vl" in n


def _is_phi3_vision(name: str) -> bool:
    n = name.lower()
    return "phi-3" in n and "vision" in n


def _is_gemma_vision(name: str) -> bool:
    n = name.lower()
    return "gemma-3" in n and "-it" in n


def _is_llama_vision(name: str) -> bool:
    """Check for Llama 3.2 Vision models."""
    n = name.lower()
    return "llama" in n and ("vision" in n or "11b-vision" in n or "90b-vision" in n)


def _is_glm4v(name: str) -> bool:
    """Check for GLM-4V multimodal models."""
    n = name.lower()
    return "glm-4" in n and "v" in n


class VLMManager:
    def __init__(self):
        self.current_name: Optional[str] = None
        self.current_device: Optional[str] = None
        self.current_quantization: Optional[str] = None
        self.processor = None
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self._hf_logged_in = False

    def unload(self):
        self.current_name = None
        self.current_device = None
        self.current_quantization = None
        self.processor = None
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, name: str, cuda_device: int = 0, quantization: str = "fp16"):
        if not name.startswith("hf:"):
            raise ValueError("llm_name must start with 'hf:' for Hugging Face models")
        model_id = name.split(":", 1)[1]

        dev = f"cuda:{cuda_device}" if torch.cuda.is_available() else "cpu"

        # Check if already loaded with same config
        if (
            self.current_name == model_id
            and self.current_device == dev
            and self.current_quantization == quantization
            and self.model is not None
        ):
            return

        self.unload()
        logger.info(f"Loading model: {model_id} on {dev} with quantization={quantization}")

        # Get quantization config
        quant_config, dtype = _get_quantization_config(quantization, dev)

        if _is_llava(model_id):
            self._load_llava(model_id, dev, quant_config, dtype)

        elif _is_qwen3_vl(model_id):
            self._load_qwen3_vl(model_id, dev, quant_config, dtype)

        elif _is_qwen25_vl(model_id):
            self._load_qwen25_vl(model_id, dev, quant_config, dtype)

        elif _is_phi3_vision(model_id):
            self._load_phi3_vision(model_id, dev, quant_config, dtype)

        elif _is_gemma_vision(model_id):
            self._load_gemma_vision(model_id, dev, quantization)

        elif _is_llama_vision(model_id):
            self._load_llama_vision(model_id, dev, quant_config, dtype)

        elif _is_glm4v(model_id):
            self._load_glm4v(model_id, dev, quant_config, dtype)

        else:
            # Try default loading method
            self._load_default(model_id, dev, quant_config, dtype)

        self.current_name = model_id
        self.current_device = dev
        self.current_quantization = quantization

    def _load_llava(self, model_id: str, dev: str, quant_config, dtype):
        """Load LLaVA model."""
        model_kwargs = {"device_map": {"": dev}}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        self.processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
        self.model = LlavaForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

    def _load_qwen3_vl(self, model_id: str, dev: str, quant_config, dtype):
        """Load Qwen3-VL model (requires transformers>=4.57.0)."""
        # Try Qwen3VL first, fall back to Qwen2VL for older models
        try:
            from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
            model_cls = Qwen3VLForConditionalGeneration
            logger.info(f"Using Qwen3VLForConditionalGeneration for {model_id}")
        except ImportError:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            model_cls = Qwen2VLForConditionalGeneration
            logger.warning(f"Qwen3VL not available, falling back to Qwen2VL for {model_id}")

        model_kwargs = {"device_map": {"": dev}, "trust_remote_code": True}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = model_cls.from_pretrained(model_id, **model_kwargs)
        self.tokenizer = self.processor.tokenizer

    def _load_qwen25_vl(self, model_id: str, dev: str, quant_config, dtype):
        """Load Qwen2.5-VL model with 4-bit quantization support."""
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

        model_kwargs = {"device_map": {"": dev}, "trust_remote_code": True}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
            logger.info(f"Loading {model_id} with quantization")
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        self.tokenizer = self.processor.tokenizer
        logger.info(f"Loaded Qwen2.5-VL model: {model_id}")

    def _load_phi3_vision(self, model_id: str, dev: str, quant_config, dtype):
        """Load Phi-3 Vision model."""
        model_kwargs = {"trust_remote_code": True}
        if dev.startswith("cuda"):
            model_kwargs["device_map"] = {"": dev}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        if not dev.startswith("cuda"):
            self.model.to(dev)
        self.model.eval()

    def _load_gemma_vision(self, model_id: str, dev: str, quantization: str):
        """Load Gemma 3 Vision model."""
        if huggingface_hub is not None:
            token = os.environ.get("HUGGINGFACE_TOKEN")
            if token and not self._hf_logged_in:
                try:
                    huggingface_hub.login(token=token, add_to_git_credential=False)
                    self._hf_logged_in = True
                except Exception as exc:
                    logger.warning("Failed to login to Hugging Face Hub: %s", exc)

        dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        # Note: pipeline doesn't support quantization_config directly
        # For int8/int4, users should use a different loading approach
        if quantization != "fp16":
            logger.warning(f"Gemma pipeline doesn't support {quantization} quantization, using default")

        self.pipeline = hf_pipeline(
            "image-text-to-text",
            model=model_id,
            device=dev,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        self.model = self.pipeline

    def _load_llama_vision(self, model_id: str, dev: str, quant_config, dtype):
        """Load Llama 3.2 Vision model (requires HF token for gated model)."""
        from transformers import MllamaForConditionalGeneration, AutoProcessor

        if huggingface_hub is not None:
            token = os.environ.get("HUGGINGFACE_TOKEN")
            if token and not self._hf_logged_in:
                try:
                    huggingface_hub.login(token=token, add_to_git_credential=False)
                    self._hf_logged_in = True
                except Exception as exc:
                    logger.warning("Failed to login to Hugging Face Hub: %s", exc)

        model_kwargs = {"device_map": {"": dev}}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = MllamaForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        self.tokenizer = self.processor.tokenizer
        logger.info(f"Loaded Llama Vision model: {model_id}")

    def _load_glm4v(self, model_id: str, dev: str, quant_config, dtype):
        """Load GLM-4V model."""
        from transformers import Glm4vForConditionalGeneration, AutoProcessor

        model_kwargs = {"device_map": {"": dev}, "trust_remote_code": True}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        # Follow model-card guidance: use AutoProcessor for GLM-4.6V.
        self.model = Glm4vForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        # Some transformers builds leave top-level rope_scaling unset while
        # GLM attention expects it; mirror from text_config when available.
        if getattr(self.model.config, "rope_scaling", None) is None:
            text_cfg = getattr(self.model.config, "text_config", None)
            text_rope = getattr(text_cfg, "rope_scaling", None) if text_cfg is not None else None
            if text_rope is not None:
                self.model.config.rope_scaling = text_rope
                logger.info("Patched GLM-4V rope_scaling from text_config: %s", text_rope)
        logger.info(f"Loaded GLM-4V model: {model_id}")

    def _load_default(self, model_id: str, dev: str, quant_config, dtype):
        """Try default loading method for unknown models."""
        logger.warning(f"Unknown model type '{model_id}', trying default AutoModel loading")

        model_kwargs = {"trust_remote_code": True}
        if dev.startswith("cuda"):
            model_kwargs["device_map"] = {"": dev}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        try:
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if not dev.startswith("cuda"):
                self.model.to(dev)
            self.model.eval()
        except Exception as exc:
            logger.error(f"Failed to load model {model_id} with default method: {exc}")
            raise ValueError(
                f"Failed to load model '{model_id}'. Supported models: LLaVA, Phi-3 Vision, "
                f"Gemma 3, Qwen2.5-VL, Qwen3-VL, GLM-4V. Error: {exc}"
            ) from exc

    @torch.inference_mode()
    def infer_image(
        self,
        prompt: str,
        image_path: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 50,
    ) -> str:
        if self.model is None:
            raise RuntimeError("VLM not loaded")

        image = Image.open(image_path).convert("RGB")

        # Determine sampling parameters
        do_sample = temperature > 0
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_k"] = top_k

        if _is_llava(self.current_name):
            return self._infer_llava(prompt, image, gen_kwargs)

        if _is_qwen3_vl(self.current_name):
            return self._infer_qwen3_vl(prompt, image, gen_kwargs)

        if _is_qwen25_vl(self.current_name):
            # Qwen2.5-VL uses same inference pattern as Qwen3-VL
            return self._infer_qwen3_vl(prompt, image, gen_kwargs)

        if _is_phi3_vision(self.current_name):
            return self._infer_phi3_vision(prompt, image, gen_kwargs)

        if _is_gemma_vision(self.current_name):
            return self._infer_gemma_vision(prompt, image_path, gen_kwargs)

        if _is_llama_vision(self.current_name):
            return self._infer_llama_vision(prompt, image, gen_kwargs)

        if _is_glm4v(self.current_name):
            return self._infer_glm4v(prompt, image, gen_kwargs)

        # Try default inference for unknown models
        return self._infer_default(prompt, image, gen_kwargs)

    def _infer_llava(self, prompt: str, image, gen_kwargs: dict) -> str:
        """Inference for LLaVA models."""
        if self.processor is None:
            raise RuntimeError("LLaVA processor not initialised")
        proc = self.processor
        inputs = proc(text=prompt, images=[image], return_tensors="pt").to(
            self.current_device
        )
        out = self.model.generate(**inputs, **gen_kwargs)
        text = proc.batch_decode(out, skip_special_tokens=True)[0]
        return text

    def _infer_qwen3_vl(self, prompt: str, image, gen_kwargs: dict) -> str:
        """Inference for Qwen3-VL models."""
        if self.processor is None:
            raise RuntimeError("Qwen3-VL processor not initialised")

        # Qwen3-VL uses chat format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Apply chat template
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Process inputs
        inputs = self.processor(
            text=[text_prompt],
            images=[image],
            return_tensors="pt",
            padding=True,
        ).to(self.current_device)

        out = self.model.generate(**inputs, **gen_kwargs)

        # Decode only the generated tokens
        generated_ids = out[:, inputs.input_ids.shape[1]:]
        text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return text.strip()

    def _infer_phi3_vision(self, prompt: str, image, gen_kwargs: dict) -> str:
        """Inference for Phi-3 Vision models."""
        if self.processor is None:
            raise RuntimeError("Phi-3 processor not initialised")
        if self.tokenizer is None:
            raise RuntimeError("Phi-3 tokenizer not initialised")
        proc = self.processor
        tokenizer = self.tokenizer
        # Phi-3 Vision expects image placeholder as string in content
        messages = [
            {
                "role": "user",
                "content": f"<|image_1|>\n{prompt}",
            }
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = proc(images=image, text=prompt_text, return_tensors="pt").to(
            self.current_device
        )
        out = self.model.generate(**inputs, **gen_kwargs)
        text = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
        return text.strip()

    def _infer_gemma_vision(self, prompt: str, image_path: str, gen_kwargs: dict) -> str:
        """Inference for Gemma 3 Vision models."""
        if self.pipeline is None:
            raise RuntimeError("Gemma pipeline not initialised")
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are a helpful assistant."}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        outputs = self.pipeline(text=messages, **gen_kwargs)
        generated = outputs[0].get("generated_text", "") if outputs else ""
        if isinstance(generated, list) and generated:
            last_entry = generated[-1]
            content = (
                last_entry.get("content")
                if isinstance(last_entry, dict)
                else last_entry
            )
        else:
            content = generated
        if isinstance(content, list):
            parts = []
            for segment in content:
                if isinstance(segment, dict):
                    text_val = segment.get("text")
                    if isinstance(text_val, str):
                        parts.append(text_val)
            return " ".join(parts).strip()
        if isinstance(content, dict):
            text_val = content.get("text")
            if isinstance(text_val, str):
                return text_val.strip()
        if isinstance(content, str):
            return content.strip()
        return str(content)

    def _infer_llama_vision(self, prompt: str, image, gen_kwargs: dict) -> str:
        """Inference for Llama 3.2 Vision models."""
        if self.processor is None:
            raise RuntimeError("Llama Vision processor not initialised")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text_prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self.processor(
            images=[image], text=text_prompt, return_tensors="pt"
        ).to(self.current_device)

        out = self.model.generate(**inputs, **gen_kwargs)
        generated_ids = out[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

    def _infer_glm4v(self, prompt: str, image, gen_kwargs: dict) -> str:
        """Inference for GLM-4V models."""
        if self.processor is None:
            raise RuntimeError("GLM-4V processor not initialised")

        # Follow HF model-card path for GLM-4.6V (chat template -> generate -> decode suffix).
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.current_device)
        inputs.pop("token_type_ids", None)

        out = self.model.generate(**inputs, **gen_kwargs)
        generated_ids = out[0][inputs["input_ids"].shape[1]:]
        if hasattr(self.processor, "decode"):
            text = self.processor.decode(generated_ids, skip_special_tokens=True)
        else:
            text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        # Strip <think>...</think> reasoning blocks — keep only the answer after thinking.
        import re as _re
        text = _re.sub(r'<think>.*?</think>', '', text, flags=_re.DOTALL).strip()
        return text

    def _infer_default(self, prompt: str, image, gen_kwargs: dict) -> str:
        """Default inference for unknown models."""
        if self.processor is None or self.tokenizer is None:
            raise RuntimeError("Model processor/tokenizer not initialised")

        # Try generic approach
        try:
            inputs = self.processor(
                text=prompt, images=[image], return_tensors="pt"
            ).to(self.current_device)
            out = self.model.generate(**inputs, **gen_kwargs)
            text = self.tokenizer.batch_decode(out, skip_special_tokens=True)[0]
            return text.strip()
        except Exception as exc:
            raise RuntimeError(f"Inference failed for model {self.current_name}: {exc}") from exc


# =============================================================================
# Unified VLM Interface
# =============================================================================

def is_api_model(name: str) -> bool:
    """Check if model name refers to an API-based model."""
    prefix = name.split(":")[0].lower() if ":" in name else ""
    return prefix in ("gemini", "claude", "bedrock", "vllm")


def is_hf_model(name: str) -> bool:
    """Check if model name refers to a HuggingFace model."""
    return name.startswith("hf:")


class UnifiedVLM:
    """Unified interface for both HuggingFace and API-based VLMs.

    Usage:
        vlm = UnifiedVLM()
        vlm.load("gemini:gemini-2.5-flash")  # API model
        vlm.load("claude:claude-haiku-4.5")  # API model
        vlm.load("hf:google/gemma-3-4b-it")  # Local HF model

        response = vlm.infer_image(prompt, image_path)
    """

    def __init__(self):
        self._hf_manager: Optional[VLMManager] = None
        self._api_manager: Optional[APIVLMManager] = None
        self._current_type: Optional[str] = None  # "hf" or "api"
        self.current_name: Optional[str] = None

    def load(self, name: str, cuda_device: int = 0, quantization: str = "fp16"):
        """Load a model (either HF or API).

        Args:
            name: Model identifier:
                - "hf:model/name" for HuggingFace models
                - "gemini:model-name" for Google Gemini
                - "claude:model-name" for Anthropic Claude
            cuda_device: GPU device for HF models (ignored for API)
            quantization: Quantization for HF models (ignored for API)
        """
        if is_api_model(name):
            # Unload HF model if loaded
            if self._hf_manager is not None:
                self._hf_manager.unload()
                self._hf_manager = None

            if self._api_manager is None:
                self._api_manager = APIVLMManager()
            self._api_manager.load(name)
            self._current_type = "api"

        elif is_hf_model(name):
            # Unload API model if loaded
            if self._api_manager is not None:
                self._api_manager.unload()
                self._api_manager = None

            if self._hf_manager is None:
                self._hf_manager = VLMManager()
            self._hf_manager.load(name, cuda_device=cuda_device, quantization=quantization)
            self._current_type = "hf"

        else:
            raise ValueError(
                f"Unknown model format: {name}. "
                "Use 'hf:model/name' for HuggingFace, 'gemini:model' or 'claude:model' for APIs"
            )

        self.current_name = name

    def unload(self):
        """Unload current model."""
        if self._hf_manager is not None:
            self._hf_manager.unload()
        if self._api_manager is not None:
            self._api_manager.unload()
        self._current_type = None
        self.current_name = None

    def infer_image(
        self,
        prompt: str,
        image_path: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        thinking_level: str = "minimal",
        **kwargs,
    ) -> str:
        """Run inference on an image.

        Args:
            prompt: Text prompt
            image_path: Path to image file
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            thinking_level: For Gemini 3 models ("minimal", "low", "medium", "high")

        Returns:
            Generated text response
        """
        if self._current_type == "api":
            return self._api_manager.infer_image(
                prompt, image_path,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                thinking_level=thinking_level,
            )
        elif self._current_type == "hf":
            return self._hf_manager.infer_image(
                prompt, image_path, max_new_tokens=max_new_tokens, temperature=temperature, **kwargs
            )
        else:
            raise RuntimeError("No model loaded. Call load() first.")
