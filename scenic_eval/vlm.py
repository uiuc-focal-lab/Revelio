import logging
import os
from typing import Optional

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


logger = logging.getLogger(__name__)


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


def _is_phi3_vision(name: str) -> bool:
    n = name.lower()
    return "phi-3" in n and "vision" in n


def _is_gemma_vision(name: str) -> bool:
    n = name.lower()
    return "gemma-3" in n and "-it" in n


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

        elif _is_phi3_vision(model_id):
            self._load_phi3_vision(model_id, dev, quant_config, dtype)

        elif _is_gemma_vision(model_id):
            self._load_gemma_vision(model_id, dev, quantization)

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
        """Load Qwen3-VL model."""
        from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor

        model_kwargs = {"device_map": {"": dev}, "trust_remote_code": True}
        if quant_config:
            model_kwargs["quantization_config"] = quant_config
        elif dtype:
            model_kwargs["torch_dtype"] = dtype

        self.processor = Qwen2VLProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        self.tokenizer = self.processor.tokenizer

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
                f"Gemma 3, Qwen3-VL. Error: {exc}"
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

        if _is_phi3_vision(self.current_name):
            return self._infer_phi3_vision(prompt, image, gen_kwargs)

        if _is_gemma_vision(self.current_name):
            return self._infer_gemma_vision(prompt, image_path, gen_kwargs)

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
