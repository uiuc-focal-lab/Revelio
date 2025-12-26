import logging
import os
from typing import Optional

import torch
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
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

def _is_llava(name: str) -> bool:
    n = name.lower()
    return "llava" in n


def _is_qwen_vl(name: str) -> bool:
    n = name.lower()
    return "qwen" in n and "vl" in n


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
        self.processor = None
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self._hf_logged_in = False

    def unload(self):
        self.current_name = None
        self.current_device = None
        self.processor = None
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, name: str, cuda_device: int = 0):
        if not name.startswith("hf:"):
            raise ValueError("llm_name must start with 'hf:' for Hugging Face models")
        model_id = name.split(":", 1)[1]

        dev = f"cuda:{cuda_device}" if torch.cuda.is_available() else "cpu"
        if (
            self.current_name == model_id
            and self.current_device == dev
            and self.model is not None
        ):
            return

        self.unload()

        if dev.startswith("cuda"):
            dtype = torch.float16
        else:
            dtype = torch.float32

        if _is_llava(model_id):
            self.processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map={"": dev},
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)

        elif _is_phi3_vision(model_id):
            model_kwargs = {
                "torch_dtype": dtype,
                "trust_remote_code": True,
            }
            if dev.startswith("cuda"):
                model_kwargs["device_map"] = {"": dev}
            self.processor = AutoProcessor.from_pretrained(
                model_id, trust_remote_code=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            if not dev.startswith("cuda"):
                self.model.to(dev)
            self.model.eval()

        elif _is_gemma_vision(model_id):
            if huggingface_hub is not None:
                token = os.environ.get("HUGGINGFACE_TOKEN")
                if token and not self._hf_logged_in:
                    try:
                        huggingface_hub.login(token=token, add_to_git_credential=False)
                        self._hf_logged_in = True
                    except Exception as exc:  # pragma: no cover - best effort login
                        logger.warning("Failed to login to Hugging Face Hub: %s", exc)
            dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
            self.pipeline = hf_pipeline(
                "image-text-to-text",
                model=model_id,
                device=dev,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            self.model = self.pipeline

        else:
            raise ValueError(
                "Unknown HF VLM family for "
                f"'{model_id}'. Use a supported LLaVA, Phi-3 Vision, or Gemma 3 repo id."
            )

        self.current_name = model_id
        self.current_device = dev

    @torch.inference_mode()
    def infer_image(
        self, prompt: str, image_path: str, max_new_tokens: int = 128
    ) -> str:
        if self.model is None:
            raise RuntimeError("VLM not loaded")

        image = Image.open(image_path).convert("RGB")

        if _is_llava(self.current_name):
            if self.processor is None:
                raise RuntimeError("LLaVA processor not initialised")
            proc = self.processor
            inputs = proc(text=prompt, images=[image], return_tensors="pt").to(
                self.current_device
            )
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            text = proc.batch_decode(out, skip_special_tokens=True)[0]
            return text

        if _is_phi3_vision(self.current_name):
            if self.processor is None:
                raise RuntimeError("Phi-3 processor not initialised")
            if self.tokenizer is None:
                raise RuntimeError("Phi-3 tokenizer not initialised")
            proc = self.processor
            tokenizer = self.tokenizer
            # Phi-3 Vision expects image placeholder as string in content, not as dict
            messages = [
                {
                    "role": "user",
                    "content": f"<|image_1|>\n{prompt}",
                }
            ]
            # Use tokenizer for apply_chat_template, not processor
            prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = proc(images=image, text=prompt_text, return_tensors="pt").to(
                self.current_device
            )
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            text = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
            return text.strip()

        if _is_gemma_vision(self.current_name):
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
            outputs = self.pipeline(text=messages, max_new_tokens=max_new_tokens)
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

        raise ValueError("Unsupported model during inference (should not happen).")
