"""Unified inference engine for google/medgemma-2-26B-A4B-it (Gemma 4 26B MoE, 4B active).

Optimized for Colab Pro G4 GPU (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM) running in
full native BF16 with zero quantization degradation, with optional 4-bit fallback for smaller GPUs.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig

try:
    from transformers import AutoModelForMultimodalLM as _AutoVLM
except ImportError:
    from transformers import AutoModelForImageTextToText as _AutoVLM

from src.retrieval.base import load_pil_rgb

THOUGHT_TAG_PATTERNS = [
    re.compile(r"<\|thought\|>.*?<\|/thought\|>", re.DOTALL),
    re.compile(r"<thought>.*?</thought>", re.DOTALL),
    re.compile(r"<unused94>thought.*?<unused95>", re.DOTALL),
]


def strip_reasoning_trace(text: str) -> Tuple[str, str]:
    """Separate optional Gemma 4 / MedGemma 2 reasoning trace from the clean final response."""
    reasoning_parts: List[str] = []
    cleaned = text
    for pat in THOUGHT_TAG_PATTERNS:
        matches = pat.findall(cleaned)
        if matches:
            reasoning_parts.extend(matches)
            cleaned = pat.sub("", cleaned)
    # Also strip trailing end-of-turn special tokens if decoded
    cleaned = re.sub(r"<end_of_turn>|<eos>|<\|turn\|>|<turn\|>", "", cleaned).strip()
    return cleaned, "\n".join(reasoning_parts).strip()


class MedGemmaEngine:
    """Wrapper around `google/medgemma-2-26B-A4B-it` supporting multimodal VLM and text-only inference."""

    def __init__(
        self,
        model_id: str = "google/medgemma-2-26B-A4B-it",
        dtype: str = "bfloat16",
        use_4bit: bool = False,
        device_map: str = "auto",
    ) -> None:
        self.model_id = model_id
        use_bf16 = (dtype == "bfloat16") and (not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] >= 8)
        self.dtype = torch.bfloat16 if use_bf16 else torch.float16
        if not use_4bit and torch.cuda.is_available():
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_vram_gb < 65.0:
                print(
                    f"[MedGemmaEngine] Detected {total_vram_gb:.1f} GB VRAM (<65 GB needed for BF16 26B); "
                    "auto-enabling 4-bit NF4 quantization for google/medgemma-2-26B-A4B-it."
                )
                use_4bit = True
        self.use_4bit = use_4bit

        print(f"[MedGemmaEngine] Loading {model_id} (dtype={dtype}, 4bit={use_4bit})...")
        t0 = time.perf_counter()

        self.processor = AutoProcessor.from_pretrained(model_id)

        load_kwargs: Dict[str, Any] = {"device_map": device_map}
        if use_4bit:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                import subprocess, sys
                print("[MedGemmaEngine] Installing bitsandbytes for 4-bit NF4 quantization...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"])
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_use_double_quant=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )
            if torch.cuda.is_available():
                import os
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                try:
                    sys_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
                except Exception:
                    sys_ram_gb = 32.0
                if total_vram_gb < 32.0:
                    gpu_cap = max(11, int(total_vram_gb - 2))
                    cpu_cap = max(6, int(sys_ram_gb - 5))
                    load_kwargs["max_memory"] = {0: f"{gpu_cap}GiB", "cpu": f"{cpu_cap}GiB"}
                    load_kwargs["offload_folder"] = "/tmp/medgemma_offload"
                    load_kwargs["offload_state_dict"] = True
                    load_kwargs["low_cpu_mem_usage"] = True
                    print(f"[MedGemmaEngine] Memory budget: GPU={gpu_cap}GiB, CPU={cpu_cap}GiB (total RAM={sys_ram_gb:.1f}GB), disk offload=/tmp/medgemma_offload")
        else:
            load_kwargs["torch_dtype"] = self.dtype

        if torch.cuda.is_available():
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_vram_gb < 65.0:
                import gc
                from src.retrieval.base import offload_all_retrievers_to_cpu
                n_moved = offload_all_retrievers_to_cpu()
                gc.collect()
                torch.cuda.empty_cache()
                if n_moved:
                    print(f"[MedGemmaEngine] Offloaded {n_moved} retriever model(s) to CPU to maximize VRAM for MedGemma-2-26B.")
            torch.cuda.empty_cache()
        self.model = _AutoVLM.from_pretrained(model_id, **load_kwargs).eval()
        self.load_seconds = round(time.perf_counter() - t0, 2)
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            print(f"[MedGemmaEngine] Loaded in {self.load_seconds}s | GPU VRAM allocated: {vram_gb:.2f} GB")

    def _run_messages(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> Tuple[str, float]:
        t0 = time.perf_counter()
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        target_dev = next(self.model.parameters()).device
        inputs = {
            k: (v.to(target_dev) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
        # Cast floating pixel values to model dtype if needed
        if "pixel_values" in inputs and isinstance(inputs["pixel_values"], torch.Tensor):
            if inputs["pixel_values"].is_floating_point():
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype=self.dtype)

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[-1]
        gen_tokens = output_ids[0][prompt_len:]
        raw_text = self.processor.decode(gen_tokens, skip_special_tokens=True)
        clean_text, _ = strip_reasoning_trace(raw_text)
        latency = round(time.perf_counter() - t0, 3)
        return clean_text, latency

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> str:
        """Text-only clinical generation (used for MIMIC-CXR-VQA synthesis & verification)."""
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
        ]
        text, _ = self._run_messages(messages, max_new_tokens=max_new_tokens, temperature=temperature)
        return text

    def generate_multimodal(
        self,
        image: Union[str, Path, Image.Image],
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        max_image_size: int = 768,
    ) -> Tuple[str, float]:
        """Multimodal CXR image + text generation returning `(response_text, latency_sec)`."""
        pil_img = load_pil_rgb(image)
        if max(pil_img.size) > max_image_size:
            pil_img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        return self._run_messages(messages, max_new_tokens=max_new_tokens, temperature=temperature)

    def unload(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
