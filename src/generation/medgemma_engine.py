"""Unified inference engine for google/medgemma-2-26B-A4B-it (Gemma 4 26B MoE, 4B active).

Hardware-adaptive loading:
- High-VRAM GPUs (>=65 GB, e.g., Colab Pro G4 96 GB / A100 80 GB): native BF16 via Hugging Face `transformers`.
- Constrained GPUs (<65 GB, e.g., L4 24 GB / T4 15 GB): automatic `llama.cpp` (`llama-server`) multimodal GGUF
  backend using official `medgemma-2-26B-A4B-it` GGUF weights + `mmproj` vision projector, cleanly quantizing
  the fused 3D `Gemma4TextExperts` MoE tensors that `bitsandbytes` cannot quantize.
"""

from __future__ import annotations

import atexit
import base64
import gc
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image

from src.retrieval.base import load_pil_rgb

THOUGHT_TAG_PATTERNS = [
    re.compile(r"<\|thought\|>.*?<\|/thought\|>", re.DOTALL),
    re.compile(r"<thought>.*?</thought>", re.DOTALL),
    re.compile(r"<unused94>thought.*?<unused95>", re.DOTALL),
]

LLAMA_CPP_RELEASE_TAG = "b13024"
LLAMA_CPP_BIN_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE_TAG}/"
    f"llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
LLAMA_CPP_CUDART_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_RELEASE_TAG}/"
    f"cudart-llama-{LLAMA_CPP_RELEASE_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)


def strip_reasoning_trace(text: str) -> Tuple[str, str]:
    """Separate optional Gemma 4 / MedGemma 2 reasoning trace from the clean final response."""
    reasoning_parts: List[str] = []
    cleaned = text or ""
    for pat in THOUGHT_TAG_PATTERNS:
        matches = pat.findall(cleaned)
        if matches:
            reasoning_parts.extend(matches)
            cleaned = pat.sub("", cleaned)
    cleaned = re.sub(r"<end_of_turn>|<eos>|<\|turn\|>|<turn\|>", "", cleaned).strip()
    return cleaned, "\n".join(reasoning_parts).strip()


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    print(f"[MedGemmaEngine] Downloading {url.split('/')[-1]}...")
    req = urllib.request.Request(url, headers={"User-Agent": "MedRAG/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f, length=1024 * 1024)
    return dest


def _extract_tar_gz(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(out_dir)


def _find_llama_server(root: Path) -> Optional[Path]:
    for p in root.rglob("llama-server"):
        if p.is_file():
            os.chmod(p, 0o755)
            return p
    return None


def _ensure_llama_server() -> Tuple[Path, str]:
    """Download prebuilt Linux CUDA `llama-server` binary if not already cached."""
    bin_root = Path("/tmp/llama_cpp_bin")
    server_bin = _find_llama_server(bin_root)
    if server_bin is None:
        tar_path = Path("/tmp/llama_cpp_bin.tar.gz")
        _download_file(LLAMA_CPP_BIN_URL, tar_path)
        _extract_tar_gz(tar_path, bin_root)
        tar_path.unlink(missing_ok=True)
        server_bin = _find_llama_server(bin_root)
        if server_bin is None:
            raise RuntimeError("llama-server binary not found after extracting archive.")

    lib_dirs = [str(server_bin.parent), "/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"]
    env_ld = ":".join(lib_dirs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else []))

    # Check shared library dependencies of BOTH llama-server AND dynamically loaded backends (libggml-cuda.so!)
    targets_to_check = [server_bin] + sorted(bin_root.rglob("libggml-cuda*.so*"))
    missing_cuda_libs = False
    for tgt in targets_to_check:
        probe = subprocess.run(
            ["ldd", str(tgt)],
            env={**os.environ, "LD_LIBRARY_PATH": env_ld},
            capture_output=True,
            text=True,
        )
        if "not found" in probe.stdout:
            missing_cuda_libs = True
            print(f"[MedGemmaEngine] Missing shared libs for {tgt.name}; fetching CUDA 12.8 runtime bundle...", flush=True)
            break

    if missing_cuda_libs:
        cudart_tar = Path("/tmp/llama_cudart.tar.gz")
        _download_file(LLAMA_CPP_CUDART_URL, cudart_tar)
        _extract_tar_gz(cudart_tar, server_bin.parent)
        cudart_tar.unlink(missing_ok=True)
        for so in bin_root.rglob("*.so*"):
            d = str(so.parent)
            if d not in lib_dirs:
                lib_dirs.append(d)
        env_ld = ":".join(lib_dirs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else []))

    # Verify CUDA backend is actually visible to llama-server (prevent silent CPU fallback!)
    dev_probe = subprocess.run(
        [str(server_bin), "--list-devices"],
        env={**os.environ, "LD_LIBRARY_PATH": env_ld},
        capture_output=True,
        text=True,
    )
    dev_out = (dev_probe.stdout + "\n" + dev_probe.stderr).strip()
    print(f"[MedGemmaEngine] llama-server --list-devices:\n{dev_out}", flush=True)
    if torch.cuda.is_available() and "CUDA" not in dev_out:
        # Force-fetch cudart bundle if CUDA still wasn't detected
        cudart_tar = Path("/tmp/llama_cudart.tar.gz")
        _download_file(LLAMA_CPP_CUDART_URL, cudart_tar)
        _extract_tar_gz(cudart_tar, server_bin.parent)
        cudart_tar.unlink(missing_ok=True)
        for so in bin_root.rglob("*.so*"):
            d = str(so.parent)
            if d not in lib_dirs:
                lib_dirs.append(d)
        env_ld = ":".join(lib_dirs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else []))
        dev_probe2 = subprocess.run(
            [str(server_bin), "--list-devices"],
            env={**os.environ, "LD_LIBRARY_PATH": env_ld},
            capture_output=True,
            text=True,
        )
        print(f"[MedGemmaEngine] llama-server --list-devices (after cudart):\n{(dev_probe2.stdout + dev_probe2.stderr).strip()}", flush=True)

    return server_bin, env_ld


def _pil_to_data_uri(pil_img: Image.Image, max_image_size: int = 512) -> str:
    img = pil_img.convert("RGB")
    if max(img.size) > max_image_size:
        img = img.copy()
        img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class MedGemmaEngine:
    """Wrapper around `google/medgemma-2-26B-A4B-it` supporting multimodal VLM and text-only inference."""

    def __init__(
        self,
        model_id: str = "google/medgemma-2-26B-A4B-it",
        dtype: str = "bfloat16",
        use_4bit: bool = False,
        device_map: str = "auto",
        gguf_port: int = 8099,
    ) -> None:
        self.model_id = model_id
        self.backend = "transformers"
        self._server_proc: Optional[subprocess.Popen] = None
        self._gguf_port = gguf_port
        self.model = None
        self.processor = None
        self.quant_label = "BF16 (Native)"

        use_bf16 = (dtype == "bfloat16") and (
            not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] >= 8
        )
        self.dtype = torch.bfloat16 if use_bf16 else torch.float16

        total_vram_gb = (
            sum(
                torch.cuda.get_device_properties(i).total_memory
                for i in range(torch.cuda.device_count())
            )
            / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )

        # Offload retrievers on <65 GB GPUs so MedGemma gets full VRAM
        if torch.cuda.is_available() and total_vram_gb < 65.0:
            from src.retrieval.base import offload_all_retrievers_to_cpu

            n_moved = offload_all_retrievers_to_cpu()
            gc.collect()
            torch.cuda.empty_cache()
            if n_moved:
                print(
                    f"[MedGemmaEngine] Offloaded {n_moved} retriever model(s) to CPU to maximize VRAM for MedGemma-2-26B."
                )

        if use_4bit or (torch.cuda.is_available() and total_vram_gb < 65.0):
            self.backend = "llama_cpp_gguf"
            self.use_4bit = True
            self._init_gguf_backend(total_vram_gb)
            return

        self.use_4bit = False
        self._init_transformers_backend(model_id, device_map)

    def _init_transformers_backend(self, model_id: str, device_map: str) -> None:
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForMultimodalLM as _AutoVLM
        except ImportError:
            from transformers import AutoModelForImageTextToText as _AutoVLM

        print(f"[MedGemmaEngine] Loading {model_id} natively in {self.dtype} via transformers...")
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.model = _AutoVLM.from_pretrained(
            model_id,
            device_map=device_map,
            torch_dtype=self.dtype,
        ).eval()
        self.load_seconds = round(time.perf_counter() - t0, 2)
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            print(f"[MedGemmaEngine] Loaded in {self.load_seconds}s | GPU VRAM allocated: {vram_gb:.2f} GB")

    def _init_gguf_backend(self, total_vram_gb: float) -> None:
        from huggingface_hub import hf_hub_download

        t0 = time.perf_counter()
        print(
            f"[MedGemmaEngine] Detected {total_vram_gb:.1f} GB VRAM (<65 GB needed for BF16 26B MoE); "
            "using official MedGemma-2-26B-A4B-it multimodal GGUF + llama.cpp CUDA backend."
        )

        # Keep large GGUF downloads off /kaggle/working's 19.5 GB quota (use /tmp when on Kaggle)
        gguf_cache_dir = "/tmp/hf_gguf_cache" if Path("/kaggle/working").exists() else None
        free_tmp_gb = shutil.disk_usage("/tmp").free / (1024 ** 3) if Path("/tmp").exists() else 100.0
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

        # Select optimal quantization for detected VRAM + disk headroom
        if total_vram_gb >= 20.0 and free_tmp_gb >= 22.0:
            gguf_repo = "ggml-org/medgemma-2-26B-A4B-it-GGUF"
            gguf_file = "medgemma-2-26B-A4B-it-Q4_K_M.gguf"
            self.quant_label = f"GGUF Q4_K_M (4-bit, {n_gpus}x GPU)"
        else:
            gguf_repo = "unsloth/medgemma-2-26B-A4B-it-GGUF"
            gguf_file = "medgemma-2-26B-A4B-it-UD-Q3_K_M.gguf"
            self.quant_label = f"GGUF UD-Q3_K_M (Unsloth Dynamic 3-bit MoE, {n_gpus}x GPU)"

        mmproj_repo = "ggml-org/medgemma-2-26B-A4B-it-GGUF"
        mmproj_file = "mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf"

        print(
            f"[MedGemmaEngine] Downloading/verifying {gguf_repo}/{gguf_file} "
            f"(free /tmp: {free_tmp_gb:.1f} GB, GPUs: {n_gpus}, total VRAM: {total_vram_gb:.1f} GB)...",
            flush=True,
        )
        model_path = Path(hf_hub_download(repo_id=gguf_repo, filename=gguf_file, cache_dir=gguf_cache_dir))
        print(f"[MedGemmaEngine] Downloading/verifying {mmproj_repo}/{mmproj_file}...", flush=True)
        mmproj_path = Path(hf_hub_download(repo_id=mmproj_repo, filename=mmproj_file, cache_dir=gguf_cache_dir))

        server_bin, env_ld = _ensure_llama_server()

        # On multi-GPU (e.g. Kaggle T4 x2), split layers evenly across both GPUs
        split_args = ["--split-mode", "layer", "--tensor-split", "0.5,0.5"] if n_gpus >= 2 else []
        ctx_len = "4096" if total_vram_gb >= 20.0 else "3072"

        # Explicitly disable Flash Attention on Gemma 4 / MedGemma 2 heterogeneous head_dim (256/512)
        # to avoid Turing (sm_75 T4) kernel stalls; avoid --reasoning-budget 0 (stalls b13024 on Gemma 4).
        # Verify each startup with a live 30s smoke test.
        attempts = [
            ("full-gpu-4k", [*split_args, "-ngl", "99", "-c", ctx_len, "--flash-attn", "off"]),
            ("hybrid-25-4k", [*split_args, "-ngl", "25", "-c", ctx_len, "--flash-attn", "off"]),
            ("hybrid-22-4k", [*split_args, "-ngl", "22", "-c", ctx_len, "--flash-attn", "off"]),
            ("hybrid-18-3k", [*split_args, "-ngl", "18", "-c", "3072", "--flash-attn", "off"]),
        ]

        log_path = Path("/tmp/llama_medgemma_server.log")
        last_err = ""
        for tag, extra_args in attempts:
            self._stop_server()
            cmd = [
                str(server_bin),
                "--model", str(model_path),
                "--mmproj", str(mmproj_path),
                "--host", "127.0.0.1",
                "--port", str(self._gguf_port),
                "-np", "1",
                "--jinja",
                *extra_args,
            ]
            print(f"[MedGemmaEngine] Starting llama-server ({tag}): {' '.join(extra_args)}", flush=True)
            log_f = open(log_path, "w", encoding="utf-8")
            self._server_proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env={**os.environ, "LD_LIBRARY_PATH": env_ld},
            )
            atexit.register(self._stop_server)

            if self._wait_for_server(timeout_sec=180):
                # Live 25-second inference smoke test to guarantee zero kernel hangs
                try:
                    smoke_txt, smoke_lat = self._run_gguf_chat(
                        messages=[{"role": "user", "content": "Reply with OK."}],
                        max_new_tokens=8,
                        temperature=0.0,
                        timeout_sec=30,
                    )
                    self.load_seconds = round(time.perf_counter() - t0, 2)
                    print(
                        f"[MedGemmaEngine] Ready in {self.load_seconds}s | Backend: llama.cpp GGUF ({tag}, {self.quant_label}) "
                        f"| Smoke test: '{smoke_txt[:30]}' ({smoke_lat}s)",
                        flush=True,
                    )
                    return
                except Exception as smoke_exc:
                    print(f"[MedGemmaEngine] {tag} failed live smoke test ({smoke_exc}); retrying fallback...", flush=True)

            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
            last_err = f"Attempt {tag} failed:\n{tail}"
            print(f"[MedGemmaEngine] {tag} failed to become ready; log tail:\n{tail[-500:]}", flush=True)
            self._stop_server()

        raise RuntimeError(f"Failed to start MedGemma llama-server.\n{last_err}")

    def _wait_for_server(self, timeout_sec: int = 180) -> bool:
        url = f"http://127.0.0.1:{self._gguf_port}/health"
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self._server_proc is not None and self._server_proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(url, timeout=3) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            time.sleep(2.0)
        return False

    def _stop_server(self) -> None:
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
                self._server_proc.wait(timeout=8)
            except Exception:
                try:
                    self._server_proc.kill()
                except Exception:
                    pass
            self._server_proc = None

    def _run_gguf_chat(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        timeout_sec: int = 180,
    ) -> Tuple[str, float]:
        t0 = time.perf_counter()

        def _truncate_msgs(msgs: List[Dict[str, Any]], max_chars: int) -> List[Dict[str, Any]]:
            out = []
            for m in msgs:
                c = m.get("content")
                if isinstance(c, str) and len(c) > max_chars:
                    out.append({**m, "content": c[:max_chars] + "\n[truncated for context window]"})
                elif isinstance(c, list):
                    new_parts = []
                    for part in c:
                        if part.get("type") == "text" and len(part.get("text", "")) > max_chars:
                            new_parts.append({**part, "text": part["text"][:max_chars] + "\n[truncated]"})
                        else:
                            new_parts.append(part)
                    out.append({**m, "content": new_parts})
                else:
                    out.append(m)
            return out

        body = None
        last_http_err = None
        for char_limit in (None, 4500, 2600, 1500):
            cur_msgs = messages if char_limit is None else _truncate_msgs(messages, char_limit)
            payload: Dict[str, Any] = {
                "model": "medgemma-2-26B-A4B-it",
                "messages": cur_msgs,
                "max_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "top_p": 0.9 if temperature > 0.0 else 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{self._gguf_port}/v1/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                last_http_err = f"HTTP {exc.code}: {err_body}"
                if exc.code == 400 and char_limit != 1500:
                    print(f"[MedGemmaEngine] HTTP 400 ({err_body[:120]}); retrying with trimmed prompt...", flush=True)
                    continue
                raise RuntimeError(f"llama-server request failed: {last_http_err}") from exc

        if body is None:
            raise RuntimeError(f"llama-server request failed after retries: {last_http_err}")

        choice = body["choices"][0]["message"]
        raw_text = (choice.get("content") or "").strip()
        if not raw_text and choice.get("reasoning_content"):
            raw_text = str(choice["reasoning_content"]).strip()
        clean_text, _ = strip_reasoning_trace(raw_text)
        latency = round(time.perf_counter() - t0, 3)
        return clean_text, latency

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
        if self.backend == "llama_cpp_gguf":
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            text, _ = self._run_gguf_chat(messages, max_new_tokens=max_new_tokens, temperature=temperature)
            return text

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

        if self.backend == "llama_cpp_gguf":
            data_uri = _pil_to_data_uri(pil_img, max_image_size=min(max_image_size, 512))
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ]
            return self._run_gguf_chat(messages, max_new_tokens=max_new_tokens, temperature=temperature)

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
        self._stop_server()
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
