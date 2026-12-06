"""ColPali (vidore/colpali-v1.3-hf) native Transformers multi-vector late-interaction retriever.

Supports both:
  - Zero-Shot ColPali (`adapter_path=None`)
  - LoRA Fine-Tuned ColPali (`adapter_path="checkpoints/colpali_lora"`)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from PIL import Image
from tqdm.auto import tqdm
from transformers import ColPaliForRetrieval, ColPaliProcessor

from src.retrieval.base import BaseRetriever, RetrievalHit, load_pil_rgb


def batched_maxsim_score(
    query_embs: List[torch.Tensor],
    doc_embs: torch.Tensor,
    doc_chunk_size: int = 256,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Compute exact ColBERT/ColPali late-interaction MaxSim scores between a list of query
    multi-vector tensors `[L_q, D]` and stacked corpus document tensors `[N, L_d, D]`.

    Returns numpy array of shape `[len(query_embs), N]`, length-normalized by query length.
    """
    n_docs = doc_embs.shape[0]
    n_queries = len(query_embs)
    scores = np.zeros((n_queries, n_docs), dtype=np.float32)

    target_dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    for qi, q in enumerate(query_embs):
        q_t = q.to(target_dev, dtype=torch.float32)  # [L_q, D]
        q_len = max(1, q_t.shape[0])
        for start in range(0, n_docs, doc_chunk_size):
            end = min(start + doc_chunk_size, n_docs)
            d_chunk = doc_embs[start:end].to(target_dev, dtype=torch.float32)  # [C, L_d, D]
            # sim: [C, L_q, L_d] -> max over L_d -> mean over L_q
            sim = torch.einsum("qd,cld->cql", q_t, d_chunk)
            maxsim = sim.max(dim=-1).values.sum(dim=-1) / float(q_len)
            scores[qi, start:end] = maxsim.detach().cpu().numpy()

    return scores


class ColPaliRetriever(BaseRetriever):
    """Multi-vector late-interaction vision-document retriever using native HuggingFace ColPali."""

    def __init__(
        self,
        model_id: str = "vidore/colpali-v1.3-hf",
        adapter_path: Optional[Union[str, Path]] = None,
        device: str = "cuda",
        name: str = "ColPali-v1.3",
    ) -> None:
        super().__init__()
        self.name = name
        self.model_id = model_id
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.processor = ColPaliProcessor.from_pretrained(model_id)
        use_bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
        self.model_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if self.device.type == "cuda" else torch.float32)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if self.device.type == "cuda" else 0.0
        load_kwargs = {"device_map": self.device if self.device.type == "cuda" else None}
        if 0 < total_vram_gb < 20.0:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.model_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = self.model_dtype

        base_model = ColPaliForRetrieval.from_pretrained(model_id, **load_kwargs)
        if adapter_path and Path(adapter_path).exists():
            self.model = PeftModel.from_pretrained(base_model, str(adapter_path))
            if not (0 < total_vram_gb < 20.0):
                self.model = self.model.merge_and_unload()
        else:
            self.model = base_model
        self.model.eval()

        # Stacked corpus multi-vector embeddings [N, L_img, 128] (bfloat16 on CPU/GPU)
        self.corpus_image_embs: Optional[torch.Tensor] = None
        # Mean-pooled normalized image embeddings [N, 128] for ultra-fast stage-1 candidate generation
        self.corpus_mean_embs: Optional[np.ndarray] = None
        # Corpus report text multi-vectors (mean-pooled [N, 128]) for fast text-side fusion
        self.corpus_text_mean_embs: Optional[np.ndarray] = None

    def _extract_embeddings(self, outputs: object) -> torch.Tensor:
        if hasattr(outputs, "embeddings"):
            embs = outputs.embeddings
        elif isinstance(outputs, tuple):
            embs = outputs[0]
        else:
            embs = outputs
        return torch.nn.functional.normalize(embs, p=2, dim=-1)

    @torch.inference_mode()
    def encode_images(self, images: List[Union[str, Path, Image.Image]], batch_size: int = 16) -> torch.Tensor:
        chunks = []
        for i in tqdm(range(0, len(images), batch_size), desc=f"{self.name} img", leave=False):
            batch_pil = [load_pil_rgb(x) for x in images[i: i + batch_size]]
            inputs = self.processor(images=batch_pil).to(self.device)
            outputs = self.model(**inputs)
            embs = self._extract_embeddings(outputs).to(dtype=torch.bfloat16).cpu()
            chunks.append(embs)
        return torch.cat(chunks, dim=0)

    @torch.inference_mode()
    def encode_queries(self, texts: List[str], batch_size: int = 32, max_length: int = 192) -> List[torch.Tensor]:
        all_q: List[torch.Tensor] = []
        for i in tqdm(range(0, len(texts), batch_size), desc=f"{self.name} qry", leave=False):
            batch_txt = [t[:1000] for t in texts[i: i + batch_size]]
            inputs = self.processor(text=batch_txt).to(self.device)
            if inputs["input_ids"].shape[1] > max_length:
                inputs["input_ids"] = inputs["input_ids"][:, :max_length]
                inputs["attention_mask"] = inputs["attention_mask"][:, :max_length]
            attn_mask = inputs["attention_mask"]
            outputs = self.model(**inputs)
            embs = self._extract_embeddings(outputs).to(dtype=torch.bfloat16).cpu()
            for b in range(embs.shape[0]):
                valid_len = int(attn_mask[b].sum().item())
                all_q.append(embs[b, :valid_len])
        return all_q

    def index_corpus(self, corpus_df: pd.DataFrame, batch_size: int = 16) -> Dict[str, float]:
        t0 = time.perf_counter()
        self.corpus_df = corpus_df.reset_index(drop=True)
        self.corpus_image_embs = self.encode_images(self.corpus_df["image_path"].tolist(), batch_size=batch_size)

        # Compute L2-normalized mean-pooled image vectors for fast stage-1 retrieval
        mean_img = self.corpus_image_embs.float().mean(dim=1)
        mean_img = torch.nn.functional.normalize(mean_img, p=2, dim=-1)
        self.corpus_mean_embs = mean_img.numpy().astype(np.float32)

        # Also encode corpus reports (mean-pooled) for optional multimodal fusion
        q_list = self.encode_queries(self.corpus_df["report_text"].tolist(), batch_size=batch_size * 2)
        mean_txt = torch.stack([q.float().mean(dim=0) for q in q_list])
        mean_txt = torch.nn.functional.normalize(mean_txt, p=2, dim=-1)
        self.corpus_text_mean_embs = mean_txt.numpy().astype(np.float32)

        elapsed = time.perf_counter() - t0
        mem_mb = (self.corpus_image_embs.element_size() * self.corpus_image_embs.nelement()) / (1024 ** 2)
        return {
            "corpus_size": float(len(self.corpus_df)),
            "tokens_per_image": float(self.corpus_image_embs.shape[1]),
            "embedding_dim": float(self.corpus_image_embs.shape[2]),
            "index_memory_mb": round(mem_mb, 2),
            "index_seconds": round(elapsed, 2),
        }

    def save_index(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "corpus_image_embs": self.corpus_image_embs,
                "corpus_mean_embs": self.corpus_mean_embs,
                "corpus_text_mean_embs": self.corpus_text_mean_embs,
                "corpus_records": self.corpus_df.to_dict(orient="records"),
                "name": self.name,
                "model_id": self.model_id,
                "adapter_path": self.adapter_path,
            },
            path,
        )

    def load_index(self, path: Union[str, Path]) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.corpus_image_embs = payload["corpus_image_embs"]
        self.corpus_mean_embs = payload["corpus_mean_embs"]
        self.corpus_text_mean_embs = payload["corpus_text_mean_embs"]
        self.corpus_df = pd.DataFrame(payload["corpus_records"])

    def retrieve_by_image(self, image: Union[str, Path, Image.Image], top_k: int = 3) -> List[RetrievalHit]:
        """Two-stage exact retrieval: Stage 1 mean-vector shortlist (top-64) -> Stage 2 MaxSim rerank."""
        assert self.corpus_image_embs is not None and self.corpus_mean_embs is not None
        q_img_emb = self.encode_images([image], batch_size=1)[0]  # [L_img, D]
        q_mean = torch.nn.functional.normalize(q_img_emb.float().mean(dim=0, keepdim=True), p=2, dim=-1).numpy()

        # Stage 1: shortlist top-64 candidates via mean-pooled image + report cosine similarity
        s_stage1 = (self.corpus_mean_embs @ q_mean.T).squeeze(-1)
        if self.corpus_text_mean_embs is not None:
            s_stage1 = 0.70 * s_stage1 + 0.30 * (self.corpus_text_mean_embs @ q_mean.T).squeeze(-1)
        cand_k = min(64, len(self.corpus_df))
        cand_idx = np.argsort(-s_stage1)[:cand_k]

        # Stage 2: exact patch-level MaxSim late interaction (stride-4 spatial tokens for speed)
        q_sub = q_img_emb[::4]  # ~256 representative patch tokens
        cand_docs = self.corpus_image_embs[cand_idx]
        rerank_scores = batched_maxsim_score([q_sub], cand_docs, doc_chunk_size=64, device=self.device)[0]

        order = np.argsort(-rerank_scores)[:top_k]
        return [
            self._row_to_hit(cand_idx[o], rank=r + 1, score=float(rerank_scores[o]))
            for r, o in enumerate(order)
        ]

    def retrieve_by_text(self, query_text: str, top_k: int = 3) -> List[RetrievalHit]:
        """Exact full-corpus ColPali late-interaction MaxSim retrieval for text queries."""
        assert self.corpus_image_embs is not None
        q_embs = self.encode_queries([query_text], batch_size=1)
        scores = batched_maxsim_score(q_embs, self.corpus_image_embs, doc_chunk_size=256, device=self.device)[0]
        top_idx = np.argsort(-scores)[:top_k]
        return [self._row_to_hit(idx, rank=r + 1, score=float(scores[idx])) for r, idx in enumerate(top_idx)]

    def retrieve_multimodal(
        self,
        image: Union[str, Path, Image.Image],
        query_text: str,
        top_k: int = 3,
        image_weight: float = 0.6,
        text_weight: float = 0.4,
    ) -> List[RetrievalHit]:
        """Multimodal fusion: query-CXR visual match + exact late-interaction question MaxSim."""
        assert self.corpus_image_embs is not None and self.corpus_mean_embs is not None
        q_img_emb = self.encode_images([image], batch_size=1)[0]
        q_mean = torch.nn.functional.normalize(q_img_emb.float().mean(dim=0, keepdim=True), p=2, dim=-1).numpy()
        s_img = (self.corpus_mean_embs @ q_mean.T).squeeze(-1)

        q_txt_embs = self.encode_queries([query_text], batch_size=1)
        s_txt = batched_maxsim_score(q_txt_embs, self.corpus_image_embs, doc_chunk_size=256, device=self.device)[0]

        # Min-max normalize each channel before fusion so scales align cleanly
        def _norm(arr: np.ndarray) -> np.ndarray:
            span = float(arr.max() - arr.min())
            return (arr - arr.min()) / span if span > 1e-8 else np.zeros_like(arr)

        fused = image_weight * _norm(s_img) + text_weight * _norm(s_txt)
        cand_k = min(32, len(self.corpus_df))
        cand_idx = np.argsort(-fused)[:cand_k]

        # Refine visual component on top-32 with exact patch MaxSim
        q_sub = q_img_emb[::4]
        s_vis_exact = batched_maxsim_score([q_sub], self.corpus_image_embs[cand_idx], doc_chunk_size=32, device=self.device)[0]
        s_txt_sub = s_txt[cand_idx]
        final_scores = image_weight * _norm(s_vis_exact) + text_weight * _norm(s_txt_sub)
        order = np.argsort(-final_scores)[:top_k]

        return [
            self._row_to_hit(cand_idx[o], rank=r + 1, score=float(final_scores[o]))
            for r, o in enumerate(order)
        ]

    def score_text_to_image_matrix(
        self,
        query_texts: List[str],
        target_images: List[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Compute exact N x M ColPali MaxSim matrix for Recall@K / MRR / NDCG evaluation."""
        q_embs = self.encode_queries(query_texts, batch_size=batch_size * 2)
        d_embs = self.encode_images(target_images, batch_size=batch_size)
        return batched_maxsim_score(q_embs, d_embs, doc_chunk_size=128, device=self.device)

    def move_to_cpu(self) -> None:
        self.device = torch.device("cpu")
        if not getattr(self.model, "is_loaded_in_4bit", False):
            self.model = self.model.to(self.device, dtype=torch.float32)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
