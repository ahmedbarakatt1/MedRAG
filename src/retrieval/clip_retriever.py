"""General-domain OpenAI CLIP ViT-L/14-336 + FAISS retriever baseline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import faiss
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPModel, CLIPProcessor

from src.retrieval.base import BaseRetriever, RetrievalHit, load_pil_rgb


class CLIPRetriever(BaseRetriever):
    """General-domain CLIP baseline (ViT-L/14@336) with FAISS inner-product indices."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-large-patch14-336",
        device: str = "cuda",
        name: str = "CLIP-ViT-L/14",
    ) -> None:
        super().__init__()
        self.name = name
        self.model_id = model_id
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device).eval()

        self.image_embeddings: Optional[np.ndarray] = None
        self.text_embeddings: Optional[np.ndarray] = None
        self.image_index: Optional[faiss.IndexFlatIP] = None
        self.text_index: Optional[faiss.IndexFlatIP] = None

    @torch.inference_mode()
    def encode_images(self, images: List[Union[str, Path, Image.Image]], batch_size: int = 32) -> np.ndarray:
        all_embs = []
        for i in tqdm(range(0, len(images), batch_size), desc=f"{self.name} img", leave=False):
            batch_pil = [load_pil_rgb(x) for x in images[i: i + batch_size]]
            inputs = self.processor(images=batch_pil, return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
            all_embs.append(feats.cpu().numpy())
        return np.vstack(all_embs).astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        all_embs = []
        for i in tqdm(range(0, len(texts), batch_size), desc=f"{self.name} txt", leave=False):
            batch_txt = texts[i: i + batch_size]
            inputs = self.processor(
                text=batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)
            feats = self.model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
            all_embs.append(feats.cpu().numpy())
        return np.vstack(all_embs).astype(np.float32)

    def index_corpus(self, corpus_df: pd.DataFrame, batch_size: int = 32) -> Dict[str, float]:
        t0 = time.perf_counter()
        self.corpus_df = corpus_df.reset_index(drop=True)
        self.image_embeddings = self.encode_images(self.corpus_df["image_path"].tolist(), batch_size=batch_size)
        self.text_embeddings = self.encode_texts(self.corpus_df["report_text"].tolist(), batch_size=batch_size * 2)

        dim = self.image_embeddings.shape[1]
        self.image_index = faiss.IndexFlatIP(dim)
        self.image_index.add(self.image_embeddings)

        self.text_index = faiss.IndexFlatIP(dim)
        self.text_index.add(self.text_embeddings)

        elapsed = time.perf_counter() - t0
        return {
            "corpus_size": float(len(self.corpus_df)),
            "embedding_dim": float(dim),
            "index_seconds": round(elapsed, 2),
        }

    def retrieve_by_image(self, image: Union[str, Path, Image.Image], top_k: int = 3) -> List[RetrievalHit]:
        assert self.image_index is not None and self.text_index is not None
        q_img = self.encode_images([image], batch_size=1)
        # Blend image-to-image and cross-modal image-to-report cosine similarity (CXR-RePaiR style)
        img_scores = (self.image_embeddings @ q_img.T).squeeze(-1)
        txt_scores = (self.text_embeddings @ q_img.T).squeeze(-1)
        scores = 0.65 * img_scores + 0.35 * txt_scores
        top_idx = np.argsort(-scores)[:top_k]
        return [self._row_to_hit(idx, rank=r + 1, score=scores[idx]) for r, idx in enumerate(top_idx)]

    def retrieve_by_text(self, query_text: str, top_k: int = 3) -> List[RetrievalHit]:
        assert self.image_index is not None
        q_txt = self.encode_texts([query_text], batch_size=1)
        scores, indices = self.image_index.search(q_txt, top_k)
        return [self._row_to_hit(idx, rank=r + 1, score=sc) for r, (idx, sc) in enumerate(zip(indices[0], scores[0]))]

    def retrieve_multimodal(
        self,
        image: Union[str, Path, Image.Image],
        query_text: str,
        top_k: int = 3,
        image_weight: float = 0.6,
        text_weight: float = 0.4,
    ) -> List[RetrievalHit]:
        assert self.image_embeddings is not None and self.text_embeddings is not None
        q_img = self.encode_images([image], batch_size=1)
        q_txt = self.encode_texts([query_text], batch_size=1)

        s_img = (self.image_embeddings @ q_img.T).squeeze(-1)
        s_txt_img = (self.image_embeddings @ q_txt.T).squeeze(-1)
        s_txt_txt = (self.text_embeddings @ q_txt.T).squeeze(-1)
        combined = image_weight * s_img + text_weight * (0.5 * s_txt_img + 0.5 * s_txt_txt)
        top_idx = np.argsort(-combined)[:top_k]
        return [self._row_to_hit(idx, rank=r + 1, score=combined[idx]) for r, idx in enumerate(top_idx)]

    def score_text_to_image_matrix(self, query_texts: List[str], target_images: List[str], batch_size: int = 32) -> np.ndarray:
        """Compute N x M cross-modal cosine similarity matrix for Recall@K / MRR / NDCG benchmarking."""
        q_embs = self.encode_texts(query_texts, batch_size=batch_size * 2)
        d_embs = self.encode_images(target_images, batch_size=batch_size)
        return q_embs @ d_embs.T

    def move_to_cpu(self) -> None:
        self.device = torch.device("cpu")
        self.model = self.model.to(self.device, dtype=torch.float32)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
