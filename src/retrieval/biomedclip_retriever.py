"""Biomedical domain-specific BiomedCLIP (PubMedBERT-256 + ViT-B/16) + FAISS retriever."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import faiss
import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

from src.retrieval.base import BaseRetriever, RetrievalHit, load_pil_rgb


class BiomedCLIPRetriever(BaseRetriever):
    """Domain-specific biomedical contrastive retriever (Microsoft BiomedCLIP)."""

    def __init__(
        self,
        model_id: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
        device: str = "cuda",
        name: str = "BiomedCLIP",
    ) -> None:
        super().__init__()
        self.name = name
        self.model_id = model_id
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model, self.preprocess = open_clip.create_model_from_pretrained(model_id)
        self.tokenizer = open_clip.get_tokenizer(model_id)
        self.model = self.model.to(self.device).eval()

        self.image_embeddings: Optional[np.ndarray] = None
        self.text_embeddings: Optional[np.ndarray] = None
        self.image_index: Optional[faiss.IndexFlatIP] = None
        self.text_index: Optional[faiss.IndexFlatIP] = None

    @torch.inference_mode()
    def encode_images(self, images: List[Union[str, Path, Image.Image]], batch_size: int = 64) -> np.ndarray:
        all_embs = []
        for i in tqdm(range(0, len(images), batch_size), desc=f"{self.name} img", leave=False):
            tensors = torch.stack([self.preprocess(load_pil_rgb(x)) for x in images[i: i + batch_size]]).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
                feats = self.model.encode_image(tensors)
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
            all_embs.append(feats.cpu().numpy())
        return np.vstack(all_embs).astype(np.float32)

    @torch.inference_mode()
    def encode_texts(self, texts: List[str], batch_size: int = 64, context_length: int = 256) -> np.ndarray:
        all_embs = []
        for i in tqdm(range(0, len(texts), batch_size), desc=f"{self.name} txt", leave=False):
            batch_txt = texts[i: i + batch_size]
            tokens = self.tokenizer(batch_txt, context_length=context_length).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.bfloat16):
                feats = self.model.encode_text(tokens)
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
            all_embs.append(feats.cpu().numpy())
        return np.vstack(all_embs).astype(np.float32)

    def index_corpus(self, corpus_df: pd.DataFrame, batch_size: int = 64) -> Dict[str, float]:
        t0 = time.perf_counter()
        self.corpus_df = corpus_df.reset_index(drop=True)
        self.image_embeddings = self.encode_images(self.corpus_df["image_path"].tolist(), batch_size=batch_size)
        self.text_embeddings = self.encode_texts(self.corpus_df["report_text"].tolist(), batch_size=batch_size)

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
        assert self.image_embeddings is not None and self.text_embeddings is not None
        q_img = self.encode_images([image], batch_size=1)
        # Contrastive CXR-RePaiR-Gen alignment: both image-image and image-report similarity
        img_scores = (self.image_embeddings @ q_img.T).squeeze(-1)
        txt_scores = (self.text_embeddings @ q_img.T).squeeze(-1)
        scores = 0.50 * img_scores + 0.50 * txt_scores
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

        s_img = 0.5 * (self.image_embeddings @ q_img.T).squeeze(-1) + 0.5 * (self.text_embeddings @ q_img.T).squeeze(-1)
        s_txt = 0.5 * (self.image_embeddings @ q_txt.T).squeeze(-1) + 0.5 * (self.text_embeddings @ q_txt.T).squeeze(-1)
        combined = image_weight * s_img + text_weight * s_txt
        top_idx = np.argsort(-combined)[:top_k]
        return [self._row_to_hit(idx, rank=r + 1, score=combined[idx]) for r, idx in enumerate(top_idx)]

    def score_text_to_image_matrix(self, query_texts: List[str], target_images: List[str], batch_size: int = 64) -> np.ndarray:
        q_embs = self.encode_texts(query_texts, batch_size=batch_size)
        d_embs = self.encode_images(target_images, batch_size=batch_size)
        return q_embs @ d_embs.T

    def compute_text_similarity(self, text_a: str, text_b: str) -> float:
        """Biomedical PubMedBERT semantic similarity (analogous to S_emb for grounding/hallucination audit)."""
        embs = self.encode_texts([text_a, text_b], batch_size=2)
        return float(np.dot(embs[0], embs[1]))

    def move_to_cpu(self) -> None:
        self.device = torch.device("cpu")
        self.model = self.model.to(self.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
