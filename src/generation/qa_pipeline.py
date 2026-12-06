"""Mode 2: Independent RAG-Based Clinical Visual Question Answering Pipeline.

Supports independent operation and side-by-side comparison across:
  - medgemma_direct         : google/medgemma-2-26B-A4B-it zero-shot VQA
  - medgemma_clip_rag       : MedGemma-2-26B + CLIP multimodal RAG
  - medgemma_biomedclip_rag : MedGemma-2-26B + BiomedCLIP multimodal RAG
  - medgemma_colpali_zs_rag : MedGemma-2-26B + ColPali v1.3 Zero-Shot multimodal RAG
  - medgemma_colpali_ft_rag : MedGemma-2-26B + ColPali v1.3 LoRA Fine-Tuned multimodal RAG
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from src.data.qa_generator import audit_prohibited_terms
from src.generation.medgemma_engine import MedGemmaEngine
from src.generation.prompts import (
    QA_SYSTEM_PROMPT,
    build_qa_direct_prompt,
    build_qa_rag_prompt,
)
from src.retrieval.base import BaseRetriever, RetrievalHit


@dataclass
class QAResult:
    mode: str
    question: str
    answer: str
    retrieved_cases: List[Dict[str, Any]]
    prohibited_terms: List[str]
    latency_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ClinicalQAPipeline:
    """Dual-Mode System — Mode 2: Multimodal RAG-Based Clinical Question Answering."""

    def __init__(
        self,
        medgemma: MedGemmaEngine,
        retrievers: Optional[Dict[str, BaseRetriever]] = None,
        top_k: int = 3,
        image_weight: float = 0.6,
        text_weight: float = 0.4,
        max_new_tokens: int = 256,
    ) -> None:
        self.medgemma = medgemma
        self.retrievers = retrievers or {}
        self.top_k = top_k
        self.image_weight = image_weight
        self.text_weight = text_weight
        self.max_new_tokens = max_new_tokens

    def answer(
        self,
        image: Union[str, Path, Image.Image],
        question: str,
        mode: str = "medgemma_colpali_ft_rag",
        view_position: str = "UNKNOWN",
        top_k: Optional[int] = None,
    ) -> QAResult:
        k = top_k or self.top_k
        t0 = time.perf_counter()

        if mode == "medgemma_direct":
            user_prompt = build_qa_direct_prompt(question=question, view_position=view_position)
            ans, _ = self.medgemma.generate_multimodal(
                image=image,
                system_prompt=QA_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_new_tokens=self.max_new_tokens,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            return QAResult(
                mode=mode,
                question=question,
                answer=ans.strip(),
                retrieved_cases=[],
                prohibited_terms=audit_prohibited_terms(ans),
                latency_sec=elapsed,
            )

        mode_to_ret = {
            "medgemma_clip_rag": "clip",
            "medgemma_biomedclip_rag": "biomedclip",
            "medgemma_colpali_zs_rag": "colpali_zs",
            "medgemma_colpali_ft_rag": "colpali_ft",
        }
        ret_key = mode_to_ret.get(mode, mode)
        if ret_key not in self.retrievers:
            raise KeyError(f"Retriever '{ret_key}' not loaded. Available: {list(self.retrievers.keys())}")

        hits: List[RetrievalHit] = self.retrievers[ret_key].retrieve_multimodal(
            image=image,
            query_text=question,
            top_k=k,
            image_weight=self.image_weight,
            text_weight=self.text_weight,
        )
        user_prompt = build_qa_rag_prompt(question=question, hits=hits, view_position=view_position)
        ans, _ = self.medgemma.generate_multimodal(
            image=image,
            system_prompt=QA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_new_tokens=self.max_new_tokens,
        )
        elapsed = round(time.perf_counter() - t0, 3)

        return QAResult(
            mode=mode,
            question=question,
            answer=ans.strip(),
            retrieved_cases=[h.to_dict() for h in hits],
            prohibited_terms=audit_prohibited_terms(ans),
            latency_sec=elapsed,
        )
