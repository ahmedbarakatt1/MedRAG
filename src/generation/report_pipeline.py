"""Mode 1: Independent Structured Chest X-Ray Report Generation Pipeline.

Supports clear model comparison across:
  - pure_retrieval          : CXR-RePaiR style pure retrieval baseline
  - medgemma_direct         : google/medgemma-2-26B-A4B-it zero-shot (image only)
  - medgemma_clip_rag       : MedGemma-2-26B + OpenAI CLIP ViT-L/14 RAG
  - medgemma_biomedclip_rag : MedGemma-2-26B + Microsoft BiomedCLIP RAG
  - medgemma_colpali_zs_rag : MedGemma-2-26B + ColPali v1.3 Zero-Shot RAG
  - medgemma_colpali_ft_rag : MedGemma-2-26B + ColPali v1.3 LoRA Fine-Tuned RAG
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from src.data.dataset_loader import count_prior_references
from src.generation.medgemma_engine import MedGemmaEngine
from src.generation.prompts import (
    REPORT_SYSTEM_PROMPT,
    build_report_direct_prompt,
    build_report_rag_prompt,
)
from src.retrieval.base import BaseRetriever, RetrievalHit


@dataclass
class ReportResult:
    mode: str
    findings: str
    impression: str
    full_report_text: str
    structured_json: Optional[Dict[str, Any]]
    json_valid: bool
    prior_ref_count: int
    retrieved_cases: List[Dict[str, Any]]
    latency_sec: float
    raw_output: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_structured_report(raw_text: str) -> Dict[str, Any]:
    """Extract FINDINGS, IMPRESSION, and STRUCTURED_JSON sections cleanly."""
    findings = ""
    impression = ""
    parsed_json: Optional[Dict[str, Any]] = None

    # Extract JSON block
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    if not json_match:
        json_match = re.search(r"STRUCTURED_JSON:\s*(\{.*\})", raw_text, re.DOTALL | re.IGNORECASE)
    if json_match:
        try:
            parsed_json = json.loads(json_match.group(1))
        except Exception:
            parsed_json = None

    # Remove JSON block before parsing prose sections
    prose = re.sub(r"STRUCTURED_JSON:.*", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()

    f_match = re.search(r"FINDINGS:\s*(.*?)(?=IMPRESSION:|$)", prose, re.DOTALL | re.IGNORECASE)
    i_match = re.search(r"IMPRESSION:\s*(.*)$", prose, re.DOTALL | re.IGNORECASE)

    if f_match:
        findings = f_match.group(1).strip()
    if i_match:
        impression = i_match.group(1).strip()

    if not findings and not impression:
        findings = prose
        if parsed_json and isinstance(parsed_json.get("impression"), str):
            impression = parsed_json["impression"].strip()

    if not impression and parsed_json and isinstance(parsed_json.get("impression"), str):
        impression = parsed_json["impression"].strip()

    full_text = f"FINDINGS: {findings}\nIMPRESSION: {impression}".strip() if impression else findings
    return {
        "findings": findings,
        "impression": impression,
        "full_report_text": full_text,
        "structured_json": parsed_json,
        "json_valid": parsed_json is not None,
    }


class ReportGenerationPipeline:
    """Dual-Mode System — Mode 1: Structured Chest X-Ray Report Generation."""

    def __init__(
        self,
        medgemma: MedGemmaEngine,
        retrievers: Optional[Dict[str, BaseRetriever]] = None,
        top_k: int = 3,
        max_new_tokens: int = 512,
    ) -> None:
        self.medgemma = medgemma
        self.retrievers = retrievers or {}
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens

    def generate(
        self,
        image: Union[str, Path, Image.Image],
        mode: str = "medgemma_colpali_ft_rag",
        view_position: str = "UNKNOWN",
        top_k: Optional[int] = None,
    ) -> ReportResult:
        k = top_k or self.top_k
        t0 = time.perf_counter()

        # Pure retrieval baseline (CXR-RePaiR / CXR-ReDonE style)
        if mode.startswith("pure_retrieval"):
            ret_key = mode.replace("pure_retrieval_", "") if "_" in mode.replace("pure_retrieval", "") else next(iter(self.retrievers.keys()))
            if ret_key not in self.retrievers:
                ret_key = next(iter(self.retrievers.keys()))
            hits = self.retrievers[ret_key].retrieve_by_image(image, top_k=k)
            combined = " ".join(h.report_text for h in hits)
            elapsed = round(time.perf_counter() - t0, 3)
            return ReportResult(
                mode=mode,
                findings=combined,
                impression=hits[0].report_text if hits else "",
                full_report_text=combined,
                structured_json=None,
                json_valid=False,
                prior_ref_count=count_prior_references(combined),
                retrieved_cases=[h.to_dict() for h in hits],
                latency_sec=elapsed,
                raw_output=combined,
            )

        # Zero-shot MedGemma Direct (no retrieval)
        if mode == "medgemma_direct":
            user_prompt = build_report_direct_prompt(view_position=view_position)
            raw_out, _ = self.medgemma.generate_multimodal(
                image=image,
                system_prompt=REPORT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_new_tokens=self.max_new_tokens,
            )
            parsed = parse_structured_report(raw_out)
            elapsed = round(time.perf_counter() - t0, 3)
            return ReportResult(
                mode=mode,
                findings=parsed["findings"],
                impression=parsed["impression"],
                full_report_text=parsed["full_report_text"],
                structured_json=parsed["structured_json"],
                json_valid=parsed["json_valid"],
                prior_ref_count=count_prior_references(parsed["full_report_text"]),
                retrieved_cases=[],
                latency_sec=elapsed,
                raw_output=raw_out,
            )

        # RAG modes: map mode string to retriever key
        mode_to_ret = {
            "medgemma_clip_rag": "clip",
            "medgemma_biomedclip_rag": "biomedclip",
            "medgemma_colpali_zs_rag": "colpali_zs",
            "medgemma_colpali_ft_rag": "colpali_ft",
        }
        ret_key = mode_to_ret.get(mode, mode)
        if ret_key not in self.retrievers:
            raise KeyError(f"Retriever '{ret_key}' not loaded. Available: {list(self.retrievers.keys())}")

        hits: List[RetrievalHit] = self.retrievers[ret_key].retrieve_by_image(image, top_k=k)
        user_prompt = build_report_rag_prompt(hits=hits, view_position=view_position)
        raw_out, _ = self.medgemma.generate_multimodal(
            image=image,
            system_prompt=REPORT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_new_tokens=self.max_new_tokens,
        )
        parsed = parse_structured_report(raw_out)
        elapsed = round(time.perf_counter() - t0, 3)

        return ReportResult(
            mode=mode,
            findings=parsed["findings"],
            impression=parsed["impression"],
            full_report_text=parsed["full_report_text"],
            structured_json=parsed["structured_json"],
            json_valid=parsed["json_valid"],
            prior_ref_count=count_prior_references(parsed["full_report_text"]),
            retrieved_cases=[h.to_dict() for h in hits],
            latency_sec=elapsed,
            raw_output=raw_out,
        )
