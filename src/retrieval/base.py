"""Base classes and shared dataclasses for multimodal CXR retrievers."""

from __future__ import annotations

import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Union

import pandas as pd
from PIL import Image

_ACTIVE_RETRIEVERS: "weakref.WeakSet[BaseRetriever]" = weakref.WeakSet()


def offload_all_retrievers_to_cpu() -> int:
    """Move all active GPU retriever models to CPU to free VRAM before loading large VLMs."""
    moved = 0
    for ret in list(_ACTIVE_RETRIEVERS):
        if hasattr(ret, "move_to_cpu"):
            try:
                ret.move_to_cpu()
                moved += 1
            except Exception:
                pass
    return moved


@dataclass
class RetrievalHit:
    """Single retrieved reference chest X-ray case."""

    rank: int
    score: float
    study_uid: str
    subject_id: str
    image_path: str
    report_text: str
    view_position: str = "UNKNOWN"
    retriever_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_pil_rgb(image_or_path: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image_or_path, Image.Image):
        return image_or_path.convert("RGB")
    return Image.open(image_or_path).convert("RGB")


class BaseRetriever(ABC):
    """Unified interface for all MedRAG retrieval backbones."""

    name: str = "base"

    def __init__(self) -> None:
        self.corpus_df: pd.DataFrame = pd.DataFrame()
        _ACTIVE_RETRIEVERS.add(self)

    @abstractmethod
    def index_corpus(self, corpus_df: pd.DataFrame, batch_size: int = 32) -> Dict[str, float]:
        """Encode and index the corpus DataFrame; return timing/memory stats."""

    @abstractmethod
    def retrieve_by_image(
        self, image: Union[str, Path, Image.Image], top_k: int = 3
    ) -> List[RetrievalHit]:
        """Retrieve top-K reference CXR cases visually/semantically closest to a query CXR image."""

    @abstractmethod
    def retrieve_by_text(self, query_text: str, top_k: int = 3) -> List[RetrievalHit]:
        """Retrieve top-K reference CXR cases matching a clinical text query or report."""

    @abstractmethod
    def retrieve_multimodal(
        self,
        image: Union[str, Path, Image.Image],
        query_text: str,
        top_k: int = 3,
        image_weight: float = 0.6,
        text_weight: float = 0.4,
    ) -> List[RetrievalHit]:
        """Retrieve top-K evidence cases combining visual CXR similarity and clinical question match."""

    def _row_to_hit(self, row_idx: int, rank: int, score: float) -> RetrievalHit:
        row = self.corpus_df.iloc[int(row_idx)]
        return RetrievalHit(
            rank=rank,
            score=float(score),
            study_uid=str(row.get("study_uid", f"row_{row_idx}")),
            subject_id=str(row.get("subject_id", "")),
            image_path=str(row["image_path"]),
            report_text=str(row["report_text"]),
            view_position=str(row.get("view_position", "UNKNOWN")),
            retriever_name=self.name,
        )
