"""Central configuration dataclasses for MedRAG."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class ModelConfig:
    """Model checkpoints and hardware execution settings (optimized for Colab Pro G4 96GB)."""

    medgemma_model_id: str = "google/medgemma-2-26B-A4B-it"
    colpali_model_id: str = "vidore/colpali-v1.3-hf"
    biomedclip_model_id: str = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    clip_model_id: str = "openai/clip-vit-large-patch14-336"
    dtype: str = "bfloat16"
    device: str = "cuda"
    use_4bit_fallback: bool = False  # Native BF16 fits comfortably in 96GB G4 VRAM
    max_new_tokens_report: int = 512
    max_new_tokens_qa: int = 256
    temperature: float = 0.0


@dataclass
class DataConfig:
    """Dataset configuration for Kaggle simhadrisadaram/mimic-cxr-dataset."""

    kaggle_handle: str = "simhadrisadaram/mimic-cxr-dataset"
    data_dir: Path = field(default_factory=lambda: Path("data"))
    results_dir: Path = field(default_factory=lambda: Path("results"))
    checkpoints_dir: Path = field(default_factory=lambda: Path("checkpoints"))
    indices_dir: Path = field(default_factory=lambda: Path("indices"))
    random_seed: int = 42

    # Scaled high-setting sizes for Colab Pro G4 (96 GB VRAM + High-RAM)
    corpus_size: int = 2500          # Retrieval knowledge base studies (patient-disjoint from test)
    finetune_train_size: int = 1500  # MIMIC-CXR image-report pairs for ColPali LoRA fine-tuning
    finetune_val_size: int = 250     # Validation pairs for ColPali LoRA checkpoint selection
    eval_report_size: int = 120      # Held-out studies for Report Generation benchmark
    eval_retrieval_size: int = 250   # Held-out query studies for Retrieval benchmark
    qa_source_studies: int = 250     # Studies converted into MIMIC-CXR-VQA pairs
    qa_eval_size: int = 120          # Held-out QA pairs evaluated across all models
    qa_verify_size: int = 100        # QA pairs audited with 4-axis clinical verifier


@dataclass
class ColPaliLoRAConfig:
    """LoRA fine-tuning configuration for ColPali adaptation to chest radiographs."""

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    batch_size: int = 8
    grad_accum_steps: int = 4
    num_epochs: int = 2
    warmup_ratio: float = 0.1
    temperature: float = 0.05
    max_text_length: int = 192
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class RAGConfig:
    """Retrieval-Augmented Generation settings."""

    top_k_report: int = 3            # Top-K retrieved reference cases for Report Generation (CXR-RePaiR-Gen optimal K=3)
    top_k_qa: int = 3                # Top-K retrieved evidence cases for QA Mode
    image_weight_qa: float = 0.6     # Weight of query-CXR visual match in multimodal QA retrieval
    text_weight_qa: float = 0.4      # Weight of question-to-report/image match in multimodal QA retrieval
    strip_prior_references: bool = True


@dataclass
class MedRAGConfig:
    """Top-level configuration bundle."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: ColPaliLoRAConfig = field(default_factory=ColPaliLoRAConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)

    def ensure_dirs(self) -> None:
        for p in [
            self.data.data_dir,
            self.data.results_dir,
            self.data.results_dir / "figures",
            self.data.checkpoints_dir,
            self.data.indices_dir,
        ]:
            Path(p).mkdir(parents=True, exist_ok=True)
