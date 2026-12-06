# MedRAG — Multi-Modal Chest X-Ray Intelligence System

**DSAI 413 Multimedia Analytics — Assignment 2**  
**Dual-Mode Medical AI System: Structured Report Generation & RAG-Based Clinical Question Answering**

---

## Overview

**MedRAG** is an end-to-end, modular multi-modal clinical AI system for chest radiograph (CXR) analysis built on the MIMIC-CXR dataset (`simhadrisadaram/mimic-cxr-dataset`). It implements **two independent, clearly separated operational modes**:

1. **Mode 1 — Structured Report Generation (`image → structured medical report`)**
   - Generates systematic **ABCDEFG** chest radiograph **FINDINGS**, concise **IMPRESSION**, and schema-validated **Structured JSON** clinical attributes (`pathology`, `positional`, `severity`, `size`), suppressing hallucinated prior-study references and follow-up noise (inspired by *CXR-RePaiR-Gen*, arXiv:2305.03660).
2. **Mode 2 — RAG-Based Clinical Question Answering (`image + clinical question → retrieved evidence + grounded answer`)**
   - Combines multimodal retrieval (visual CXR similarity + semantic clinical question matching) with grounded answer synthesis using **`google/medgemma-2-26B-A4B-it`**, evaluated on a custom-constructed, 4-axis verified **MIMIC-CXR-VQA** dataset adapted from `LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation`.

---

## Model Stack & Hardware Configuration

Executed at maximum precision (**native BF16**, zero quantization) on **Google Colab Pro G4 High-RAM (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM)**:

| Component | Model Checkpoint | Role |
|---|---|---|
| **Primary Multimodal VLM** | `google/medgemma-2-26B-A4B-it` | Gemma 4 26B MoE (4B active) — Report Gen, RAG QA, VQA synthesis & 4-axis verification |
| **Late-Interaction Retriever (Mandatory)** | `vidore/colpali-v1.3-hf` (**Zero-Shot** & **LoRA Fine-Tuned**) | Multi-vector MaxSim document/image retrieval adapted to CXRs via LoRA (`r=16, alpha=32`) |
| **Biomedical Contrastive Retriever** | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` | Domain-specific medical vision-language FAISS retriever + `S_emb` grounding scorer |
| **General Contrastive Baseline** | `openai/clip-vit-large-patch14-336` | General-domain CLIP FAISS baseline |

---

## Repository Structure

```text
MedRAG/
├── main.py                                      # Unified CLI entrypoint (benchmark + Gradio demo)
├── requirements.txt                             # Reproducible Python dependencies
├── src/
│   ├── config.py                                # Central model, data, LoRA, and RAG configs
│   ├── data/
│   │   ├── dataset_loader.py                    # Kaggle MIMIC-CXR loader & patient-disjoint splits
│   │   ├── chexpert_labeler.py                  # Negation-aware CheXpert-14 + `heart` extractor
│   │   ├── question_generator.py                # Adapted 15-category x 6-template balanced Q generator
│   │   └── qa_generator.py                      # Appendix B/C evidence-based VQA synthesis + filter
│   ├── retrieval/
│   │   ├── base.py                              # Unified BaseRetriever & RetrievalHit interface
│   │   ├── clip_retriever.py                    # OpenAI CLIP ViT-L/14-336 + FAISS IP index
│   │   ├── biomedclip_retriever.py              # Microsoft BiomedCLIP + FAISS IP index
│   │   ├── colpali_retriever.py                 # Native Transformers ColPali v1.3 MaxSim retriever
│   │   └── colpali_finetune.py                  # Symmetric MaxSim InfoNCE LoRA trainer
│   ├── generation/
│   │   ├── prompts.py                           # Structured report (ABCDEFG/JSON) & RAG QA prompts
│   │   ├── medgemma_engine.py                   # google/medgemma-2-26B-A4B-it BF16 VLM/LLM engine
│   │   ├── report_pipeline.py                   # Mode 1: Independent Report Generation pipeline
│   │   └── qa_pipeline.py                       # Mode 2: Independent RAG Clinical QA pipeline
│   └── evaluation/
│       ├── metrics.py                           # Recall@K, MRR, NDCG, BLEU, ROUGE, METEOR, BERTScore, Clinical F1, S_emb
│       ├── qa_verifier.py                       # 4-axis clinical QA verification (MIDL 2026 protocol)
│       ├── benchmark_runner.py                  # End-to-end experiment orchestrator
│       └── plotting.py                          # Publication-quality comparison figures
├── app/
│   └── gradio_app.py                            # Interactive 3-tab Gradio demo (Mode 1, Mode 2, Benchmarks)
├── notebooks/
│   └── MedRAG_Colab_G4_Full_Pipeline.ipynb      # Complete Colab Pro G4 High-RAM executable notebook
├── docs/
│   ├── REPORT.md                                # Technical report (architecture, QA creation, benchmarks)
│   └── DEMO_VIDEO_SCRIPT.md                     # 5–15 min walkthrough script
├── results/                                     # Verified Colab G4 benchmark JSONs, QA CSV & 300-dpi charts
└── tests/
    └── test_core_pipeline.py                    # Unit tests for labeler, parser, splits, metrics, MaxSim loss
```

---

## Quick Start (Google Colab Pro G4 — Recommended)

1. Open [`notebooks/MedRAG_Colab_G4_Full_Pipeline.ipynb`](notebooks/MedRAG_Colab_G4_Full_Pipeline.ipynb) in Google Colab.
2. Select **Runtime → Change runtime type → G4 GPU (High-RAM)** (or A100 GPU).
3. Add your Hugging Face token (with gated access accepted for [`google/medgemma-2-26B-A4B-it`](https://huggingface.co/google/medgemma-2-26B-A4B-it)) as a Colab Secret named `HF_TOKEN` and enable notebook access.
4. Click **Runtime → Run all** to execute ColPali LoRA fine-tuning, 4-backbone retrieval benchmarks, custom MIMIC-CXR-VQA synthesis + 4-axis verification, Mode 1 & Mode 2 benchmarks, chart generation, and the live Gradio demo (`share=True`).

---

## References

1. Ranjit et al. (2023), *Retrieval Augmented Chest X-Ray Report Generation using OpenAI GPT models (CXR-RePaiR-Gen)* — [arXiv:2305.03660](https://arxiv.org/abs/2305.03660)
2. Lee et al. (2023), *LLM-CXR: Instruction-Finetuned LLM for CXR Image Understanding and Generation* — [arXiv:2305.11490](https://arxiv.org/abs/2305.11490)
3. Aas-Alas et al. (MIDL 2026), *MIMIC-CXR-VQA: A Medical Visual Question Answering Dataset Constructed with LLaMA-based Annotations* — [LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation](https://github.com/LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation)
4. Google DeepMind, *MedGemma 2 (`google/medgemma-2-26B-A4B-it`)* — [Hugging Face](https://huggingface.co/google/medgemma-2-26B-A4B-it)
5. Faysse et al., *ColPali: Efficient Document Retrieval with Vision Language Models* — [vidore/colpali-v1.3-hf](https://huggingface.co/vidore/colpali-v1.3-hf)
6. Radiology Assistant — *Chest X-Ray Basic Interpretation* ([radiologyassistant.nl](https://radiologyassistant.nl/chest/chest-x-ray/basic-interpretation))
