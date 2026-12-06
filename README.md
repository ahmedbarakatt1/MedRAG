# MedRAG — Multi-Modal Chest X-Ray Intelligence System

**DSAI 413: Multimedia Analytics — Assignment 2**  
*Dual-Mode Chest X-Ray AI System: Structured Report Generation (`image → report`) & RAG-Based Clinical Visual Question Answering (`image + question → grounded answer`)*

[![GitHub](https://img.shields.io/badge/GitHub-ahmedbarakatt1%2FMedRAG-181717?logo=github)](https://github.com/ahmedbarakatt1/MedRAG)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1-ppijerDR8mKOMctCcH-o0GW3vbZo1Nf)
[![Model](https://img.shields.io/badge/VLM-MedGemma--2--26B--A4B--it-4285F4)](https://huggingface.co/google/medgemma-2-26B-A4B-it)
[![Retriever](https://img.shields.io/badge/Retriever-ColPali%20v1.3%20LoRA%20%2B%20BiomedCLIP-0E6B74)](https://huggingface.co/vidore/colpali-v1.3-hf)

> **Research Disclaimer:** Built for academic research and educational evaluation (DSAI 413). Not intended for clinical diagnosis or patient care.

---

## System Overview (Strictly Separated Dual-Mode Architecture)

| Component | Details |
|---|---|
| **Mode 1 — Structured Report Generation** | `src/generation/report_pipeline.py` — Independent `image → structured report` pipeline producing ABCDEFG `FINDINGS`, `IMPRESSION`, and validated `STRUCTURED_JSON` (`pathology`, `positional`, `severity`, `size`) with 100% prior-study reference suppression (inspired by *CXR-RePaiR-Gen*, arXiv:2305.03660). |
| **Mode 2 — RAG-Based Clinical QA** | `src/generation/qa_pipeline.py` — Independent `image + question → multimodal retrieval fusion + grounded clinical answer` pipeline evaluated on our custom verified MIMIC-CXR-VQA dataset. |
| **Custom VQA Dataset Pipeline** | `src/data/` & `src/evaluation/qa_verifier.py` — Adapted from `LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation` (MIDL 2026): negation/uncertainty-aware 15-category CheXpert+`heart` labeler, 90 doubly-balanced clinical templates, Appendix B/C evidence-only synthesis, programmatic prohibited-term audit (**100.0% clean**), and 4-axis verification (**97.5%** across all 4 axes). |
| **Multimodal Generator** | **`google/medgemma-2-26B-A4B-it`** (Gemma 4 26B MoE / 4B active) with hardware-adaptive `MedGemmaEngine`: native BF16 on ≥65 GB VRAM (G4/A100) and automatic `llama.cpp` CUDA multimodal GGUF (`Q4_K_M` + `mmproj Q8_0`) on dual-T4 (`2 × 15 GB` VRAM) / single-T4 GPUs. |
| **4 Retrieval Backbones Compared** | **`vidore/colpali-v1.3-hf` (Zero-Shot)**, **`vidore/colpali-v1.3-hf` (LoRA Fine-Tuned on MIMIC-CXR)**, **`microsoft/BiomedCLIP`** (`PMC-15M`), and **`openai/clip-vit-large-patch14-336`**. |
| **Interactive Demo App** | `app/gradio_app.py` — 3-tab Gradio application separating Mode 1 (with side-by-side comparison), Mode 2 (with retrieved CXR evidence gallery), and the live Benchmark Dashboard. |

---

## Verified Experimental Results (Kaggle `2 × Tesla T4`, `29.12 GB` VRAM)

All experiments enforce **strict patient-disjoint splits** (`1,000` corpus patients / `500` LoRA train / `120` LoRA val / `150` unseen eval patients — zero `subject_id` overlap). Raw metrics & qualitative logs live in [`results/`](results/).

### 1. Cross-Modal CXR Retrieval & ColPali LoRA Domain Adaptation ($N=150$ Unseen Patients)

| Retrieval Backbone | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BiomedCLIP (PMC-15M)** | **0.0200** | **0.0800** | **0.1000** | **0.1467** | **0.0556** | **0.0772** | **51.31** |
| **CLIP-ViT-L/14** | **0.0200** | 0.0533 | 0.0667 | 0.1000 | 0.0412 | 0.0550 | 390.05 |
| **ColPali-v1.3 (LoRA Fine-Tuned)** | 0.0133 | 0.0467 | 0.0667 | 0.1000 | 0.0358 | 0.0509 | 504.08 |
| **ColPali-v1.3 (Zero-Shot)** | 0.0000 | 0.0400 | 0.0667 | 0.1067 | 0.0287 | 0.0471 | 503.39 |

*LoRA fine-tuning (`6.71M / 2.93B = 0.23%` trainable params, 2 epochs on 500 pairs) lifted ColPali's unseen test **`MRR@10` by +24.7%** (`0.0287 → 0.0358`) and `Recall@1` from `0.0000 → 0.0133`.*

![Cross-Modal Retrieval Comparison](results/figures/retrieval_comparison.png)
![ColPali LoRA Fine-Tuning Curves](results/figures/colpali_lora_training.png)

---

### 2. Mode 1 — Structured Report Generation ($N=20$ Unseen Patients)

| Configuration | ROUGE-L | METEOR | BERTScore-F1 | Clinical Micro-F1 | Clinical Macro-F1 | Clinical Precision | BioMed $S_{\text{emb}}$ | Prior-Ref Free | Valid JSON | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure Retrieval (BiomedCLIP)** | 0.1810 | **0.2529** | **0.8334** | 0.4818 | 0.3503 | 0.4583 | 0.8127 | 55.0% | 0.0% | 0.00 |
| **MedGemma-2-26B Direct** | 0.2007 | 0.1636 | 0.8166 | 0.5049 | 0.2978 | 0.6842 | 0.8174 | **100.0%** | **100.0%** | 6.66 |
| **MedGemma-2-26B + CLIP RAG** | **0.2190** | 0.1692 | 0.8144 | 0.4600 | 0.2729 | 0.6571 | 0.8058 | **100.0%** | **100.0%** | 8.07 |
| **MedGemma-2-26B + BiomedCLIP RAG** | 0.2121 | 0.1520 | 0.8198 | **0.5143** | **0.3692** | 0.6750 | **0.8253** | **100.0%** | **100.0%** | 7.58 |
| **MedGemma-2-26B + ColPali-ZS RAG** | 0.2117 | 0.1681 | 0.8139 | 0.4706 | 0.2790 | 0.6486 | 0.8083 | **100.0%** | **100.0%** | 7.66 |
| **MedGemma-2-26B + ColPali-FT RAG** | 0.2109 | 0.1757 | 0.8155 | 0.4950 | 0.2960 | **0.6944** | 0.8042 | **100.0%** | **100.0%** | 7.73 |

![Mode 1 Structured Report Generation Comparison](results/figures/report_generation_comparison.png)

---

### 3. Mode 2 — RAG-Based Clinical VQA ($N=20$ Held-Out QA Pairs from 150-Pair Custom Dataset)

| Configuration | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | BERTScore-F1 | Clinical Micro-F1 | Clinical Macro-F1 | BioMed $S_{\text{emb}}$ | Clean Rate | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MedGemma-2-26B Direct** | 0.3127 | 0.0693 | 0.2598 | 0.2662 | 0.8503 | 0.4615 | 0.2024 | 0.8002 | **100.0%** | **1.72** |
| **MedGemma-2-26B + CLIP RAG** | **0.3282** | 0.0893 | 0.2822 | 0.2591 | 0.8557 | **0.5000** | **0.2412** | **0.8335** | **100.0%** | 2.28 |
| **MedGemma-2-26B + BiomedCLIP RAG** | 0.3241 | **0.0966** | **0.2864** | **0.2865** | **0.8628** | 0.4324 | 0.2279 | 0.8226 | **100.0%** | 2.24 |
| **MedGemma-2-26B + ColPali-ZS RAG** | 0.3126 | 0.0580 | 0.2684 | 0.2515 | 0.8553 | 0.3030 | 0.1357 | 0.8328 | **100.0%** | 2.29 |
| **MedGemma-2-26B + ColPali-FT RAG** | 0.2994 | 0.0625 | 0.2801 | 0.2776 | 0.8613 | 0.3636 | 0.1667 | 0.8172 | **100.0%** | 2.34 |

*Custom MIMIC-CXR-VQA synthesis produced **150 pairs across all 15 clinical categories** (`100.0%` prohibited-term-free) with **97.5% pass rates** on all four MIDL 2026 verification axes (Correctness, Report Consistency, Completeness, Clinical Relevance).*

![Mode 2 Clinical VQA Comparison](results/figures/qa_mode_comparison.png)
![Custom MIMIC-CXR-VQA Distribution & Verification](results/figures/qa_dataset_summary.png)

---

## Live Dual-Mode Gradio Demo Screenshots

### Mode 1 — Structured CXR Report Generation + Retrieved Evidence Gallery
![Gradio Mode 1 Demo](results/figures/demo_mode1_report.png)

### Mode 2 — RAG-Based Clinical Question Answering
![Gradio Mode 2 Demo](results/figures/demo_mode2_qa.png)

---

## Repository Structure

```text
MedRAG/
├── app/
│   └── gradio_app.py                     # 3-tab dual-mode Gradio demo UI
├── docs/
│   ├── REPORT.md                         # Full technical report (Markdown)
│   ├── DSAI413_Assignment2_Report.docx   # Formatted Word technical report
│   └── DEMO_VIDEO_SCRIPT.md              # 5–15 min walkthrough recording guide
├── notebooks/
│   └── MedRAG_Colab_G4_Full_Pipeline.ipynb
├── results/                              # All verified JSONs, CSVs, & 300-dpi charts
│   ├── custom_mimic_cxr_vqa.csv          # 150 synthesized & audited VQA pairs
│   ├── retrieval_benchmark.json
│   ├── report_generation_benchmark.json
│   ├── qa_mode_benchmark.json
│   ├── qa_verification_summary.json
│   └── figures/                          # 5 charts + 3 live Gradio demo screenshots
├── scripts/
│   ├── run_colab_pipeline.py             # End-to-end resumable Kaggle / Colab runner
│   ├── build_notebook.py
│   └── generate_docx_report.py           # Markdown → styled Word (.docx) builder
├── src/
│   ├── config.py
│   ├── data/                             # Loader, CheXpert labeler, 90 templates, QA synthesis
│   ├── retrieval/                        # CLIP, BiomedCLIP, ColPali ZS/LoRA, MaxSim trainer
│   ├── generation/                       # MedGemmaEngine (BF16 + llama.cpp GGUF), Mode 1 & 2
│   └── evaluation/                       # NLG, Clinical F1, BioMed S_emb, 4-axis verifier, plots
├── tests/
│   └── test_core_pipeline.py             # Unit tests for labeler, templates, parsers & metrics
├── main.py
└── requirements.txt
```

---

## Quick Start (Reproduce on Kaggle `GPU T4 x2` or Colab Pro)

### Option A — Kaggle `GPU T4 x2` (Free, 29.1 GB VRAM, No `HF_TOKEN` Needed)
1. Create a Kaggle Notebook, attach dataset `simhadrisadaram/mimic-cxr-dataset`, set **Accelerator: GPU T4 x2** and **Internet: ON**.
2. Run a single cell:
   ```python
   import os
   os.environ["HF_HOME"] = "/tmp/hf_cache"
   os.environ["PIP_CACHE_DIR"] = "/tmp/pip_cache"
   !git clone https://github.com/ahmedbarakatt1/MedRAG.git /kaggle/working/MedRAG
   os.chdir("/kaggle/working/MedRAG")
   !pip install -q -U transformers open-clip-torch rouge-score nltk bert-score peft gradio faiss-cpu
   !python -u /kaggle/working/MedRAG/scripts/run_colab_pipeline.py
   ```

### Option B — Google Colab Pro (G4 96 GB / A100 80 GB Native BF16, or T4)
Open [`notebooks/MedRAG_Colab_G4_Full_Pipeline.ipynb`](notebooks/MedRAG_Colab_G4_Full_Pipeline.ipynb) in Colab and run all cells.

### Local Unit Tests
```bash
PYTHONPATH=. python tests/test_core_pipeline.py
```

---

## Deliverables Index
- **Technical Report (Markdown):** [`docs/REPORT.md`](docs/REPORT.md)
- **Technical Report (Word `.docx`):** [`docs/DSAI413_Assignment2_Report.docx`](docs/DSAI413_Assignment2_Report.docx)
- **Demo Video Walkthrough Script (5–15 min):** [`docs/DEMO_VIDEO_SCRIPT.md`](docs/DEMO_VIDEO_SCRIPT.md)
- **Custom Verified VQA Dataset (150 pairs):** [`results/custom_mimic_cxr_vqa.csv`](results/custom_mimic_cxr_vqa.csv)
