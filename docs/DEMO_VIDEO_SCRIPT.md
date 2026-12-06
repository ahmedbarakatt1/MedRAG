# MedRAG — 5–15 Minute Demo Video Walkthrough Script

This guide helps you record a clean, well-paced **8–10 minute** walkthrough video covering the full **MedRAG** architecture, benchmarks, and live dual-mode demo.

---

## Segment 1 — Problem Context & System Architecture (1.5 min)
1. Briefly explain the clinical challenge: chest X-ray (CXR) interpretation requires both **structured radiology reporting** (ABCDEFG review: Assessment/Air, Bones, Cardiac silhouette, Diaphragms, Effusions/Equipment, Lung Fields, Great vessels) and **targeted clinical VQA**.
2. Show the clean GitHub repository layout (`src/data/`, `src/retrieval/`, `src/generation/`, `src/evaluation/`, `app/gradio_app.py`, `notebooks/MedRAG_Colab_G4_Full_Pipeline.ipynb`).
3. Highlight the hardware & model stack: **Colab Pro G4 GPU (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM)** running **`google/medgemma-2-26B-A4B-it`** (Gemma 4 26B MoE, 4B active parameters) in **native BF16** alongside **ColPali v1.3 (Zero-Shot & LoRA Fine-Tuned)**, **BiomedCLIP**, and **OpenAI CLIP ViT-L/14**.

---

## Segment 2 — Custom MIMIC-CXR-VQA Dataset Creation (1.5 min)
1. Explain why a custom QA dataset was necessary: `simhadrisadaram/mimic-cxr-dataset` provides the `text` column as reports, without PhysioNet's separate `chexpert.csv` or raw `.txt` report files.
2. Walk through our adapted `LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation` pipeline:
   - Negation- and uncertainty-aware **CheXpert-14 + `heart` labeler** (`src/data/chexpert_labeler.py`)
   - Doubly-balanced **15-category × 6-template question generator** (`src/data/question_generator.py`)
   - **MedGemma-2-26B** evidence-based synthesis using the MIDL 2026 Appendix B/C strict prompt + programmatic prohibited comparison-term audit (`src/data/qa_generator.py`)
   - **4-axis clinical verification** (Correctness, Consistency with Report, Completeness, Clinical Relevance) — show `results/figures/qa_dataset_summary.png`.

---

## Segment 3 — Live Demo: Mode 1 (Structured Report Generation) (2.5 min)
1. Open the Gradio app -> **Tab 1: Mode 1 — Report Generation**.
2. Pick a held-out MIMIC-CXR radiograph (e.g., pleural effusion / cardiomegaly / support devices).
3. Run **`MedGemma-2-26B + ColPali (LoRA Fine-Tuned) RAG`**:
   - Point out the structured **FINDINGS**, concise **IMPRESSION**, valid **Structured JSON** attributes (`pathology`, `positional`, `severity`, `size`), and **0 prior-study reference leakage**.
   - Expand **Retrieved Reference Evidence** to show the Top-3 retrieved similar CXR thumbnails, MaxSim similarity scores, and matched clinical reports.
4. Open **Side-by-Side Model Comparison** and compare **`MedGemma-2-26B + ColPali-FT RAG`** vs **`MedGemma-2-26B Direct`** (or **`Pure Retrieval Baseline`**), highlighting how RAG grounds clinical phrasing while MedGemma prevents pure-retrieval noise and hallucinated prior references.

---

## Segment 4 — Live Demo: Mode 2 (RAG-Based Clinical QA) (2.5 min)
1. Switch to **Tab 2: Mode 2 — Clinical QA (RAG)** (showing both modes operate cleanly and independently).
2. Select a held-out chest radiograph and ask 2–3 contrasting clinical questions:
   - A **positive finding** question (e.g., *"Is Pleural Effusion present?"* or *"Which support devices are visible in the radiograph?"*)
   - A **negative finding** question (e.g., *"Is Pneumothorax present?"*)
   - A **heart/mediastinum** question (e.g., *"Is the heart size normal?"*)
3. Point out the **Retrieved Multimodal Evidence Gallery** (image + question fusion) and compare **`ColPali-FT RAG`** vs **`BiomedCLIP RAG`** vs **`MedGemma Direct`** side by side.

---

## Segment 5 — Quantitative Benchmarks, Fine-Tuning Impact & Insights (2 min)
1. Switch to **Tab 3: Benchmark & Model Comparison** (or show `results/figures/`).
2. Walk through the key empirical findings:
   - **Retrieval:** Show how **LoRA fine-tuning ColPali v1.3** bridges the document-to-radiograph domain gap vs Zero-Shot ColPali, and how it compares to general **CLIP** and medical **BiomedCLIP**.
   - **Mode 1 & Mode 2 Generation:** Compare BLEU, ROUGE-L, METEOR, BERTScore-F1, CheXpert-14 Clinical Entity F1, BioMed `S_emb`, JSON validity, and latency.
3. Conclude with clinical limitations (no longitudinal prior images, AP magnification of cardiac silhouette, research-only disclaimer).
