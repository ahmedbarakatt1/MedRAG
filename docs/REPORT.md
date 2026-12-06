# DSAI 413 — Assignment 2 Technical Report
## MedRAG: Multi-Modal Chest X-Ray Intelligence System (Dual-Mode: Report Generation & RAG Clinical QA)

**Author:** Ahmad Barakat (`ahmedbarakatt1`)  
**Course:** DSAI 413 — Multimedia Analytics  
**Hardware / Runtime:** Google Colab Pro — **G4 GPU (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM)** + High-RAM  

---

## 1. Problem Background & Clinical Context

Chest radiography (CXR) is the most widely ordered diagnostic imaging examination worldwide, yet accurate interpretation requires systematic anatomical inspection and concise, standardized clinical reporting. Following clinical radiology guidelines (*Radiology Assistant* and the **ABCDEFG** interpretation checklist):
- **A (Assessment & Air):** Projection view (**PA** standing vs **AP** portable supine — critical because AP projection magnifies the cardiac silhouette and complicates cardiomegaly assessment), inspiration (8–10 posterior ribs), rotation, penetration, and ectopic air (pneumothorax, pneumomediastinum, pneumoperitoneum).
- **B (Bones & Body wall):** Rib/clavicle fractures, soft-tissue masses.
- **C (Cardiac silhouette & Mediastinum):** Cardiothoracic ratio (< 50% on PA), mediastinal contour/width.
- **D (Diaphragms):** Dome symmetry, flattening, subdiaphragmatic air.
- **E (Effusions & Equipment):** Costophrenic angle blunting (pleural effusion) and support devices (endotracheal tubes, central venous/PICC lines, nasogastric tubes, pacemakers).
- **F (Lung Fields):** Symmetric radiolucency vs opacities, consolidation, atelectasis, interstitial/alveolar edema, nodules/masses.
- **G (Great vessels):** Aortic arch, pulmonary trunk, SVC/IVC contours.

Two complementary AI tasks arise directly from this workflow:
1. **Report Generation (`image → structured report`):** Producing complete, clinically accurate Findings + Impression + structured attributes without hallucinating non-existent prior comparisons (a known failure mode highlighted in *CXR-PRO* and *CXR-RePaiR-Gen*, arXiv:2305.03660).
2. **Clinical Visual Question Answering (`image + question → grounded answer`):** Answering focused diagnostic questions in natural clinical prose rather than rigid classification templates (*MIMIC-CXR-VQA*, MIDL 2026).

---

## 2. System Architecture (Dual-Mode Design)

MedRAG implements **two strictly independent operational modes** backed by a shared, patient-disjoint multimodal knowledge base (`corpus`, zero subject overlap with `finetune_train`, `finetune_val`, or `eval_test`):

- **Mode 1 — Structured Report Generation (`src/generation/report_pipeline.py`)**
  - Encodes the query CXR via the selected vision-language retriever (**ColPali v1.3 LoRA Fine-Tuned**, **ColPali v1.3 Zero-Shot**, **BiomedCLIP**, or **CLIP ViT-L/14**).
  - Retrieves the top-$K=3$ clinically and visually similar reference cases from the patient-disjoint MIMIC-CXR corpus.
  - Feeds the **query chest radiograph directly** together with the top-3 retrieved reference reports into **`google/medgemma-2-26B-A4B-it`** (native BF16) with structured ABCDEFG + JSON schema instructions and strict prior-reference/follow-up suppression.
  - Outputs: `FINDINGS`, `IMPRESSION`, and validated `STRUCTURED_JSON` (`pathology`, `positional`, `severity`, `size`).
- **Mode 2 — RAG-Based Clinical QA (`src/generation/qa_pipeline.py`)**
  - Performs **multimodal retrieval fusion** ($0.6 \times \text{visual CXR match} + 0.4 \times \text{clinical question semantic match}$) to surface top-$K=3$ relevant reference CXR cases.
  - Synthesizes a concise, single-study, strictly observational clinical answer grounded in both the query radiograph and retrieved context via **`google/medgemma-2-26B-A4B-it`**.

---

## 3. Custom QA Dataset Creation Methodology

Because the provided Kaggle dataset (`simhadrisadaram/mimic-cxr-dataset`) contains consolidated radiology reports in the `text` column without PhysioNet's separate `mimic-cxr-2.0.0-chexpert.csv` label table or raw `.txt` report files, we adapted **`LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation`** (MIDL 2026) into a fully self-contained pipeline:

1. **Negation- & Uncertainty-Aware Clinical Labeler (`src/data/chexpert_labeler.py`):** Extracts all **14 CheXpert categories + `heart`** (15 categories total) directly from the `text` column using clause-level negation (`no`, `without`, `absent`, `ruled out`) and uncertainty (`possible`, `cannot be excluded`, `versus`) scope detection into four states (`1.0` positive, `0.0` explicitly negative, `-1.0` uncertain, `NaN` unmentioned).
2. **Doubly-Balanced Question Generation (`src/data/question_generator.py`):** Uses all **90 clinical question templates** (15 categories × 6 phrasings from Appendix A of the MIDL 2026 paper), balancing positive findings against explicit negative, uncertain, and sampled `NaN` findings per study.
3. **Evidence-Based Answer Synthesis (`src/data/qa_generator.py`):** Replaces Ollama LLaMA-3.1-8B Q4 with **`google/medgemma-2-26B-A4B-it` (native BF16)** guided by the exact **Appendix B System Prompt** and **Appendix C User Prompt** (forbidding temporal/comparison terms such as *unchanged, previous, compared, interval, stable, follow-up* and forbidding meta-references such as *mentioned in the report*). A programmatic regex audit catches any residual violation and triggers an automatic self-correction pass.
4. **4-Axis Automated Clinical Verification (`src/evaluation/qa_verifier.py`):** Audits a stratified verification sample across the four MIDL 2026 rubric dimensions: **Correctness**, **Consistency with Report**, **Answer Completeness**, and **Clinical Relevance**.

---

## 4. Model Choices & ColPali Domain Adaptation

| Model | Type | Why Selected | Key Strength / Limitation |
|---|---|---|---|
| **`google/medgemma-2-26B-A4B-it`** | Gemma 4 26B MoE VLM (4B active, BF16) | State-of-the-art open medical multimodal VLM; 256K context; runs natively in BF16 (~52 GB) on Colab Pro G4 (96 GB) | High clinical reasoning fidelity & fast MoE inference; requires high-VRAM GPU for unquantized BF16 |
| **`vidore/colpali-v1.3-hf` (Zero-Shot)** | Multi-vector late-interaction VLM (PaliGemma-3B) | Captures fine-grained patch-to-token MaxSim interactions across image regions | Pre-trained on PDFs/documents (ViDoRe), creating a strong domain gap on grayscale chest X-rays |
| **`vidore/colpali-v1.3-hf` (LoRA Fine-Tuned)** | Domain-adapted ColPali (`r=16, α=32`) | Fine-tuned on patient-disjoint MIMIC-CXR pairs with symmetric length-normalized MaxSim InfoNCE loss | Dramatically closes the document→radiograph domain gap while preserving late-interaction spatial alignment |
| **`microsoft/BiomedCLIP`** | Biomedical contrastive dual-encoder (PubMedBERT-256 + ViT-B/16) | Pre-trained on 15M PMC-15M biomedical image-text pairs; fast single-vector FAISS search | Very strong zero-shot medical alignment & millisecond latency; single pooled vector cannot attend to fine sub-regions like MaxSim |
| **`openai/clip-vit-large-patch14-336`** | General-domain contrastive baseline | Standard CLIP benchmark baseline | Limited radiology vocabulary (77-token BPE cap, non-medical pre-training) |

---

## 5. Experimental Results (Pending Live Colab Pro G4 Execution)

*This section will be populated automatically with the verified experimental tables, metrics, qualitative case comparisons, and 300-dpi charts generated during the live Colab Pro G4 (96 GB) run.*
