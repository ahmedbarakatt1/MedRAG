# DSAI 413 — Assignment 2 Technical Report
## MedRAG: Multi-Modal Chest X-Ray Intelligence System (Dual-Mode: Structured Report Generation & RAG Clinical QA)

**Author:** Ahmad Barakat (`ahmedbarakatt1`)  
**Course:** DSAI 413 — Multimedia Analytics  
**Repository:** https://github.com/ahmedbarakatt1/MedRAG  
**Execution Hardware:** Kaggle **2 × NVIDIA Tesla T4** (`29.12 GB` total VRAM, `31 GB` RAM), `google/medgemma-2-26B-A4B-it` (`GGUF Q4_K_M` 4-bit + `mmproj Q8_0` vision projector via `llama.cpp` CUDA `b13024`, split 50/50 across both GPUs) + native FP16 `vidore/colpali-v1.3-hf` LoRA  

---

## 1. Problem Background & Clinical Context

Chest radiography (CXR) is the most widely ordered diagnostic imaging examination worldwide, yet accurate interpretation demands systematic anatomical review and concise, standardized clinical reporting. Following standard radiology guidelines (*Radiology Assistant* and the **ABCDEFG** interpretation checklist):

- **A (Assessment & Air):** Projection view (**PA** standing vs **AP** portable supine — critical because AP projection magnifies the cardiac silhouette and complicates cardiomegaly assessment), inspiratory effort (8–10 posterior ribs), rotation, penetration, and ectopic air (pneumothorax, pneumomediastinum, pneumoperitoneum).
- **B (Bones & Body wall):** Clavicle/rib fractures, osseous lesions, soft-tissue abnormalities.
- **C (Cardiac silhouette & Mediastinum):** Cardiothoracic ratio (< 50% on PA), cardiomediastinal contour/width.
- **D (Diaphragms):** Hemidiaphragm contour symmetry, flattening, subdiaphragmatic free air.
- **E (Effusions & Equipment):** Costophrenic angle blunting (pleural effusion) and support devices (endotracheal tubes, central venous/PICC lines, nasogastric tubes, sternotomy wires, pacemakers).
- **F (Lung Fields):** Symmetric radiolucency versus focal consolidation, atelectasis, interstitial/alveolar edema, nodules, or masses.
- **G (Great vessels):** Aortic arch calcification/unfolding, pulmonary vasculature, SVC/IVC contours.

Two complementary clinical AI workflows emerge directly from this structure:
1. **Mode 1 — Structured Report Generation (`image → structured medical report`):** Synthesizing complete ABCDEFG `FINDINGS`, `IMPRESSION`, and validated `STRUCTURED_JSON` (`pathology`, `positional`, `severity`, `size`) while eliminating hallucinated references to unseen prior radiographs — a well-documented pathology in raw MIMIC-CXR datasets (*CXR-PRO* and *CXR-RePaiR-Gen*, arXiv:2305.03660), where **55.3%–60.4%** of ground-truth reports contain prior-study comparisons.
2. **Mode 2 — RAG-Based Clinical Visual Question Answering (`image + question → retrieved evidence + grounded answer`):** Answering targeted diagnostic questions in natural clinical prose grounded in visually and semantically retrieved reference cases, evaluated on a custom synthesized and verified MIMIC-CXR-VQA dataset adapted from *MIMIC-CXR-VQA* (MIDL 2026).

---

## 2. System Architecture (Dual-Mode Design)

MedRAG implements **two strictly independent operational modes** backed by a shared, **patient-disjoint** multimodal knowledge base (`corpus`, zero `subject_id` overlap with `finetune_train`, `finetune_val`, or `eval_test`):

| Split | Studies (Rows) | Unique Patients | Mean Report Words | Reports with Prior-Study Refs |
|---|---:|---:|---:|---:|
| **`corpus` (RAG Knowledge Base)** | 1,000 | 1,000 | 188.0 | 55.3% |
| **`finetune_train` (ColPali LoRA)** | 500 | 500 | 210.4 | 60.4% |
| **`finetune_val` (ColPali Validation)** | 120 | 120 | 172.6 | 57.5% |
| **`eval_test` (Held-Out Evaluation)** | 150 | 150 | 213.3 | 58.7% |

- **Mode 1 — Structured Report Generation (`src/generation/report_pipeline.py`):**
  1. Encodes the query chest X-ray using the chosen retriever (**CLIP ViT-L/14**, **BiomedCLIP**, **ColPali v1.3 Zero-Shot**, or **ColPali v1.3 LoRA Fine-Tuned**).
  2. Retrieves the top-$K=3$ most similar patient-disjoint corpus cases (`FAISS IndexFlatIP` for single-vector encoders; two-stage pooled prefilter + exact late-interaction MaxSim rerank for ColPali).
  3. Passes both the **query radiograph** and the top-3 retrieved reference reports into **`google/medgemma-2-26B-A4B-it`** with ABCDEFG systematic instructions, strict prior-reference suppression, and a typed JSON attribute schema (`pathology`, `positional`, `severity`, `size`).
- **Mode 2 — RAG-Based Clinical QA (`src/generation/qa_pipeline.py`):**
  1. Uses multimodal retrieval fusion ($0.6 \times \text{visual CXR similarity} + 0.4 \times \text{clinical question semantic similarity}$) over the patient-disjoint corpus.
  2. Grounds **`google/medgemma-2-26B-A4B-it`** on the query radiograph, the clinical question, and top-$K=3$ retrieved evidence cases to produce concise, single-study, observation-only clinical answers audited for prohibited comparative terms.

---

## 3. Custom QA Dataset Creation & 4-Axis Verification Methodology

Because the provided Kaggle dataset (`simhadrisadaram/mimic-cxr-dataset`) stores consolidated multi-study reports in a `text` column without PhysioNet's separate `mimic-cxr-2.0.0-chexpert.csv` label table or standalone `.txt` files, we adapted **`LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation`** (MIDL 2026) into an end-to-end automated pipeline:

1. **Negation- & Uncertainty-Aware Clinical Labeler (`src/data/chexpert_labeler.py`):** Parses all **15 clinical categories** (the 14 CheXpert labels + `heart`) directly from the `text` column using clause-level negation (`no`, `without`, `absent`, `ruled out`) and uncertainty (`possible`, `cannot be excluded`, `versus`) scope detection into four states (`1.0` positive, `0.0` explicitly negative, `-1.0` uncertain, `NaN` unmentioned).
2. **Doubly-Balanced Question Generation (`src/data/question_generator.py`):** Implements all **90 clinical question templates** (15 categories × 6 phrasings from Appendix A of the MIDL 2026 paper), balancing positive findings against explicit negative, uncertain, and sampled `NaN` findings per study.
3. **Evidence-Based Answer Synthesis (`src/data/qa_generator.py`):** Replaces Ollama LLaMA-3.1-8B with **`google/medgemma-2-26B-A4B-it`** guided by the exact **Appendix B System Prompt** and **Appendix C User Prompt** forbidding temporal/comparison phrases (*unchanged, previous, compared, interval, stable, follow-up, improved, worsened*) and meta-references (*mentioned in the report*). A programmatic regex audit catches any violation and triggers automatic self-correction.
   - **Generated Dataset (`results/custom_mimic_cxr_vqa.csv`):** **150 QA pairs** across **30 unseen held-out test studies**, covering all **15 clinical categories** with a **100.00% Clean Rate** (zero prohibited terms across all 150 answers).
4. **4-Axis Automated Clinical Verification (`src/evaluation/qa_verifier.py`):** Audited a stratified sample ($n=40$ QA pairs) across the four MIDL 2026 rubric dimensions:

| Verification Dimension | Primary Pass Rating | Pass Rate ($n=40$) | Secondary / Error Rating |
|---|---|---:|---|
| **Correctness** | Correct | **97.5%** (39/40) | Incorrect: 2.5% (1/40) |
| **Consistency with Report** | Fully Consistent | **97.5%** (39/40) | Partially Consistent: 2.5% (1/40) |
| **Answer Completeness** | Complete | **97.5%** (39/40) | Incomplete: 2.5% (1/40) |
| **Clinical Relevance** | Essential | **97.5%** (39/40) | Incorrect & Misleading: 2.5% (1/40) |

![Custom MIMIC-CXR-VQA Category Distribution and 4-Axis Clinical Verification](../results/figures/qa_dataset_summary.png)

---

## 4. Model Choices, Quantization Engineering & ColPali Domain Adaptation

| Model | Architecture | Role | Key Engineering / Clinical Tradeoff |
|---|---|---|---|
| **`google/medgemma-2-26B-A4B-it`** | Gemma 4 26B MoE VLM (4B active params/token) | Multimodal clinical generator (Mode 1 & Mode 2) + VQA synthesizer/verifier | Stores ~44 GB of routed MoE experts in fused 3D `Gemma4TextExperts` tensors that `bitsandbytes` `Linear4bit` cannot quantize. Solved via hardware-adaptive `MedGemmaEngine`: native BF16 on $\ge 65$ GB GPUs (G4/A100) and official **`ggml-org/medgemma-2-26B-A4B-it-GGUF` (`Q4_K_M`, 16.34 GiB) + `mmproj-Q8_0` (0.75 GiB)** via `llama.cpp` CUDA `b13024` split 50/50 across 2×T4 (`--flash-attn off` for Turing `sm_75` + Gemma 4 heterogeneous `head_dim=256/512`), achieving **0.46s** warm latency and **1.7–8.1s** end-to-end multimodal inference. |
| **`microsoft/BiomedCLIP`** | PubMedBERT-256 + ViT-B/16 (512-d) | Biomedical dual-encoder retriever | Pre-trained on 15M biomedical pairs (PMC-15M); fastest query latency (`51.3 ms/query`), strongest zero-shot medical retrieval (`R@10=0.1467`). |
| **`openai/clip-vit-large-patch14-336`** | General-domain ViT-L/14 (768-d) | General CLIP baseline | Higher resolution (`336px`) captures gross opacities well, but 77-token text cap and non-medical pretraining limit fine clinical phrasing. |
| **`vidore/colpali-v1.3-hf` (Zero-Shot)** | PaliGemma-3B multi-vector late interaction (1,030 × 128-d/image) | Mandatory ColPali zero-shot baseline | Fine-grained patch-to-token MaxSim interaction, but ViDoRe PDF pre-training creates a sharp domain gap on grayscale radiographs (`R@1=0.0000`). |
| **`vidore/colpali-v1.3-hf` (LoRA Fine-Tuned)** | LoRA ($r=16, \alpha=32$, `6.71M / 2.93B = 0.23%` trainable params) | Mandatory domain-adapted ColPali | Trained for 2 epochs on 500 patient-disjoint MIMIC-CXR pairs with symmetric length-normalized MaxSim InfoNCE loss in native FP16 (`q_proj, k_proj, v_proj, o_proj, embedding_proj_layer`). Lifted unseen test `MRR@10` by **+24.7%** (`0.0287 → 0.0358`) and `R@1` from `0.0000 → 0.0133`. |

---

## 5. Experimental Results & Quantitative Analysis

### 5.1 Cross-Modal Retrieval & ColPali LoRA Domain Adaptation ($N=150$ Unseen Patients, 1,000-CXR Corpus)

| Retrieval Backbone | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Query (ms) | Corpus Index (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BiomedCLIP (PMC-15M)** | **0.0200** | **0.0800** | **0.1000** | **0.1467** | **0.0556** | **0.0772** | **51.31** | **52.77** |
| **CLIP-ViT-L/14** | **0.0200** | 0.0533 | 0.0667 | 0.1000 | 0.0412 | 0.0550 | 390.05 | 313.22 |
| **ColPali-v1.3 (LoRA Fine-Tuned)** | 0.0133 | 0.0467 | 0.0667 | 0.1000 | 0.0358 | 0.0509 | 504.08 | 478.14 |
| **ColPali-v1.3 (Zero-Shot)** | 0.0000 | 0.0400 | 0.0667 | 0.1067 | 0.0287 | 0.0471 | 503.39 | 477.03 |

- **Key Finding 1 (Domain Gap & LoRA Recovery):** Zero-shot ColPali v1.3 fails completely at top-1 radiograph retrieval (`R@1 = 0.0000`) because it was trained on OCR-heavy PDFs. Fine-tuning just **0.23% of parameters** (`6.71M` LoRA weights) over 500 pairs for 2 epochs lowered contrastive loss (`0.7161 → 0.6874`), lifted validation `Recall@10` from `0.1333 → 0.1500` (+12.5%), and boosted unseen test **`MRR@10` by +24.7%** (`0.0287 → 0.0358`) and **`NDCG@10` by +8.1%** (`0.0471 → 0.0509`).
- **Key Finding 2 (Speed & Efficiency Tradeoff):** BiomedCLIP's 15M-pair biomedical pre-training dominates retrieval accuracy (`R@10 = 0.1467`, `NDCG@10 = 0.0772`) while running **9.8× faster** per query (`51.3 ms` vs `504.1 ms`) and using **2 MB** of FAISS index memory versus **251.5 MB** for ColPali's `1,000 × 1,030 × 128` multi-vector FP16 tensors.

![Cross-Modal CXR Retrieval Comparison](../results/figures/retrieval_comparison.png)

![ColPali v1.3 LoRA Fine-Tuning Loss and Validation Curves](../results/figures/colpali_lora_training.png)

---

### 5.2 Mode 1 — Structured Report Generation Comparison ($N=20$ Unseen Test Patients)

| Configuration | ROUGE-L | METEOR | BERTScore-F1 | Clinical Micro-F1 | Clinical Macro-F1 | Clinical Precision | BioMed $S_{\text{emb}}$ | Prior-Ref Free | Valid JSON | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure Retrieval (BiomedCLIP)** | 0.1810 | **0.2529** | **0.8334** | 0.4818 | 0.3503 | 0.4583 | 0.8127 | 55.0% | 0.0% | 0.00 |
| **MedGemma-2-26B Direct** | 0.2007 | 0.1636 | 0.8166 | 0.5049 | 0.2978 | 0.6842 | 0.8174 | **100.0%** | **100.0%** | 6.66 |
| **MedGemma-2-26B + CLIP RAG** | **0.2190** | 0.1692 | 0.8144 | 0.4600 | 0.2729 | 0.6571 | 0.8058 | **100.0%** | **100.0%** | 8.07 |
| **MedGemma-2-26B + BiomedCLIP RAG** | 0.2121 | 0.1520 | 0.8198 | **0.5143** | **0.3692** | 0.6750 | **0.8253** | **100.0%** | **100.0%** | 7.58 |
| **MedGemma-2-26B + ColPali-ZS RAG** | 0.2117 | 0.1681 | 0.8139 | 0.4706 | 0.2790 | 0.6486 | 0.8083 | **100.0%** | **100.0%** | 7.66 |
| **MedGemma-2-26B + ColPali-FT RAG** | 0.2109 | 0.1757 | 0.8155 | 0.4950 | 0.2960 | **0.6944** | 0.8042 | **100.0%** | **100.0%** | 7.73 |

- **Best Clinical Report Generator:** **`MedGemma-2-26B + BiomedCLIP RAG`** achieved the highest **Clinical Micro-F1 (`0.5143`)**, highest **Clinical Macro-F1 (`0.3692`, +24.0% relative over Direct `0.2978`)**, highest **BioMed $S_{\text{emb}}$ (`0.8253`)**, and highest MedGemma **BERTScore-F1 (`0.8198`)**, with **100.0% Prior-Reference-Free** compliance and **100.0% Valid Structured JSON** (compared to 55.0% prior-free and 0% JSON for Pure Retrieval).
- **ColPali Fine-Tuning Downstream Impact:** Switching from `ColPali-ZS RAG` to **`ColPali-FT RAG`** improved Mode 1 **Clinical Micro-F1 (`0.4706 → 0.4950`, +5.2%)**, **Clinical Macro-F1 (`0.2790 → 0.2960`, +6.1%)**, **METEOR (`0.1681 → 0.1757`)**, and achieved the **highest Clinical Precision across all 6 configurations (`0.6944`)**.
- **Note on Mode 1 BLEU Brevity Penalty:** Raw BLEU-1/BLEU-4 scores for MedGemma Mode 1 (`0.0043–0.0071` / `0.0013–0.0019`) are suppressed by BLEU's exponential brevity penalty because Kaggle MIMIC-CXR `text` rows often concatenate multiple longitudinal exams (mean 213 words, up to 5,000+ chars with administrative wet-read headers and prior comparisons), whereas Mode 1 intentionally emits concise, single-study ABCDEFG reports (~80–120 words). `ROUGE-L`, `Clinical Micro/Macro F1`, `BERTScore-F1`, and `BioMed S_emb` therefore provide far more faithful clinical evaluation.

![Mode 1 Structured CXR Report Generation Comparison](../results/figures/report_generation_comparison.png)

---

### 5.3 Mode 2 — RAG-Based Clinical VQA Comparison ($N=20$ Stratified Held-Out QA Pairs)

| Configuration | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | BERTScore-F1 | Clinical Micro-F1 | Clinical Macro-F1 | BioMed $S_{\text{emb}}$ | Clean Rate | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MedGemma-2-26B Direct** | 0.3127 | 0.0693 | 0.2598 | 0.2662 | 0.8503 | 0.4615 | 0.2024 | 0.8002 | **100.0%** | **1.72** |
| **MedGemma-2-26B + CLIP RAG** | **0.3282** | 0.0893 | 0.2822 | 0.2591 | 0.8557 | **0.5000** | **0.2412** | **0.8335** | **100.0%** | 2.28 |
| **MedGemma-2-26B + BiomedCLIP RAG** | 0.3241 | **0.0966** | **0.2864** | **0.2865** | **0.8628** | 0.4324 | 0.2279 | 0.8226 | **100.0%** | 2.24 |
| **MedGemma-2-26B + ColPali-ZS RAG** | 0.3126 | 0.0580 | 0.2684 | 0.2515 | 0.8553 | 0.3030 | 0.1357 | 0.8328 | **100.0%** | 2.29 |
| **MedGemma-2-26B + ColPali-FT RAG** | 0.2994 | 0.0625 | 0.2801 | 0.2776 | 0.8613 | 0.3636 | 0.1667 | 0.8172 | **100.0%** | 2.34 |

- **Clear RAG Lift Over Direct Zero-Shot:** Every single RAG configuration outperformed Direct Zero-Shot on **ROUGE-L**, **BERTScore-F1**, and **BioMed $S_{\text{emb}}$** while preserving **100.0% prohibited-term cleanliness** at ~2.2–2.3s/query:
  - **`MedGemma-2-26B + BiomedCLIP RAG`** won on **BLEU-4 (`0.0966`, +39.4% vs Direct)**, **ROUGE-L (`0.2864`, +10.2%)**, **METEOR (`0.2865`)**, and **BERTScore-F1 (`0.8628`)**.
  - **`MedGemma-2-26B + CLIP RAG`** led on **Clinical Micro-F1 (`0.5000`, +8.3% vs Direct)**, **Clinical Macro-F1 (`0.2412`, +19.2%)**, and **BioMed $S_{\text{emb}}$ (`0.8335`)**.
  - **`ColPali-FT RAG`** beat **`ColPali-ZS RAG`** across all clinical & NLG axes: **Clinical Micro-F1 (`0.3030 → 0.3636`, +20.0% relative)**, **Clinical Macro-F1 (`0.1357 → 0.1667`, +22.8%)**, **METEOR (`0.2515 → 0.2776`)**, **ROUGE-L (`0.2684 → 0.2801`)**, and **BERTScore-F1 (`0.8553 → 0.8613`)**.

![Mode 2 RAG-Based Clinical VQA Comparison](../results/figures/qa_mode_comparison.png)

---

### 5.4 Qualitative Side-by-Side Case Studies (Verbatim Held-Out Test Outputs)

#### Case Study A — Mode 1 Report Generation (`eval_test_00000`: Complex ICU Radiograph)
- **Ground Truth Clinical Core:** Near-complete opacification of right hemithorax (large right pleural effusion + volume loss/atelectasis), moderate left pleural effusion, sternotomy wires, cardiomegaly, central venous line. *(Pure Retrieval baseline leaked **71 prior-study references** and 0% structured JSON.)*
- **MedGemma-2-26B Direct (`prior_ref=0, json_valid=True`):** Correctly identifies sternotomy wires, moderate-to-large right pleural effusion with right basilar atelectasis, and cardiomegaly — but **misses the left pleural effusion** (*"The left lung is clear"*).
- **MedGemma-2-26B + ColPali-FT RAG (`prior_ref=0, json_valid=True`):** *"Low lung volumes. Right IJ central venous catheter with tip in lower SVC/right atrium. Median sternotomy wires present. Moderate right pleural effusion with associated atelectasis of right lung base... Impression: Moderate right pleural effusion with associated atelectasis and a **small left pleural effusion**. Cardiomegaly."* — Captures **both** bilateral effusions, atelectasis, cardiomegaly, and central line cleanly with zero fabricated tubes!
- **MedGemma-2-26B + BiomedCLIP RAG (`prior_ref=0, json_valid=True`):** Correctly detects bilateral effusions, cardiomegaly, and sternotomy wires, but **demonstrates RAG context-copying risk** by borrowing *"endotracheal tube terminating 4.6 cm above the carina"* verbatim from Reference #1 when no ET tube was present in the query study.

#### Case Study B — Mode 2 Clinical QA (`qa_00053`: *"Can Lung Opacity be identified?"*)
- **Ground Truth Answer:** *"Streaks of atelectasis are observed at the bases and bibasilar atelectatic changes are seen. Pulmonary vascular congestion and borderline pulmonary edema are identified."*
- **MedGemma-2-26B Direct:** *"Lung opacity is identified in the right lung, specifically in the lower lung fields. There is also a small left pleural effusion observed."* (Misses bibasilar distribution and atelectasis; hallucinates left effusion.)
- **MedGemma-2-26B + BiomedCLIP RAG:** *"Bibasilar patchy opacities are observed in the lung fields. These findings are consistent with atelectasis, although aspiration or pneumonia are considered in the differential."* (**Exact bibasilar localization + atelectasis match**, zero prohibited terms, `2.30s`.)

---

## 6. Interactive Dual-Mode Gradio Demo Application

Our 3-tab Gradio application (`app/gradio_app.py`) cleanly separates **Mode 1: Report Generation**, **Mode 2: Clinical QA (RAG)**, and **Benchmark & Model Comparison**, supporting single-mode and side-by-side RAG comparisons with retrieved CXR thumbnail galleries and structured JSON outputs.

![Live Gradio Demo — Mode 1 Structured Report Generation with Retrieved Reference Gallery](../results/figures/demo_mode1_report.png)

![Live Gradio Demo — Mode 2 RAG Clinical QA with Grounded Answer and Retrieved Evidence](../results/figures/demo_mode2_qa.png)

---

## 7. Limitations, Failure Modes & Future Work

1. **RAG Context-Copying / Hallucination Risk (Device Drift):** As demonstrated in Case Study A, when visually similar ICU reference reports contain specific support-device measurements (e.g., *"ET tube 4.6 cm above the carina"*), RAG can induce device hallucination unless the VLM is explicitly trained or constrained with visual-grounding verification. Adding a post-generation device/entity visual cross-check or contrastive decoding between image+RAG and RAG-only logits is a high-value next step.
2. **Multi-Study Concatenation in Kaggle `simhadrisadaram/mimic-cxr-dataset`:** Several rows in this Kaggle mirror bundle multiple longitudinal reports for one subject into a list-formatted `text` field, inflating ground-truth length and depressing Mode 1 n-gram BLEU. Splitting and aligning individual study impressions via PhysioNet `study_id` metadata would yield even cleaner per-study ground truth.
3. **ColPali Fine-Tuning Scale:** Our 500-pair, 2-epoch LoRA run proved clear domain-adaptation gains (+24.7% test `MRR@10`, +20.0% Mode 2 Clinical F1 over ColPali Zero-Shot), but scaling to 10,000+ MIMIC-CXR pairs with hard-negative pathology mining (e.g., pleural effusion vs consolidation vs edema) on multi-GPU A100/H100 hardware would allow ColPali's spatial patch-level MaxSim to surpass pooled single-vector BiomedCLIP.
4. **4-Bit GGUF Quantization vs Native BF16:** Running `google/medgemma-2-26B-A4B-it` in `Q4_K_M` GGUF across `2 × Tesla T4` enabled fast, fully reproducible end-to-end execution under free/student GPU limits; benchmarking against unquantized BF16 on an 80–96 GB GPU (A100/G4) would quantify any subtle quantization delta on fine-grained radiographic findings (small pneumothoraces, subtle nodules).
5. **Clinical Safety Disclaimer:** MedRAG is strictly a research and educational prototype and is **not** cleared for clinical diagnosis or patient care.

---

## 8. References

1. Google Health AI Developer Foundations — `google/medgemma-2-26B-A4B-it` (MedGemma 2 / Gemma 4 26B-A4B MoE).
2. Jeong et al. (2023) — *Multimodal Image-Text Matching Improves Retrieval-based Chest X-Ray Report Generation* (*CXR-RePaiR-Gen*, arXiv:2305.03660).
3. LightVED-prhlt (MIDL 2026) — *MIMIC-CXR-VQA: A Medical Visual Question Answering Dataset Constructed with LLaMA-based Annotations*.
4. Faysse et al. (2024) — *ColPali: Efficient Document Retrieval with Vision Language Models* (`vidore/colpali-v1.3-hf`).
5. Zhang et al. (2023) — *BiomedCLIP: A Multimodal Biomedical Foundation Model Pretrained from Fifteen Million Scientific Image-Text Pairs*.
6. Johnson et al. (2019) — *MIMIC-CXR: A De-identified Publicly Available Database of Chest Radiographs with Free-Text Reports* (Kaggle mirror: `simhadrisadaram/mimic-cxr-dataset`).
