"""Interactive Dual-Mode Gradio Web Application for MedRAG.

Clearly separates:
  - Tab 1: Mode 1 — Structured Chest X-Ray Report Generation (with Side-by-Side Comparison)
  - Tab 2: Mode 2 — RAG-Based Clinical Question Answering (with Retrieved Evidence Gallery)
  - Tab 3: Benchmark & Model Comparison Dashboard (real Colab Pro G4 evaluation results)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd
from PIL import Image

from src.generation.qa_pipeline import ClinicalQAPipeline
from src.generation.report_pipeline import ReportGenerationPipeline

REPORT_MODE_CHOICES = [
    ("MedGemma-2-26B + ColPali (LoRA Fine-Tuned) RAG", "medgemma_colpali_ft_rag"),
    ("MedGemma-2-26B + ColPali (Zero-Shot) RAG", "medgemma_colpali_zs_rag"),
    ("MedGemma-2-26B + BiomedCLIP RAG", "medgemma_biomedclip_rag"),
    ("MedGemma-2-26B + CLIP RAG", "medgemma_clip_rag"),
    ("MedGemma-2-26B Direct (Zero-Shot)", "medgemma_direct"),
    ("Pure Retrieval Baseline (BiomedCLIP / CXR-RePaiR)", "pure_retrieval_biomedclip"),
]

QA_MODE_CHOICES = [
    ("MedGemma-2-26B + ColPali (LoRA Fine-Tuned) RAG", "medgemma_colpali_ft_rag"),
    ("MedGemma-2-26B + ColPali (Zero-Shot) RAG", "medgemma_colpali_zs_rag"),
    ("MedGemma-2-26B + BiomedCLIP RAG", "medgemma_biomedclip_rag"),
    ("MedGemma-2-26B + CLIP RAG", "medgemma_clip_rag"),
    ("MedGemma-2-26B Direct (No RAG)", "medgemma_direct"),
]

PRESET_QUESTIONS = [
    "Is Pleural Effusion present?",
    "Is Cardiomegaly present?",
    "Are there signs of Atelectasis?",
    "Is Pneumothorax present?",
    "Is Lung Opacity or Consolidation observed?",
    "Which support devices are visible in the radiograph?",
    "Are there signs of Pulmonary Edema?",
    "Are there any acute cardiopulmonary abnormalities present?",
]


def _format_retrieved_markdown(hits: List[Dict[str, Any]]) -> str:
    if not hits:
        return "_Direct zero-shot mode — no external corpus retrieval used._"
    blocks = []
    for h in hits:
        blocks.append(
            f"### Reference #{h['rank']} — `{h['retriever_name']}` (Score: **{h['score']:.4f}** | View: `{h['view_position']}`)\n"
            f"> {h['report_text']}"
        )
    return "\n\n---\n\n".join(blocks)


def _format_retrieved_gallery(hits: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    gallery = []
    for h in hits:
        p = Path(h["image_path"])
        if p.exists():
            caption = f"#{h['rank']} | Score {h['score']:.3f} | {h['view_position']}"
            gallery.append((str(p), caption))
    return gallery


def _load_benchmark_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame({"Status": ["Run benchmark suite to populate results."]})
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [{"Model / Configuration": k, **v} for k, v in data.items()]
    return pd.DataFrame(rows)


def build_medrag_demo(
    report_pipeline: ReportGenerationPipeline,
    qa_pipeline: ClinicalQAPipeline,
    results_dir: Path = Path("results"),
    sample_images: Optional[List[str]] = None,
) -> gr.Blocks:
    """Create the interactive dual-mode Gradio Blocks application."""
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"

    # Filter mode choices to only loaded retrievers
    loaded_keys = set(report_pipeline.retrievers.keys())
    key_map = {
        "medgemma_colpali_ft_rag": "colpali_ft",
        "medgemma_colpali_zs_rag": "colpali_zs",
        "medgemma_biomedclip_rag": "biomedclip",
        "medgemma_clip_rag": "clip",
        "pure_retrieval_biomedclip": "biomedclip",
    }
    avail_report_choices = [
        (lbl, val) for lbl, val in REPORT_MODE_CHOICES if val == "medgemma_direct" or key_map.get(val) in loaded_keys
    ]
    avail_qa_choices = [
        (lbl, val) for lbl, val in QA_MODE_CHOICES if val == "medgemma_direct" or key_map.get(val) in loaded_keys
    ]

    default_report_mode = avail_report_choices[0][1]
    default_qa_mode = avail_qa_choices[0][1]

    def run_report_single(image: Image.Image, mode: str, view_pos: str, top_k: int):
        if image is None:
            return "Please upload a chest X-ray image.", "", {}, "No retrieval.", [], ""
        res = report_pipeline.generate(image=image, mode=mode, view_position=view_pos, top_k=int(top_k))
        meta = (
            f"**Mode:** `{res.mode}` | **Latency:** `{res.latency_sec:.2f}s` | "
            f"**JSON Valid:** `{res.json_valid}` | **Prior-Ref Count:** `{res.prior_ref_count}`"
        )
        return (
            res.findings,
            res.impression,
            res.structured_json or {"note": "Structured JSON not produced for this mode."},
            _format_retrieved_markdown(res.retrieved_cases),
            _format_retrieved_gallery(res.retrieved_cases),
            meta,
        )

    def run_report_compare(image: Image.Image, mode_a: str, mode_b: str, view_pos: str, top_k: int):
        if image is None:
            return "Please upload a chest X-ray image.", "Please upload a chest X-ray image."
        ra = report_pipeline.generate(image=image, mode=mode_a, view_position=view_pos, top_k=int(top_k))
        rb = report_pipeline.generate(image=image, mode=mode_b, view_position=view_pos, top_k=int(top_k))
        md_a = (
            f"### {mode_a} (`{ra.latency_sec:.2f}s` | JSON Valid: `{ra.json_valid}`)\n\n"
            f"**FINDINGS:**\n{ra.findings}\n\n**IMPRESSION:**\n{ra.impression}"
        )
        md_b = (
            f"### {mode_b} (`{rb.latency_sec:.2f}s` | JSON Valid: `{rb.json_valid}`)\n\n"
            f"**FINDINGS:**\n{rb.findings}\n\n**IMPRESSION:**\n{rb.impression}"
        )
        return md_a, md_b

    def run_qa_single(image: Image.Image, question: str, mode: str, view_pos: str, top_k: int):
        if image is None or not question.strip():
            return "Please upload a chest X-ray image and enter a clinical question.", "No retrieval.", [], ""
        res = qa_pipeline.answer(image=image, question=question.strip(), mode=mode, view_position=view_pos, top_k=int(top_k))
        meta = (
            f"**Mode:** `{res.mode}` | **Latency:** `{res.latency_sec:.2f}s` | "
            f"**Evidence Cases:** `{len(res.retrieved_cases)}` | "
            f"**Prohibited Terms:** `{'None (Clean)' if not res.prohibited_terms else ', '.join(res.prohibited_terms)}`"
        )
        return (
            res.answer,
            _format_retrieved_markdown(res.retrieved_cases),
            _format_retrieved_gallery(res.retrieved_cases),
            meta,
        )

    def run_qa_compare(image: Image.Image, question: str, mode_a: str, mode_b: str, view_pos: str, top_k: int):
        if image is None or not question.strip():
            return "Upload image & enter question.", "Upload image & enter question."
        ra = qa_pipeline.answer(image=image, question=question.strip(), mode=mode_a, view_position=view_pos, top_k=int(top_k))
        rb = qa_pipeline.answer(image=image, question=question.strip(), mode=mode_b, view_position=view_pos, top_k=int(top_k))
        return (
            f"### {mode_a} (`{ra.latency_sec:.2f}s`)\n\n{ra.answer}",
            f"### {mode_b} (`{rb.latency_sec:.2f}s`)\n\n{rb.answer}",
        )

    with gr.Blocks(title="MedRAG — Dual-Mode Chest X-Ray Intelligence System", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # MedRAG — Multi-Modal Chest X-Ray Intelligence System
            **Dual-Mode Architecture:** Independent **Report Generation Mode** (`image → structured medical report`) and **RAG-Based Clinical QA Mode** (`image + question → retrieved evidence + grounded answer`).  
            **Powered by:** `google/medgemma-2-26B-A4B-it` (Native BF16) + **ColPali v1.3** (Zero-Shot & LoRA Fine-Tuned) + **BiomedCLIP** + **OpenAI CLIP ViT-L/14**.  
            *For research and educational use only — not a substitute for board-certified clinical diagnosis.*
            """
        )

        with gr.Tabs():
            # ==================== TAB 1: MODE 1 (REPORT GENERATION) ====================
            with gr.Tab("Mode 1: Report Generation"):
                with gr.Row():
                    with gr.Column(scale=4):
                        rep_img = gr.Image(type="pil", label="Upload Chest Radiograph (CXR)", height=360)
                        rep_mode = gr.Dropdown(
                            choices=avail_report_choices,
                            value=default_report_mode,
                            label="Generation Pipeline / Retriever",
                        )
                        with gr.Row():
                            rep_view = gr.Dropdown(
                                choices=["UNKNOWN", "PA", "AP", "LATERAL"],
                                value="PA",
                                label="Projection View",
                            )
                            rep_topk = gr.Slider(1, 5, value=3, step=1, label="Top-K Retrieved Cases")
                        rep_btn = gr.Button("Generate Structured Radiology Report", variant="primary")
                        if sample_images:
                            gr.Examples(
                                examples=[[p] for p in sample_images[:6]],
                                inputs=[rep_img],
                                label="Sample Held-Out MIMIC-CXR Radiographs",
                            )

                    with gr.Column(scale=6):
                        rep_meta = gr.Markdown()
                        rep_findings = gr.Textbox(label="FINDINGS (ABCDEFG Systematic Review)", lines=6)
                        rep_impression = gr.Textbox(label="IMPRESSION", lines=3)
                        rep_json = gr.JSON(label="Structured Clinical Attributes (JSON)")

                with gr.Accordion("Retrieved Reference Evidence (RAG Grounding)", open=False):
                    rep_gallery = gr.Gallery(label="Top-K Retrieved Similar CXRs", columns=3, height=220)
                    rep_ctx_md = gr.Markdown()

                with gr.Accordion("Side-by-Side Model Comparison (Mode 1)", open=False):
                    with gr.Row():
                        cmp_rep_a = gr.Dropdown(choices=avail_report_choices, value=default_report_mode, label="Model A")
                        cmp_rep_b = gr.Dropdown(
                            choices=avail_report_choices,
                            value="medgemma_direct" if any(v == "medgemma_direct" for _, v in avail_report_choices) else default_report_mode,
                            label="Model B",
                        )
                    cmp_rep_btn = gr.Button("Compare Models Side-by-Side")
                    with gr.Row():
                        cmp_rep_out_a = gr.Markdown()
                        cmp_rep_out_b = gr.Markdown()

                rep_btn.click(
                    run_report_single,
                    inputs=[rep_img, rep_mode, rep_view, rep_topk],
                    outputs=[rep_findings, rep_impression, rep_json, rep_ctx_md, rep_gallery, rep_meta],
                )
                cmp_rep_btn.click(
                    run_report_compare,
                    inputs=[rep_img, cmp_rep_a, cmp_rep_b, rep_view, rep_topk],
                    outputs=[cmp_rep_out_a, cmp_rep_out_b],
                )

            # ==================== TAB 2: MODE 2 (RAG CLINICAL QA) ====================
            with gr.Tab("Mode 2: Clinical QA (RAG)"):
                with gr.Row():
                    with gr.Column(scale=4):
                        qa_img = gr.Image(type="pil", label="Upload Chest Radiograph (CXR)", height=360)
                        qa_question = gr.Textbox(
                            label="Clinical Question",
                            placeholder="e.g., Is Pleural Effusion present? / Which support devices are detected?",
                            lines=2,
                        )
                        qa_preset = gr.Dropdown(
                            choices=PRESET_QUESTIONS,
                            label="Quick Clinical Questions (MIMIC-CXR-VQA Templates)",
                            value=None,
                        )
                        qa_preset.change(lambda q: q or "", inputs=[qa_preset], outputs=[qa_question])
                        qa_mode = gr.Dropdown(
                            choices=avail_qa_choices,
                            value=default_qa_mode,
                            label="QA Pipeline / Retriever",
                        )
                        with gr.Row():
                            qa_view = gr.Dropdown(choices=["UNKNOWN", "PA", "AP", "LATERAL"], value="PA", label="Projection View")
                            qa_topk = gr.Slider(1, 5, value=3, step=1, label="Top-K Evidence Cases")
                        qa_btn = gr.Button("Ask Clinical Question (RAG)", variant="primary")
                        if sample_images:
                            gr.Examples(
                                examples=[[p, "Is Pleural Effusion present?"] for p in sample_images[:4]],
                                inputs=[qa_img, qa_question],
                                label="Sample Clinical VQA Queries",
                            )

                    with gr.Column(scale=6):
                        qa_meta = gr.Markdown()
                        qa_answer = gr.Textbox(label="Evidence-Based Grounded Clinical Answer", lines=6)
                        qa_gallery = gr.Gallery(label="Retrieved Multimodal Evidence Cases", columns=3, height=220)
                        qa_ctx_md = gr.Markdown()

                with gr.Accordion("Side-by-Side Model Comparison (Mode 2)", open=False):
                    with gr.Row():
                        cmp_qa_a = gr.Dropdown(choices=avail_qa_choices, value=default_qa_mode, label="Model A")
                        cmp_qa_b = gr.Dropdown(
                            choices=avail_qa_choices,
                            value="medgemma_direct" if any(v == "medgemma_direct" for _, v in avail_qa_choices) else default_qa_mode,
                            label="Model B",
                        )
                    cmp_qa_btn = gr.Button("Compare QA Models Side-by-Side")
                    with gr.Row():
                        cmp_qa_out_a = gr.Markdown()
                        cmp_qa_out_b = gr.Markdown()

                qa_btn.click(
                    run_qa_single,
                    inputs=[qa_img, qa_question, qa_mode, qa_view, qa_topk],
                    outputs=[qa_answer, qa_ctx_md, qa_gallery, qa_meta],
                )
                cmp_qa_btn.click(
                    run_qa_compare,
                    inputs=[qa_img, qa_question, cmp_qa_a, cmp_qa_b, qa_view, qa_topk],
                    outputs=[cmp_qa_out_a, cmp_qa_out_b],
                )

            # ==================== TAB 3: BENCHMARK DASHBOARD ====================
            with gr.Tab("Benchmark & Model Comparison"):
                gr.Markdown("### 1. Cross-Modal CXR Retrieval Benchmark (Patient-Disjoint Held-Out Test Set)")
                gr.Dataframe(value=_load_benchmark_df(results_dir / "retrieval_benchmark.json"), interactive=False)
                if (fig_dir / "retrieval_comparison.png").exists():
                    gr.Image(value=str(fig_dir / "retrieval_comparison.png"), label="Retrieval Comparison", interactive=False)
                if (fig_dir / "colpali_lora_training.png").exists():
                    gr.Image(value=str(fig_dir / "colpali_lora_training.png"), label="ColPali LoRA Fine-Tuning Curve", interactive=False)

                gr.Markdown("### 2. Mode 1 — Structured Report Generation Benchmark")
                gr.Dataframe(value=_load_benchmark_df(results_dir / "report_generation_benchmark.json"), interactive=False)
                if (fig_dir / "report_generation_comparison.png").exists():
                    gr.Image(value=str(fig_dir / "report_generation_comparison.png"), label="Report Generation Metrics", interactive=False)

                gr.Markdown("### 3. Mode 2 — RAG-Based Clinical VQA Benchmark")
                gr.Dataframe(value=_load_benchmark_df(results_dir / "qa_mode_benchmark.json"), interactive=False)
                if (fig_dir / "qa_mode_comparison.png").exists():
                    gr.Image(value=str(fig_dir / "qa_mode_comparison.png"), label="Clinical VQA Metrics", interactive=False)
                if (fig_dir / "qa_dataset_summary.png").exists():
                    gr.Image(value=str(fig_dir / "qa_dataset_summary.png"), label="Custom MIMIC-CXR-VQA Distribution & 4-Axis Verification", interactive=False)

    return demo
