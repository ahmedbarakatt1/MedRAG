"""End-to-end benchmark runner for MedRAG (Colab Pro G4 96GB optimized)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.config import MedRAGConfig
from src.data.dataset_loader import (
    build_patient_disjoint_splits,
    download_mimic_cxr_kaggle,
    load_mimic_cxr_dataframe,
)
from src.data.qa_generator import generate_custom_qa_dataset
from src.evaluation.metrics import (
    compute_clinical_entity_metrics,
    compute_nlg_metrics,
    compute_prior_reference_leakage,
    compute_retrieval_metrics,
    compute_semb_similarity,
)
from src.evaluation.plotting import generate_all_figures
from src.evaluation.qa_verifier import verify_qa_dataset
from src.generation.medgemma_engine import MedGemmaEngine
from src.generation.qa_pipeline import ClinicalQAPipeline
from src.generation.report_pipeline import ReportGenerationPipeline
from src.retrieval.biomedclip_retriever import BiomedCLIPRetriever
from src.retrieval.clip_retriever import CLIPRetriever
from src.retrieval.colpali_finetune import finetune_colpali_lora
from src.retrieval.colpali_retriever import ColPaliRetriever


def run_retrieval_benchmarks(
    retrievers: Dict[str, Any],
    eval_df: pd.DataFrame,
    results_dir: Path,
) -> Dict[str, Dict[str, float]]:
    """Evaluate all retrieval backbones on held-out patient-disjoint text->image CXR retrieval."""
    texts = eval_df["report_text"].tolist()
    images = eval_df["image_path"].tolist()

    summary: Dict[str, Dict[str, float]] = {}
    for label, ret in retrievers.items():
        print(f"\n[Benchmark: Retrieval] Evaluating {label} on N={len(eval_df)} held-out CXRs...")
        t0 = time.perf_counter()
        sim_mat = ret.score_text_to_image_matrix(texts, images)
        elapsed = time.perf_counter() - t0
        metrics = compute_retrieval_metrics(sim_mat, ks=[1, 3, 5, 10])
        metrics["Query_ms"] = round((elapsed / max(1, len(eval_df))) * 1000.0, 2)
        summary[label] = metrics
        print(f"  -> {label}: {metrics}")

    (results_dir / "retrieval_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_report_generation_benchmarks(
    report_pipeline: ReportGenerationPipeline,
    biomedclip: BiomedCLIPRetriever,
    eval_df: pd.DataFrame,
    results_dir: Path,
    modes: List[tuple[str, str]],
) -> Dict[str, Dict[str, float]]:
    """Run Mode 1 Report Generation benchmark across all model/RAG configurations."""
    references = eval_df["report_text"].tolist()
    summary: Dict[str, Dict[str, float]] = {}
    qualitative: List[Dict[str, Any]] = []

    per_mode_outputs: Dict[str, List[Dict[str, Any]]] = {}

    for display_name, mode_key in modes:
        print(f"\n[Benchmark: Mode 1 Report Generation] Running {display_name} on N={len(eval_df)} studies...")
        preds = []
        contexts = []
        json_valids = []
        latencies = []
        records = []

        for _, row in tqdm(eval_df.iterrows(), total=len(eval_df), desc=display_name):
            res = report_pipeline.generate(
                image=row["image_path"],
                mode=mode_key,
                view_position=str(row.get("view_position", "UNKNOWN")),
            )
            preds.append(res.full_report_text)
            ctx_text = " ".join(c["report_text"] for c in res.retrieved_cases) if res.retrieved_cases else ""
            contexts.append(ctx_text)
            json_valids.append(1.0 if res.json_valid else 0.0)
            latencies.append(res.latency_sec)
            records.append(
                {
                    "study_uid": str(row.get("study_uid", "")),
                    "image_path": str(row["image_path"]),
                    "view_position": str(row.get("view_position", "UNKNOWN")),
                    "ground_truth": str(row["report_text"]),
                    **res.to_dict(),
                }
            )

        per_mode_outputs[display_name] = records

        nlg = compute_nlg_metrics(preds, references, compute_bertscore=True)
        clin = compute_clinical_entity_metrics(preds, references)
        semb_ref = compute_semb_similarity(preds, references, biomedclip)
        prior_leak = compute_prior_reference_leakage(preds)

        row_metrics: Dict[str, float] = {
            **nlg,
            **clin,
            "BioMed_S_emb": semb_ref["BioMed_S_emb"],
            "Prior_Ref_Free_Pct": prior_leak["Prior_Ref_Free_Pct"],
            "JSON_Valid_Pct": round(float(np.mean(json_valids) * 100.0), 2),
            "Mean_Latency_s": round(float(np.mean(latencies)), 2),
        }

        # Context-grounding S_emb (CXR-RePaiR-Gen Section 4.9 hallucination check) for RAG modes
        if any(len(c) > 0 for c in contexts):
            semb_ctx = compute_semb_similarity(preds, contexts, biomedclip)
            row_metrics["Context_Grounding_S_emb"] = semb_ctx["BioMed_S_emb"]
            row_metrics["Context_Grounded_gt_0.70_Pct"] = semb_ctx["BioMed_S_emb_gt_0.70_pct"]

        summary[display_name] = row_metrics
        print(f"  -> {display_name}: {row_metrics}")

        # Save incremental checkpoint after each mode
        (results_dir / "report_generation_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save 8 rich qualitative side-by-side examples
    n_qual = min(8, len(eval_df))
    for i in range(n_qual):
        case = {
            "study_uid": str(eval_df.iloc[i].get("study_uid", f"test_{i}")),
            "view_position": str(eval_df.iloc[i].get("view_position", "UNKNOWN")),
            "ground_truth": str(eval_df.iloc[i]["report_text"]),
            "models": {},
        }
        for display_name, _ in modes:
            rec = per_mode_outputs[display_name][i]
            case["models"][display_name] = {
                "findings": rec["findings"],
                "impression": rec["impression"],
                "structured_json": rec["structured_json"],
                "json_valid": rec["json_valid"],
                "latency_sec": rec["latency_sec"],
                "retrieved_top1_score": rec["retrieved_cases"][0]["score"] if rec["retrieved_cases"] else None,
            }
        qualitative.append(case)

    (results_dir / "report_qualitative_examples.json").write_text(json.dumps(qualitative, indent=2), encoding="utf-8")
    return summary


def run_qa_benchmarks(
    qa_pipeline: ClinicalQAPipeline,
    biomedclip: BiomedCLIPRetriever,
    qa_eval_df: pd.DataFrame,
    results_dir: Path,
    modes: List[tuple[str, str]],
) -> Dict[str, Dict[str, float]]:
    """Run Mode 2 RAG-Based Clinical QA benchmark across all configurations."""
    references = qa_eval_df["answer"].tolist()
    summary: Dict[str, Dict[str, float]] = {}
    per_mode_outputs: Dict[str, List[Dict[str, Any]]] = {}

    for display_name, mode_key in modes:
        print(f"\n[Benchmark: Mode 2 Clinical QA] Running {display_name} on N={len(qa_eval_df)} QA pairs...")
        preds = []
        clean_flags = []
        latencies = []
        records = []

        for _, row in tqdm(qa_eval_df.iterrows(), total=len(qa_eval_df), desc=display_name):
            res = qa_pipeline.answer(
                image=row["image_path"],
                question=str(row["question"]),
                mode=mode_key,
                view_position=str(row.get("view_position", "UNKNOWN")),
            )
            preds.append(res.answer)
            clean_flags.append(1.0 if len(res.prohibited_terms) == 0 else 0.0)
            latencies.append(res.latency_sec)
            records.append(
                {
                    "qa_id": str(row["qa_id"]),
                    "question_label": str(row["question_label"]),
                    "question_value": str(row["question_value"]),
                    "question": str(row["question"]),
                    "ground_truth_answer": str(row["answer"]),
                    **res.to_dict(),
                }
            )

        per_mode_outputs[display_name] = records

        nlg = compute_nlg_metrics(preds, references, compute_bertscore=True)
        clin = compute_clinical_entity_metrics(preds, references)
        semb = compute_semb_similarity(preds, references, biomedclip)

        row_metrics: Dict[str, float] = {
            **nlg,
            **clin,
            "BioMed_S_emb": semb["BioMed_S_emb"],
            "Prohibited_Term_Free_Pct": round(float(np.mean(clean_flags) * 100.0), 2),
            "Mean_Latency_s": round(float(np.mean(latencies)), 2),
        }
        summary[display_name] = row_metrics
        print(f"  -> {display_name}: {row_metrics}")
        (results_dir / "qa_mode_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save 10 qualitative side-by-side QA examples
    qualitative = []
    for i in range(min(10, len(qa_eval_df))):
        row = qa_eval_df.iloc[i]
        case = {
            "qa_id": str(row["qa_id"]),
            "category": str(row["question_label"]),
            "label_value": str(row["question_value"]),
            "question": str(row["question"]),
            "ground_truth_answer": str(row["answer"]),
            "source_report": str(row["source_report"]),
            "models": {},
        }
        for display_name, _ in modes:
            rec = per_mode_outputs[display_name][i]
            case["models"][display_name] = {
                "answer": rec["answer"],
                "latency_sec": rec["latency_sec"],
                "retrieved_top1_score": rec["retrieved_cases"][0]["score"] if rec["retrieved_cases"] else None,
            }
        qualitative.append(case)

    (results_dir / "qa_qualitative_examples.json").write_text(json.dumps(qualitative, indent=2), encoding="utf-8")
    return summary


def run_full_experiment_suite(cfg: MedRAGConfig) -> Dict[str, Any]:
    """Execute the complete MedRAG pipeline end-to-end and persist all verified artifacts."""
    cfg.ensure_dirs()
    results_dir = cfg.data.results_dir

    # 1. Dataset download & patient-disjoint splits
    ds_root = download_mimic_cxr_kaggle(cfg.data.kaggle_handle)
    train_df, val_df = load_mimic_cxr_dataframe(ds_root)
    splits = build_patient_disjoint_splits(
        train_df,
        val_df,
        corpus_size=cfg.data.corpus_size,
        finetune_train_size=cfg.data.finetune_train_size,
        finetune_val_size=cfg.data.finetune_val_size,
        eval_test_size=cfg.data.eval_retrieval_size,
        seed=cfg.data.random_seed,
    )
    split_stats = {k: {"rows": len(v), "unique_patients": int(v["subject_id"].nunique())} for k, v in splits.items()}
    (results_dir / "dataset_split_stats.json").write_text(json.dumps(split_stats, indent=2), encoding="utf-8")
    print("[Dataset Splits]", json.dumps(split_stats, indent=2))

    # 2. ColPali LoRA fine-tuning on MIMIC-CXR
    lora_dir = cfg.data.checkpoints_dir / "colpali_v1.3_mimic_lora"
    if not (lora_dir / "adapter_config.json").exists():
        history = finetune_colpali_lora(
            train_df=splits["finetune_train"],
            val_df=splits["finetune_val"],
            output_dir=lora_dir,
            model_id=cfg.model.colpali_model_id,
            cfg=cfg.lora,
            device_str=cfg.model.device,
        )
    else:
        history = json.loads((lora_dir / "training_history.json").read_text())
    (results_dir / "colpali_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # 3. Initialize all 4 retrievers & run retrieval benchmark
    clip_ret = CLIPRetriever(model_id=cfg.model.clip_model_id, device=cfg.model.device)
    biomed_ret = BiomedCLIPRetriever(model_id=cfg.model.biomedclip_model_id, device=cfg.model.device)
    colpali_zs = ColPaliRetriever(model_id=cfg.model.colpali_model_id, adapter_path=None, device=cfg.model.device, name="ColPali-v1.3 (Zero-Shot)")
    colpali_ft = ColPaliRetriever(model_id=cfg.model.colpali_model_id, adapter_path=lora_dir, device=cfg.model.device, name="ColPali-v1.3 (LoRA Fine-Tuned)")

    retrieval_summary = run_retrieval_benchmarks(
        {
            "CLIP-ViT-L/14": clip_ret,
            "BiomedCLIP": biomed_ret,
            "ColPali-v1.3 (Zero-Shot)": colpali_zs,
            "ColPali-v1.3 (LoRA Fine-Tuned)": colpali_ft,
        },
        eval_df=splits["eval_test"],
        results_dir=results_dir,
    )

    # Index patient-disjoint corpus for all retrievers
    index_stats = {
        "CLIP-ViT-L/14": clip_ret.index_corpus(splits["corpus"]),
        "BiomedCLIP": biomed_ret.index_corpus(splits["corpus"]),
        "ColPali-v1.3 (Zero-Shot)": colpali_zs.index_corpus(splits["corpus"]),
        "ColPali-v1.3 (LoRA Fine-Tuned)": colpali_ft.index_corpus(splits["corpus"]),
    }
    colpali_ft.save_index(cfg.data.indices_dir / "colpali_ft_corpus.pt")
    (results_dir / "index_stats.json").write_text(json.dumps(index_stats, indent=2), encoding="utf-8")

    # Free Zero-Shot ColPali model weights after caching if needed? On 96GB G4 we have plenty,
    # but unloading ColPali-ZS after Mode 1/2 or keeping all 4 (~66 GB total) is even cleaner:
    # Let's unload ColPali-ZS only after moving its corpus tensors to CPU? No, 52 + 6.5 + 6.5 + 1.7 = 66.7 GB < 96 GB!

    # 4. Load MedGemma-2-26B-A4B-it in full BF16
    medgemma = MedGemmaEngine(
        model_id=cfg.model.medgemma_model_id,
        dtype=cfg.model.dtype,
        use_4bit=cfg.model.use_4bit_fallback,
    )

    # 5. Synthesize custom MIMIC-CXR-VQA dataset + 4-axis verification
    qa_csv = results_dir / "custom_mimic_cxr_vqa.csv"
    qa_df = generate_custom_qa_dataset(
        studies_df=splits["eval_test"],
        medgemma_engine=medgemma,
        output_csv=qa_csv,
        max_studies=min(cfg.data.qa_source_studies, len(splits["eval_test"])),
        max_questions_per_study=5,
        seed=cfg.data.random_seed,
    )
    qa_ver_summary = verify_qa_dataset(
        qa_df=qa_df,
        medgemma_engine=medgemma,
        output_json=results_dir / "qa_verification_summary.json",
        sample_size=cfg.data.qa_verify_size,
        seed=cfg.data.random_seed,
    )

    # 6. Mode 1 — Report Generation benchmark
    retriever_map = {
        "clip": clip_ret,
        "biomedclip": biomed_ret,
        "colpali_zs": colpali_zs,
        "colpali_ft": colpali_ft,
    }
    report_pipe = ReportGenerationPipeline(
        medgemma=medgemma,
        retrievers=retriever_map,
        top_k=cfg.rag.top_k_report,
        max_new_tokens=cfg.model.max_new_tokens_report,
    )
    report_eval_df = splits["eval_test"].head(cfg.data.eval_report_size).reset_index(drop=True)
    report_summary = run_report_generation_benchmarks(
        report_pipeline=report_pipe,
        biomedclip=biomed_ret,
        eval_df=report_eval_df,
        results_dir=results_dir,
        modes=[
            ("Pure Retrieval (BiomedCLIP)", "pure_retrieval_biomedclip"),
            ("MedGemma-2-26B Direct", "medgemma_direct"),
            ("MedGemma-2-26B + CLIP RAG", "medgemma_clip_rag"),
            ("MedGemma-2-26B + BiomedCLIP RAG", "medgemma_biomedclip_rag"),
            ("MedGemma-2-26B + ColPali-ZS RAG", "medgemma_colpali_zs_rag"),
            ("MedGemma-2-26B + ColPali-FT RAG", "medgemma_colpali_ft_rag"),
        ],
    )

    # 7. Mode 2 — RAG-Based Clinical QA benchmark
    qa_pipe = ClinicalQAPipeline(
        medgemma=medgemma,
        retrievers=retriever_map,
        top_k=cfg.rag.top_k_qa,
        image_weight=cfg.rag.image_weight_qa,
        text_weight=cfg.rag.text_weight_qa,
        max_new_tokens=cfg.model.max_new_tokens_qa,
    )
    qa_eval_df = qa_df.sample(n=min(cfg.data.qa_eval_size, len(qa_df)), random_state=cfg.data.random_seed).reset_index(drop=True)
    qa_summary = run_qa_benchmarks(
        qa_pipeline=qa_pipe,
        biomedclip=biomed_ret,
        qa_eval_df=qa_eval_df,
        results_dir=results_dir,
        modes=[
            ("MedGemma-2-26B Direct", "medgemma_direct"),
            ("MedGemma-2-26B + CLIP RAG", "medgemma_clip_rag"),
            ("MedGemma-2-26B + BiomedCLIP RAG", "medgemma_biomedclip_rag"),
            ("MedGemma-2-26B + ColPali-ZS RAG", "medgemma_colpali_zs_rag"),
            ("MedGemma-2-26B + ColPali-FT RAG", "medgemma_colpali_ft_rag"),
        ],
    )

    # 8. Generate all charts
    generate_all_figures(results_dir)

    return {
        "split_stats": split_stats,
        "retrieval": retrieval_summary,
        "report_generation": report_summary,
        "qa_mode": qa_summary,
        "qa_verification": qa_ver_summary,
        "pipelines": {
            "medgemma": medgemma,
            "retrievers": retriever_map,
            "report_pipeline": report_pipe,
            "qa_pipeline": qa_pipe,
            "eval_df": splits["eval_test"],
        },
    }
