"""Memory-safe, resumable end-to-end Colab runner for MedRAG.

Automatically adapts precision and memory staging to the allocated GPU:
  - G4 (96 GB) / A100 (80 GB): Native BF16 for MedGemma-2-26B-A4B-it & ColPali LoRA
  - L4 (24 GB) / A100 (40 GB): 4-bit NF4 MedGemma-2-26B + BF16 ColPali LoRA
  - T4 (15 GB + 12.7 GB RAM):  4-bit QLoRA ColPali (FP16) + staged retriever precomputation
                               + full VRAM/RAM release before loading 4-bit NF4 MedGemma-2-26B-A4B-it

Every stage checkpoints directly to Google Drive (`/content/drive/MyDrive/MedRAG_Results`) so
progress is 100% durable and resumable.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.config import MedRAGConfig
from src.data.dataset_loader import (
    build_patient_disjoint_splits,
    count_prior_references,
    download_mimic_cxr_kaggle,
    load_mimic_cxr_dataframe,
)
from src.data.qa_generator import audit_prohibited_terms, generate_custom_qa_dataset
from src.evaluation.metrics import (
    compute_clinical_entity_metrics,
    compute_nlg_metrics,
    compute_prior_reference_leakage,
    compute_retrieval_metrics,
)
from src.evaluation.plotting import generate_all_figures
from src.evaluation.qa_verifier import verify_qa_dataset
from src.generation.medgemma_engine import MedGemmaEngine
from src.generation.prompts import (
    QA_SYSTEM_PROMPT,
    REPORT_SYSTEM_PROMPT,
    build_qa_direct_prompt,
    build_qa_rag_prompt,
    build_report_direct_prompt,
    build_report_rag_prompt,
)
from src.generation.report_pipeline import parse_structured_report
from src.retrieval.base import RetrievalHit
from src.retrieval.biomedclip_retriever import BiomedCLIPRetriever
from src.retrieval.clip_retriever import CLIPRetriever
from src.retrieval.colpali_finetune import finetune_colpali_lora
from src.retrieval.colpali_retriever import ColPaliRetriever


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sync_to_drive(results_dir: Path, drive_out: Path) -> None:
    try:
        drive_out.mkdir(parents=True, exist_ok=True)
        for f in results_dir.glob("*"):
            if f.is_file():
                shutil.copy2(f, drive_out / f.name)
        fig_dir = results_dir / "figures"
        if fig_dir.exists():
            shutil.copytree(fig_dir, drive_out / "figures", dirs_exist_ok=True)
    except Exception as e:
        print(f"[Drive sync warning] {e}", flush=True)


def run_all() -> None:
    t_global = time.perf_counter()
    cfg = MedRAGConfig()
    cfg.ensure_dirs()
    results_dir = cfg.data.results_dir
    if Path("/content/drive/MyDrive").exists():
        drive_out = Path("/content/drive/MyDrive/MedRAG_Results")
    elif Path("/kaggle/working").exists():
        drive_out = Path("/kaggle/working/MedRAG_Results")
    else:
        drive_out = Path("/content/MedRAG_Results")
    drive_out.mkdir(parents=True, exist_ok=True)

    # Restore any previously checkpointed stage artifacts from Google Drive for seamless resume
    for fname in (
        "retrieval_benchmark.json",
        "index_stats.json",
        "precomputed_report_hits.json",
        "colpali_training_history.json",
        "custom_mimic_cxr_vqa.csv",
        "qa_verification_summary.json",
        "report_predictions_raw.json",
        "qa_predictions_raw.json",
    ):
        src_f = drive_out / fname
        dst_f = results_dir / fname
        if src_f.exists() and not dst_f.exists():
            shutil.copy2(src_f, dst_f)
            print(f"[Resume] Restored {fname} from Drive", flush=True)

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    per_gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if torch.cuda.is_available() else 0.0
    total_vram_gb = (
        sum(torch.cuda.get_device_properties(i).total_memory for i in range(gpu_count)) / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== MedRAG End-to-End Pipeline | GPU: {gpu_count}x {gpu_name} ({total_vram_gb:.1f} GB total VRAM) ===", flush=True)

    # Adaptive RAM- & disk-safe sizing based on per-GPU VRAM (keeps Kaggle T4x2 fast & well under 30GB RAM / 19.5GB working quota)
    if per_gpu_vram_gb >= 65.0:
        cfg.data.corpus_size = 2500
        cfg.data.finetune_train_size = 1500
        cfg.data.finetune_val_size = 250
        cfg.data.eval_retrieval_size = 250
        cfg.data.eval_report_size = 60
        cfg.data.qa_source_studies = 120
        cfg.data.qa_eval_size = 60
        cfg.data.qa_verify_size = 100
        cfg.lora.num_epochs = 2
    elif per_gpu_vram_gb >= 20.0:
        cfg.data.corpus_size = 2000
        cfg.data.finetune_train_size = 1000
        cfg.data.finetune_val_size = 200
        cfg.data.eval_retrieval_size = 200
        cfg.data.eval_report_size = 40
        cfg.data.qa_source_studies = 80
        cfg.data.qa_eval_size = 40
        cfg.data.qa_verify_size = 60
        cfg.lora.num_epochs = 2
    else:
        # Single T4 or Kaggle T4x2 (14.6 GB/GPU, 30 GB RAM): statistically solid, RAM-safe, & fast (~20-30 min total)
        cfg.data.corpus_size = 1000
        cfg.data.finetune_train_size = 500
        cfg.data.finetune_val_size = 120
        cfg.data.eval_retrieval_size = 150
        cfg.data.eval_report_size = 20
        cfg.data.qa_source_studies = 30
        cfg.data.qa_eval_size = 20
        cfg.data.qa_verify_size = 40
        cfg.lora.num_epochs = 2

    hw_info = {
        "gpu_name": f"{gpu_count}x {gpu_name}" if gpu_count > 1 else gpu_name,
        "vram_gb": round(total_vram_gb, 2),
        "medgemma_model_id": cfg.model.medgemma_model_id,
        "colpali_model_id": cfg.model.colpali_model_id,
        "precision": "BF16 (Native)" if per_gpu_vram_gb >= 65.0 else "GGUF Multimodal",
        "corpus_size": cfg.data.corpus_size,
        "finetune_train_size": cfg.data.finetune_train_size,
        "eval_retrieval_size": cfg.data.eval_retrieval_size,
        "eval_report_size": cfg.data.eval_report_size,
        "qa_eval_size": cfg.data.qa_eval_size,
    }
    (results_dir / "hardware_config.json").write_text(json.dumps(hw_info, indent=2), encoding="utf-8")

    # =========================================================================
    # STAGE 1: Dataset loading & strictly patient-disjoint splits
    # =========================================================================
    print("\n[Stage 1/7] Loading Kaggle MIMIC-CXR & creating patient-disjoint splits...", flush=True)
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
    split_stats = {
        k: {
            "rows": len(v),
            "unique_patients": int(v["subject_id"].nunique()),
            "avg_report_words": round(float(v["report_text"].str.split().str.len().mean()), 1),
            "prior_ref_pct": round(float((v["prior_ref_count"] > 0).mean() * 100.0), 1),
        }
        for k, v in splits.items()
    }
    (results_dir / "dataset_split_stats.json").write_text(json.dumps(split_stats, indent=2), encoding="utf-8")
    print(json.dumps(split_stats, indent=2), flush=True)
    sync_to_drive(results_dir, drive_out)

    # Save sample test image paths for Gradio demo
    splits["eval_test"].head(12)[["study_uid", "subject_id", "image_path", "view_position", "report_text"]].to_csv(
        results_dir / "demo_samples.csv", index=False
    )

    # =========================================================================
    # STAGE 2: ColPali v1.3 LoRA Fine-Tuning on MIMIC-CXR
    # =========================================================================
    lora_dir = cfg.data.checkpoints_dir / "colpali_v1.3_mimic_lora"
    drive_lora = drive_out / "colpali_v1.3_mimic_lora"
    if (drive_lora / "adapter_config.json").exists() and not (lora_dir / "adapter_config.json").exists():
        shutil.copytree(drive_lora, lora_dir, dirs_exist_ok=True)

    if not (lora_dir / "adapter_config.json").exists():
        print("\n[Stage 2/7] Fine-tuning ColPali v1.3 with LoRA on MIMIC-CXR...", flush=True)
        history = finetune_colpali_lora(
            train_df=splits["finetune_train"],
            val_df=splits["finetune_val"],
            output_dir=lora_dir,
            model_id=cfg.model.colpali_model_id,
            cfg=cfg.lora,
            device_str=cfg.model.device,
        )
        shutil.copytree(lora_dir, drive_lora, dirs_exist_ok=True)
    else:
        print("\n[Stage 2/7] Resuming from saved ColPali LoRA checkpoint:", lora_dir, flush=True)
        history = json.loads((lora_dir / "training_history.json").read_text(encoding="utf-8"))
    (results_dir / "colpali_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    sync_to_drive(results_dir, drive_out)
    free_memory()

    # =========================================================================
    # STAGE 3: Sequential 4-Backbone Retrieval Benchmark & Precomputed Top-K Cache
    # =========================================================================
    report_eval_df = splits["eval_test"].head(cfg.data.eval_report_size).reset_index(drop=True)
    eval_texts = splits["eval_test"]["report_text"].tolist()
    eval_images = splits["eval_test"]["image_path"].tolist()

    ret_cache_file = results_dir / "precomputed_report_hits.json"
    ret_bench_file = results_dir / "retrieval_benchmark.json"
    index_stats_file = results_dir / "index_stats.json"

    if ret_bench_file.exists() and ret_cache_file.exists():
        print("\n[Stage 3/7] Loaded cached retrieval benchmark & report top-K hits.", flush=True)
        retrieval_summary = json.loads(ret_bench_file.read_text(encoding="utf-8"))
        report_hits_cache = json.loads(ret_cache_file.read_text(encoding="utf-8"))
    else:
        print("\n[Stage 3/7] Benchmarking all 4 retrieval backbones sequentially & caching corpus hits...", flush=True)
        retrieval_summary: Dict[str, Dict[str, float]] = {}
        index_stats: Dict[str, Dict[str, float]] = {}
        report_hits_cache: Dict[str, List[List[Dict[str, Any]]]] = {}

        retriever_specs = [
            ("clip", "CLIP-ViT-L/14", lambda: CLIPRetriever(model_id=cfg.model.clip_model_id, device=cfg.model.device)),
            ("biomedclip", "BiomedCLIP", lambda: BiomedCLIPRetriever(model_id=cfg.model.biomedclip_model_id, device=cfg.model.device)),
            ("colpali_zs", "ColPali-v1.3 (Zero-Shot)", lambda: ColPaliRetriever(model_id=cfg.model.colpali_model_id, adapter_path=None, device=cfg.model.device, name="ColPali-v1.3 (Zero-Shot)")),
            ("colpali_ft", "ColPali-v1.3 (LoRA Fine-Tuned)", lambda: ColPaliRetriever(model_id=cfg.model.colpali_model_id, adapter_path=lora_dir, device=cfg.model.device, name="ColPali-v1.3 (LoRA Fine-Tuned)")),
        ]

        for short_key, display_name, factory in retriever_specs:
            print(f"\n  -> Evaluating & indexing {display_name}...", flush=True)
            ret = factory()
            t0 = time.perf_counter()
            sim_mat = ret.score_text_to_image_matrix(eval_texts, eval_images)
            q_ms = round(((time.perf_counter() - t0) / max(1, len(eval_images))) * 1000.0, 2)
            metrics = compute_retrieval_metrics(sim_mat, ks=[1, 3, 5, 10])
            metrics["Query_ms"] = q_ms
            retrieval_summary[display_name] = metrics
            print(f"     Retrieval metrics: {metrics}", flush=True)

            idx_stat = ret.index_corpus(splits["corpus"])
            index_stats[display_name] = idx_stat
            print(f"     Corpus indexed: {idx_stat}", flush=True)

            # Precompute exact top-K hits for Mode 1 Report Generation eval studies
            per_study_hits = []
            for _, row in report_eval_df.iterrows():
                hits = ret.retrieve_by_image(row["image_path"], top_k=cfg.rag.top_k_report)
                per_study_hits.append([h.to_dict() for h in hits])
            report_hits_cache[short_key] = per_study_hits

            # Save ColPali-FT index to disk for quick Gradio loading later
            if short_key == "colpali_ft":
                ret.save_index(cfg.data.indices_dir / "colpali_ft_corpus.pt")

            ret.unload()
            del ret
            free_memory()

        ret_bench_file.write_text(json.dumps(retrieval_summary, indent=2), encoding="utf-8")
        index_stats_file.write_text(json.dumps(index_stats, indent=2), encoding="utf-8")
        ret_cache_file.write_text(json.dumps(report_hits_cache, indent=2), encoding="utf-8")
        sync_to_drive(results_dir, drive_out)

    # =========================================================================
    # STAGE 4: Load google/medgemma-2-26B-A4B-it with 100% Free GPU + RAM
    # =========================================================================
    if Path("/kaggle/working").exists():
        # Free ~8 GB of retriever HF weights on Kaggle before downloading 16.3 GiB MedGemma Q4_K_M GGUF
        hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        for pat in ("models--vidore--*", "models--openai--clip*"):
            for p in hf_hub.glob(pat):
                shutil.rmtree(p, ignore_errors=True)
        print("[Kaggle Disk Guard] Cleared Stage 2-3 retriever HF cache before Stage 4 GGUF download.", flush=True)
    print("\n[Stage 4/7] Loading google/medgemma-2-26B-A4B-it...", flush=True)
    free_memory()
    medgemma = MedGemmaEngine(
        model_id=cfg.model.medgemma_model_id,
        dtype=cfg.model.dtype,
        use_4bit=cfg.model.use_4bit_fallback,
    )
    hw_info["precision"] = getattr(medgemma, "quant_label", hw_info["precision"])
    hw_info["backend"] = getattr(medgemma, "backend", "transformers")
    (results_dir / "hardware_config.json").write_text(json.dumps(hw_info, indent=2), encoding="utf-8")
    sync_to_drive(results_dir, drive_out)

    # =========================================================================
    # STAGE 5: Custom MIMIC-CXR-VQA Dataset Synthesis + 4-Axis Clinical Verification
    # =========================================================================
    qa_csv = results_dir / "custom_mimic_cxr_vqa.csv"
    qa_ver_file = results_dir / "qa_verification_summary.json"
    if qa_csv.exists() and len(pd.read_csv(qa_csv)) >= 100:
        print("\n[Stage 5/7] Loading cached custom MIMIC-CXR-VQA dataset...", flush=True)
        qa_df = pd.read_csv(qa_csv)
    else:
        print("\n[Stage 5/7] Synthesizing custom MIMIC-CXR-VQA dataset (adapted LightVED-prhlt)...", flush=True)
        qa_df = generate_custom_qa_dataset(
            studies_df=splits["eval_test"],
            medgemma_engine=medgemma,
            output_csv=qa_csv,
            max_studies=min(cfg.data.qa_source_studies, len(splits["eval_test"])),
            max_questions_per_study=5,
            seed=cfg.data.random_seed,
            save_every=10,
        )
    print(f"  -> QA pairs: {len(qa_df)} | Categories: {qa_df['question_label'].nunique()} | Clean rate: {qa_df['is_clean'].mean()*100:.2f}%", flush=True)

    if not qa_ver_file.exists():
        qa_ver_summary = verify_qa_dataset(
            qa_df=qa_df,
            medgemma_engine=medgemma,
            output_json=qa_ver_file,
            sample_size=cfg.data.qa_verify_size,
            seed=cfg.data.random_seed,
        )
    else:
        qa_ver_summary = json.loads(qa_ver_file.read_text(encoding="utf-8"))
    print("  -> 4-Axis Verification:", {k: v["percentages"] for k, v in qa_ver_summary["distributions"].items()}, flush=True)
    sync_to_drive(results_dir, drive_out)

    # =========================================================================
    # STAGE 6: Mode 1 — Structured Report Generation Benchmark (6 Modes)
    # =========================================================================
    rep_bench_file = results_dir / "report_generation_benchmark.json"
    rep_preds_file = results_dir / "report_predictions_raw.json"
    qa_eval_df = qa_df.sample(n=min(cfg.data.qa_eval_size, len(qa_df)), random_state=cfg.data.random_seed).reset_index(drop=True)

    # First run Mode 1 generations with MedGemma while MedGemma is loaded
    report_modes = [
        ("Pure Retrieval (BiomedCLIP)", "pure_retrieval_biomedclip"),
        ("MedGemma-2-26B Direct", "medgemma_direct"),
        ("MedGemma-2-26B + CLIP RAG", "medgemma_clip_rag"),
        ("MedGemma-2-26B + BiomedCLIP RAG", "medgemma_biomedclip_rag"),
        ("MedGemma-2-26B + ColPali-ZS RAG", "medgemma_colpali_zs_rag"),
        ("MedGemma-2-26B + ColPali-FT RAG", "medgemma_colpali_ft_rag"),
    ]
    mode_to_ret = {
        "pure_retrieval_biomedclip": "biomedclip",
        "medgemma_clip_rag": "clip",
        "medgemma_biomedclip_rag": "biomedclip",
        "medgemma_colpali_zs_rag": "colpali_zs",
        "medgemma_colpali_ft_rag": "colpali_ft",
    }

    per_mode_rep: Dict[str, List[Dict[str, Any]]] = json.loads(rep_preds_file.read_text()) if rep_preds_file.exists() else {}
    print("\n[Stage 6/7] Running Mode 1 — Structured Report Generation across 6 configurations...", flush=True)
    for display_name, mode_key in report_modes:
        if display_name in per_mode_rep and len(per_mode_rep[display_name]) == len(report_eval_df):
            print(f"  -> Skipping cached {display_name}", flush=True)
            continue
        records = []
        for idx, row in tqdm(report_eval_df.iterrows(), total=len(report_eval_df), desc=f"Mode 1: {display_name}"):
            t0 = time.perf_counter()
            ret_key = mode_to_ret.get(mode_key)
            hits_dicts = report_hits_cache[ret_key][idx] if ret_key else []
            hits_objs = [RetrievalHit(**h) for h in hits_dicts]

            if mode_key.startswith("pure_retrieval"):
                combined = " ".join(h.report_text for h in hits_objs)
                rec = {
                    "study_uid": str(row["study_uid"]),
                    "view_position": str(row.get("view_position", "UNKNOWN")),
                    "ground_truth": str(row["report_text"]),
                    "findings": combined,
                    "impression": hits_objs[0].report_text if hits_objs else "",
                    "full_report_text": combined,
                    "structured_json": None,
                    "json_valid": False,
                    "prior_ref_count": count_prior_references(combined),
                    "context_text": combined,
                    "retrieved_top1_score": hits_dicts[0]["score"] if hits_dicts else None,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                }
            else:
                if mode_key == "medgemma_direct":
                    prompt = build_report_direct_prompt(view_position=str(row.get("view_position", "UNKNOWN")))
                else:
                    prompt = build_report_rag_prompt(hits=hits_objs, view_position=str(row.get("view_position", "UNKNOWN")))
                raw_out, _ = medgemma.generate_multimodal(
                    image=row["image_path"],
                    system_prompt=REPORT_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    max_new_tokens=cfg.model.max_new_tokens_report,
                )
                parsed = parse_structured_report(raw_out)
                rec = {
                    "study_uid": str(row["study_uid"]),
                    "view_position": str(row.get("view_position", "UNKNOWN")),
                    "ground_truth": str(row["report_text"]),
                    "findings": parsed["findings"],
                    "impression": parsed["impression"],
                    "full_report_text": parsed["full_report_text"],
                    "structured_json": parsed["structured_json"],
                    "json_valid": parsed["json_valid"],
                    "prior_ref_count": count_prior_references(parsed["full_report_text"]),
                    "context_text": " ".join(h.report_text for h in hits_objs),
                    "retrieved_top1_score": hits_dicts[0]["score"] if hits_dicts else None,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                }
            records.append(rec)

        per_mode_rep[display_name] = records
        rep_preds_file.write_text(json.dumps(per_mode_rep, indent=2), encoding="utf-8")
        sync_to_drive(results_dir, drive_out)

    # =========================================================================
    # STAGE 7: Mode 2 — RAG Clinical VQA Benchmark (5 Modes)
    # Note: Precompute multimodal QA hits per study using report_hits_cache + question
    # For exact multimodal QA retrieval, we also use the cached visual hits keyed by study_uid
    # =========================================================================
    study_uid_to_idx = {str(r["study_uid"]): i for i, r in report_eval_df.iterrows()}
    # Ensure every qa_eval study has cached hits; if a QA study was outside report_eval_df, use eval_test hits via study match
    qa_modes = [
        ("MedGemma-2-26B Direct", "medgemma_direct"),
        ("MedGemma-2-26B + CLIP RAG", "medgemma_clip_rag"),
        ("MedGemma-2-26B + BiomedCLIP RAG", "medgemma_biomedclip_rag"),
        ("MedGemma-2-26B + ColPali-ZS RAG", "medgemma_colpali_zs_rag"),
        ("MedGemma-2-26B + ColPali-FT RAG", "medgemma_colpali_ft_rag"),
    ]
    # Restrict qa_eval_df to studies present in report_eval_df so EVERY QA query has exact 4-retriever hits
    qa_in_scope = qa_df[qa_df["study_uid"].isin(study_uid_to_idx)].reset_index(drop=True)
    if len(qa_in_scope) >= 10:
        qa_eval_df = qa_in_scope.sample(n=min(cfg.data.qa_eval_size, len(qa_in_scope)), random_state=cfg.data.random_seed).reset_index(drop=True)

    qa_preds_file = results_dir / "qa_predictions_raw.json"
    per_mode_qa: Dict[str, List[Dict[str, Any]]] = json.loads(qa_preds_file.read_text()) if qa_preds_file.exists() else {}

    print(f"\n[Stage 7/7] Running Mode 2 — Clinical VQA across 5 configurations (N={len(qa_eval_df)})...", flush=True)
    for display_name, mode_key in qa_modes:
        if display_name in per_mode_qa and len(per_mode_qa[display_name]) == len(qa_eval_df):
            print(f"  -> Skipping cached {display_name}", flush=True)
            continue
        records = []
        for _, row in tqdm(qa_eval_df.iterrows(), total=len(qa_eval_df), desc=f"Mode 2: {display_name}"):
            t0 = time.perf_counter()
            ret_key = mode_to_ret.get(mode_key)
            sidx = study_uid_to_idx.get(str(row["study_uid"]), 0)
            hits_dicts = report_hits_cache[ret_key][sidx] if ret_key else []
            hits_objs = [RetrievalHit(**h) for h in hits_dicts]

            if mode_key == "medgemma_direct":
                prompt = build_qa_direct_prompt(str(row["question"]), view_position=str(row.get("view_position", "UNKNOWN")))
            else:
                prompt = build_qa_rag_prompt(str(row["question"]), hits=hits_objs, view_position=str(row.get("view_position", "UNKNOWN")))

            ans, _ = medgemma.generate_multimodal(
                image=row["image_path"],
                system_prompt=QA_SYSTEM_PROMPT,
                user_prompt=prompt,
                max_new_tokens=cfg.model.max_new_tokens_qa,
            )
            records.append(
                {
                    "qa_id": str(row["qa_id"]),
                    "category": str(row["question_label"]),
                    "label_value": str(row["question_value"]),
                    "question": str(row["question"]),
                    "ground_truth_answer": str(row["answer"]),
                    "source_report": str(row["source_report"]),
                    "answer": ans.strip(),
                    "prohibited_terms": audit_prohibited_terms(ans),
                    "retrieved_top1_score": hits_dicts[0]["score"] if hits_dicts else None,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                }
            )
        per_mode_qa[display_name] = records
        qa_preds_file.write_text(json.dumps(per_mode_qa, indent=2), encoding="utf-8")
        sync_to_drive(results_dir, drive_out)

    # Free MedGemma before computing BERTScore + BiomedCLIP S_emb metrics so GPU is 100% free!
    medgemma.unload()
    del medgemma
    free_memory()

    # Compute full metrics (BLEU-1..4, METEOR, ROUGE-L, BERTScore-F1, CheXpert-14 Clinical F1, BioMed S_emb)
    print("\n[Metrics] Computing NLG, Clinical Entity F1, BERTScore, and BioMed S_emb...", flush=True)
    biomed_scorer = BiomedCLIPRetriever(model_id=cfg.model.biomedclip_model_id, device=cfg.model.device)
    from src.evaluation.metrics import compute_semb_similarity

    report_summary: Dict[str, Dict[str, float]] = {}
    for display_name, _ in report_modes:
        recs = per_mode_rep[display_name]
        preds = [r["full_report_text"] for r in recs]
        refs = [r["ground_truth"] for r in recs]
        ctxs = [r["context_text"] for r in recs]
        nlg = compute_nlg_metrics(preds, refs, compute_bertscore=True)
        clin = compute_clinical_entity_metrics(preds, refs)
        semb = compute_semb_similarity(preds, refs, biomed_scorer)
        prior = compute_prior_reference_leakage(preds)
        row_m: Dict[str, float] = {
            **nlg,
            **clin,
            "BioMed_S_emb": semb["BioMed_S_emb"],
            "Prior_Ref_Free_Pct": prior["Prior_Ref_Free_Pct"],
            "JSON_Valid_Pct": round(float(np.mean([1.0 if r["json_valid"] else 0.0 for r in recs]) * 100.0), 2),
            "Mean_Latency_s": round(float(np.mean([r["latency_sec"] for r in recs])), 2),
        }
        if any(len(c) > 0 for c in ctxs):
            semb_ctx = compute_semb_similarity(preds, ctxs, biomed_scorer)
            row_m["Context_Grounding_S_emb"] = semb_ctx["BioMed_S_emb"]
            row_m["Context_Grounded_gt_0.70_Pct"] = semb_ctx["BioMed_S_emb_gt_0.70_pct"]
        report_summary[display_name] = row_m
    rep_bench_file.write_text(json.dumps(report_summary, indent=2), encoding="utf-8")

    # Save qualitative Report examples
    rep_qual = []
    for i in range(min(6, len(report_eval_df))):
        case = {
            "study_uid": str(report_eval_df.iloc[i]["study_uid"]),
            "view_position": str(report_eval_df.iloc[i].get("view_position", "UNKNOWN")),
            "ground_truth": str(report_eval_df.iloc[i]["report_text"]),
            "models": {dn: per_mode_rep[dn][i] for dn, _ in report_modes},
        }
        rep_qual.append(case)
    (results_dir / "report_qualitative_examples.json").write_text(json.dumps(rep_qual, indent=2), encoding="utf-8")

    qa_summary: Dict[str, Dict[str, float]] = {}
    for display_name, _ in qa_modes:
        recs = per_mode_qa[display_name]
        preds = [r["answer"] for r in recs]
        refs = [r["ground_truth_answer"] for r in recs]
        nlg = compute_nlg_metrics(preds, refs, compute_bertscore=True)
        clin = compute_clinical_entity_metrics(preds, refs)
        semb = compute_semb_similarity(preds, refs, biomed_scorer)
        qa_summary[display_name] = {
            **nlg,
            **clin,
            "BioMed_S_emb": semb["BioMed_S_emb"],
            "Prohibited_Term_Free_Pct": round(float(np.mean([1.0 if len(r["prohibited_terms"]) == 0 else 0.0 for r in recs]) * 100.0), 2),
            "Mean_Latency_s": round(float(np.mean([r["latency_sec"] for r in recs])), 2),
        }
    (results_dir / "qa_mode_benchmark.json").write_text(json.dumps(qa_summary, indent=2), encoding="utf-8")

    qa_qual = []
    for i in range(min(8, len(qa_eval_df))):
        case = {
            "qa_id": str(qa_eval_df.iloc[i]["qa_id"]),
            "category": str(qa_eval_df.iloc[i]["question_label"]),
            "label_value": str(qa_eval_df.iloc[i]["question_value"]),
            "question": str(qa_eval_df.iloc[i]["question"]),
            "ground_truth_answer": str(qa_eval_df.iloc[i]["answer"]),
            "models": {dn: per_mode_qa[dn][i] for dn, _ in qa_modes},
        }
        qa_qual.append(case)
    (results_dir / "qa_qualitative_examples.json").write_text(json.dumps(qa_qual, indent=2), encoding="utf-8")

    biomed_scorer.unload()
    del biomed_scorer
    free_memory()

    # Generate all 5 publication figures & export zip bundle to Drive
    generate_all_figures(results_dir)
    sync_to_drive(results_dir, drive_out)
    zip_path = shutil.make_archive(str(drive_out / "medrag_results_bundle"), "zip", root_dir=str(results_dir))
    elapsed_min = round((time.perf_counter() - t_global) / 60.0, 2)
    print(f"\n=== ALL_STAGES_COMPLETE in {elapsed_min} min! Bundle: {zip_path} ===", flush=True)


if __name__ == "__main__":
    run_all()
