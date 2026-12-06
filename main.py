"""MedRAG CLI Entrypoint — Benchmark, Report Generation, Clinical QA, and Gradio Demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import MedRAGConfig
from src.evaluation.benchmark_runner import run_full_experiment_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MedRAG: Dual-Mode Chest X-Ray Report Generation & RAG Clinical QA System"
    )
    parser.add_argument(
        "--action",
        choices=["benchmark", "demo", "benchmark_and_demo"],
        default="benchmark_and_demo",
        help="Execution mode.",
    )
    parser.add_argument("--medgemma-id", default="google/medgemma-2-26B-A4B-it")
    parser.add_argument("--colpali-id", default="vidore/colpali-v1.3-hf")
    parser.add_argument("--corpus-size", type=int, default=2500)
    parser.add_argument("--finetune-size", type=int, default=1500)
    parser.add_argument("--eval-size", type=int, default=120)
    parser.add_argument("--use-4bit", action="store_true", help="Enable 4-bit quantization for <60GB GPUs.")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link.")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = MedRAGConfig()
    cfg.model.medgemma_model_id = args.medgemma_id
    cfg.model.colpali_model_id = args.colpali_id
    cfg.model.use_4bit_fallback = args.use_4bit
    cfg.data.corpus_size = args.corpus_size
    cfg.data.finetune_train_size = args.finetune_size
    cfg.data.eval_report_size = args.eval_size
    cfg.data.qa_eval_size = args.eval_size

    out = run_full_experiment_suite(cfg)
    print("\n=== MedRAG Benchmark Completed ===")
    print(json.dumps({k: v for k, v in out.items() if k != "pipelines"}, indent=2))

    if args.action in ("demo", "benchmark_and_demo"):
        from app.gradio_app import build_medrag_demo

        pipes = out["pipelines"]
        sample_imgs = pipes["eval_df"]["image_path"].head(8).tolist()
        demo = build_medrag_demo(
            report_pipeline=pipes["report_pipeline"],
            qa_pipeline=pipes["qa_pipeline"],
            results_dir=cfg.data.results_dir,
            sample_images=sample_imgs,
        )
        demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
