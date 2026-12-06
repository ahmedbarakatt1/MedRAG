"""Publication-quality matplotlib/seaborn visualizations for MedRAG benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PALETTE = ["#4C72B0", "#55A868", "#DD8452", "#8172B3", "#C44E52", "#64B5CD"]


def plot_retrieval_comparison(retrieval_results: Dict[str, Dict[str, float]], out_path: Path) -> None:
    """Grouped bar chart comparing CLIP, BiomedCLIP, ColPali Zero-Shot, and ColPali LoRA Fine-Tuned."""
    models = list(retrieval_results.keys())
    metrics = ["Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR@10", "NDCG@10"]

    x = np.arange(len(metrics))
    width = 0.8 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(11, 5.2))
    for i, m in enumerate(models):
        vals = [retrieval_results[m].get(k, 0.0) for k in metrics]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width, label=m, color=PALETTE[i % len(PALETTE)])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_ylim(0, min(1.08, max(0.35, max(retrieval_results[m].get(k, 0.0) for m in models for k in metrics) + 0.14)))
    ax.set_title("Cross-Modal CXR Retrieval Comparison: CLIP vs BiomedCLIP vs ColPali (Zero-Shot & LoRA)")
    ax.legend(frameon=False, ncol=min(4, len(models)), loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_colpali_training_curve(history: Dict[str, Any], out_path: Path) -> None:
    """Two-panel figure: LoRA MaxSim InfoNCE loss & validation Recall@K / MRR progression."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: step loss
    steps = [s["step"] for s in history.get("step_losses", [])]
    losses = [s["loss"] for s in history.get("step_losses", [])]
    if steps:
        axes[0].plot(steps, losses, color="#4C72B0", linewidth=2.0, label="MaxSim InfoNCE Loss")
        axes[0].set_xlabel("Optimizer Step")
        axes[0].set_ylabel("Contrastive Loss")
        axes[0].set_title("ColPali v1.3 LoRA Fine-Tuning Loss")
        axes[0].grid(True, linestyle="--", alpha=0.35)
        axes[0].legend(frameon=False)

    # Right: validation metrics per epoch
    epochs_data = history.get("epochs", [])
    if epochs_data:
        ep = [e["epoch"] for e in epochs_data]
        for key, label, color in [
            ("val_recall@1", "Recall@1", "#4C72B0"),
            ("val_recall@5", "Recall@5", "#55A868"),
            ("val_recall@10", "Recall@10", "#DD8452"),
            ("val_mrr", "MRR", "#8172B3"),
        ]:
            vals = [e.get(key, 0.0) for e in epochs_data]
            axes[1].plot(ep, vals, marker="o", linewidth=2.2, label=label, color=color)
        axes[1].set_xticks(ep)
        axes[1].set_xticklabels([f"Epoch {e}\n(ZS)" if e == 0 else f"Epoch {e}" for e in ep])
        axes[1].set_ylabel("Validation Score")
        axes[1].set_title("Domain Adaptation Impact on MIMIC-CXR Validation")
        axes[1].grid(True, linestyle="--", alpha=0.35)
        axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_generation_comparison(
    results: Dict[str, Dict[str, float]],
    title: str,
    metrics: list[str],
    out_path: Path,
) -> None:
    """Grouped bar chart for Report Generation or QA Mode evaluation comparison."""
    models = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.82 / max(1, len(models))

    fig, ax = plt.subplots(figsize=(12, 5.4))
    max_val = 0.0
    for i, m in enumerate(models):
        vals = [results[m].get(k, 0.0) for k in metrics]
        max_val = max(max_val, max(vals) if vals else 0.0)
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width, label=m, color=PALETTE[i % len(PALETTE)])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_ylim(0, min(1.08, max(0.35, max_val + 0.14)))
    ax.set_title(title)
    ax.legend(frameon=False, ncol=min(3, len(models)), loc="upper right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_qa_dataset_summary(qa_df: pd.DataFrame, verification_summary: Dict[str, Any], out_path: Path) -> None:
    """Two-panel chart: (1) 15-category QA distribution, (2) 4-axis automated verification rates."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: category horizontal bar chart
    cat_counts = qa_df["question_label"].value_counts().sort_values(ascending=True)
    axes[0].barh(cat_counts.index, cat_counts.values, color="#4C72B0")
    axes[0].set_xlabel("Number of QA Pairs")
    axes[0].set_title(f"Custom MIMIC-CXR-VQA Category Distribution (N={len(qa_df)})")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # Right: 4-axis verification top-tier percentages
    dists = verification_summary.get("distributions", {})
    axis_labels = ["Correctness\n(Correct)", "Report Consistency\n(Fully Consistent)", "Completeness\n(Complete)", "Clinical Relevance\n(Essential)"]
    keys_map = [
        ("correctness", "Correct"),
        ("consistency_with_report", "Fully Consistent"),
        ("answer_completeness", "Complete"),
        ("clinical_relevance", "Essential"),
    ]
    vals = [dists.get(k, {}).get("percentages", {}).get(v, 0.0) for k, v in keys_map]
    bars = axes[1].bar(axis_labels, vals, color=["#55A868", "#4C72B0", "#DD8452", "#8172B3"], width=0.58)
    for bar, v in zip(bars, vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title(f"4-Axis Clinical Verification (n={verification_summary.get('sample_size', 0)})")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_figures(results_dir: Path) -> None:
    """Regenerate all figures from saved JSON/CSV outputs in `results_dir`."""
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ret_file = results_dir / "retrieval_benchmark.json"
    if ret_file.exists():
        plot_retrieval_comparison(json.loads(ret_file.read_text()), fig_dir / "retrieval_comparison.png")

    hist_file = results_dir / "colpali_training_history.json"
    if hist_file.exists():
        plot_colpali_training_curve(json.loads(hist_file.read_text()), fig_dir / "colpali_lora_training.png")

    rep_file = results_dir / "report_generation_benchmark.json"
    if rep_file.exists():
        plot_generation_comparison(
            json.loads(rep_file.read_text()),
            title="Mode 1 — Structured CXR Report Generation Comparison (MedGemma-2-26B-A4B-it)",
            metrics=["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "BERTScore-F1", "Clinical_Micro_F1", "BioMed_S_emb"],
            out_path=fig_dir / "report_generation_comparison.png",
        )

    qa_file = results_dir / "qa_mode_benchmark.json"
    if qa_file.exists():
        plot_generation_comparison(
            json.loads(qa_file.read_text()),
            title="Mode 2 — RAG-Based Clinical VQA Comparison (MedGemma-2-26B-A4B-it)",
            metrics=["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "BERTScore-F1", "Clinical_Micro_F1", "BioMed_S_emb"],
            out_path=fig_dir / "qa_mode_comparison.png",
        )

    qa_csv = results_dir / "custom_mimic_cxr_vqa.csv"
    ver_file = results_dir / "qa_verification_summary.json"
    if qa_csv.exists() and ver_file.exists():
        plot_qa_dataset_summary(pd.read_csv(qa_csv), json.loads(ver_file.read_text()), fig_dir / "qa_dataset_summary.png")
