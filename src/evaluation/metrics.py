"""Comprehensive Retrieval, NLG, Clinical Entity, and Hallucination/Grounding metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import nltk
import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from sklearn.metrics import f1_score, precision_score, recall_score

from src.data.chexpert_labeler import extract_chexpert_labels, labels_to_binary_vector
from src.data.dataset_loader import count_prior_references


def ensure_nltk_resources() -> None:
    for res in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(res)
        except LookupError:
            try:
                nltk.download(res, quiet=True)
            except Exception:
                pass


def compute_retrieval_metrics(score_matrix: np.ndarray, ks: List[int] = [1, 3, 5, 10]) -> Dict[str, float]:
    """
    Compute Recall@K, MRR@10, and NDCG@10 on an N x N diagonal-aligned retrieval matrix
    (where item i is the ground-truth match for query i).
    """
    n = score_matrix.shape[0]
    hits_at_k = {k: 0.0 for k in ks}
    mrr_10 = 0.0
    ndcg_10 = 0.0

    for i in range(n):
        ranked = np.argsort(-score_matrix[i])
        pos = int(np.where(ranked == i)[0][0]) + 1  # 1-indexed rank
        for k in ks:
            if pos <= k:
                hits_at_k[k] += 1.0
        if pos <= 10:
            mrr_10 += 1.0 / pos
            ndcg_10 += 1.0 / math.log2(pos + 1.0)

    out = {f"Recall@{k}": round(hits_at_k[k] / n, 4) for k in ks}
    out["MRR@10"] = round(mrr_10 / n, 4)
    out["NDCG@10"] = round(ndcg_10 / n, 4)
    return out


def compute_nlg_metrics(
    predictions: List[str],
    references: List[str],
    compute_bertscore: bool = True,
    bertscore_device: str = "cuda",
) -> Dict[str, float]:
    """Compute BLEU-1/2/3/4, METEOR, ROUGE-L, and BERTScore-F1."""
    ensure_nltk_resources()
    smooth = SmoothingFunction().method1

    tok_preds = [p.lower().split() for p in predictions]
    tok_refs = [[r.lower().split()] for r in references]

    bleu1 = corpus_bleu(tok_refs, tok_preds, weights=(1.0, 0, 0, 0), smoothing_function=smooth)
    bleu2 = corpus_bleu(tok_refs, tok_preds, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth)
    bleu3 = corpus_bleu(tok_refs, tok_preds, weights=(1 / 3, 1 / 3, 1 / 3, 0), smoothing_function=smooth)
    bleu4 = corpus_bleu(tok_refs, tok_preds, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    meteors = []
    for pred, ref in zip(tok_preds, references):
        try:
            meteors.append(meteor_score([ref.lower().split()], pred))
        except Exception:
            meteors.append(0.0)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    for pred, ref in zip(predictions, references):
        sc = scorer.score(ref, pred)
        r1.append(sc["rouge1"].fmeasure)
        r2.append(sc["rouge2"].fmeasure)
        rl.append(sc["rougeL"].fmeasure)

    out: Dict[str, float] = {
        "BLEU-1": round(float(bleu1), 4),
        "BLEU-2": round(float(bleu2), 4),
        "BLEU-3": round(float(bleu3), 4),
        "BLEU-4": round(float(bleu4), 4),
        "METEOR": round(float(np.mean(meteors)), 4),
        "ROUGE-1": round(float(np.mean(r1)), 4),
        "ROUGE-2": round(float(np.mean(r2)), 4),
        "ROUGE-L": round(float(np.mean(rl)), 4),
    }

    if compute_bertscore:
        try:
            from bert_score import score as bert_score_fn

            _, _, f1 = bert_score_fn(
                predictions,
                references,
                lang="en",
                model_type="distilbert-base-uncased",
                device=bertscore_device,
                verbose=False,
            )
            out["BERTScore-F1"] = round(float(f1.mean().item()), 4)
        except Exception as e:
            print(f"[metrics] BERTScore warning: {e}")
            out["BERTScore-F1"] = 0.0

    return out


def compute_clinical_entity_metrics(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """Compute CheXpert-14 Clinical Entity Precision, Recall, Micro-F1, and Macro-F1."""
    y_true = np.vstack([labels_to_binary_vector(extract_chexpert_labels(r)) for r in references])
    y_pred = np.vstack([labels_to_binary_vector(extract_chexpert_labels(p)) for p in predictions])

    return {
        "Clinical_Micro_F1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "Clinical_Macro_F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Clinical_Precision": round(float(precision_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "Clinical_Recall": round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 4),
    }


def compute_semb_similarity(
    texts_a: List[str],
    texts_b: List[str],
    biomedclip_retriever: Any,
) -> Dict[str, float]:
    """
    Compute biomedical semantic embedding similarity (PubMedBERT cosine similarity via BiomedCLIP),
    analogous to S_emb in CXR-RePaiR-Gen (arXiv:2305.03660) for reference alignment and
    hallucination / context-grounding verification.
    """
    embs_a = biomedclip_retriever.encode_texts(texts_a, batch_size=64)
    embs_b = biomedclip_retriever.encode_texts(texts_b, batch_size=64)
    sims = np.sum(embs_a * embs_b, axis=1)
    return {
        "BioMed_S_emb": round(float(np.mean(sims)), 4),
        "BioMed_S_emb_gt_0.70_pct": round(float(np.mean(sims > 0.70) * 100.0), 2),
    }


def compute_prior_reference_leakage(predictions: List[str]) -> Dict[str, float]:
    """Measure residual prior-study / comparison leakage (lower is better)."""
    counts = [count_prior_references(p) for p in predictions]
    return {
        "Prior_Ref_Mean": round(float(np.mean(counts)), 3),
        "Prior_Ref_Free_Pct": round(float(np.mean([c == 0 for c in counts]) * 100.0), 2),
    }
