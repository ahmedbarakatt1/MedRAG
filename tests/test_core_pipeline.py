"""Local unit & smoke tests for MedRAG data, metrics, parsing, and contrastive loss."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data.chexpert_labeler import CHEXPERT_14_LABELS, extract_chexpert_labels, labels_to_binary_vector
from src.data.dataset_loader import build_patient_disjoint_splits, count_prior_references
from src.data.qa_generator import audit_prohibited_terms, parse_qa_json_response
from src.data.question_generator import BalancedQuestionGenerator
from src.evaluation.metrics import (
    compute_clinical_entity_metrics,
    compute_nlg_metrics,
    compute_retrieval_metrics,
)
from src.generation.medgemma_engine import strip_reasoning_trace
from src.generation.report_pipeline import parse_structured_report
from src.retrieval.colpali_finetune import symmetric_maxsim_infonce_loss


def test_chexpert_labeler_negation_and_uncertainty() -> None:
    report = (
        "Moderate cardiomegaly and small bilateral pleural effusions with bibasilar atelectasis. "
        "No pneumothorax is identified. Possible left lower lobe pneumonia cannot be excluded. "
        "Right internal jugular central venous catheter tip terminates in the cavoatrial junction."
    )
    labels = extract_chexpert_labels(report)
    assert labels["Cardiomegaly"] == 1.0
    assert labels["Pleural Effusion"] == 1.0
    assert labels["Atelectasis"] == 1.0
    assert labels["Pneumothorax"] == 0.0
    assert labels["Pneumonia"] == -1.0
    assert labels["Support Devices"] == 1.0
    assert labels["No Finding"] == 0.0
    assert labels["heart"] == 1.0 or np.isnan(labels["heart"])  # "cardiomegaly" sets heart=1.0
    assert labels["heart"] == 1.0
    vec = labels_to_binary_vector(labels)
    assert vec.shape == (len(CHEXPERT_14_LABELS),)
    assert vec.sum() >= 4


def test_balanced_question_generator() -> None:
    qgen = BalancedQuestionGenerator(seed=42)
    labels = extract_chexpert_labels("No acute cardiopulmonary process. Lungs are clear. Heart size is normal.")
    qs = qgen.generate_for_study(labels, max_questions_per_study=5)
    assert len(qs) == 5
    assert all(isinstance(q[2], str) and len(q[2]) > 8 for q in qs)


def test_qa_json_parser_and_prohibited_terms() -> None:
    raw = '```json\n{"question": "Is Edema observed?", "answer": "Mild pulmonary edema is observed in the radiograph."}\n```'
    ans = parse_qa_json_response(raw, "Is Edema observed?")
    assert ans == "Mild pulmonary edema is observed in the radiograph."
    assert audit_prohibited_terms(ans) == []

    bad = "Cardiomegaly remains unchanged compared to previous exam as mentioned in the report."
    found = audit_prohibited_terms(bad)
    assert "unchanged" in found and "previous" in found and "compared" in found


def test_structured_report_parser_and_reasoning_strip() -> None:
    raw = """<|thought|>Checking lungs and cardiac silhouette.<|/thought|>
FINDINGS:
Lungs are well expanded and clear. Cardiac silhouette is normal in size. No pleural effusion or pneumothorax.

IMPRESSION:
No acute cardiopulmonary abnormality.

STRUCTURED_JSON:
```json
{
  "impression": "No acute cardiopulmonary abnormality.",
  "normal_study": true,
  "findings": []
}
```"""
    clean, thought = strip_reasoning_trace(raw)
    assert "Checking lungs" in thought
    assert "<|thought|>" not in clean
    parsed = parse_structured_report(clean)
    assert parsed["json_valid"] is True
    assert "No acute cardiopulmonary abnormality" in parsed["impression"]
    assert parsed["structured_json"]["normal_study"] is True
    assert count_prior_references(parsed["full_report_text"]) == 0


def test_patient_disjoint_splits() -> None:
    rows = []
    for i in range(60):
        rows.append(
            {
                "subject_id": f"p{i // 2}",
                "image_path": f"/tmp/img_{i}.jpg",
                "report_text": f"Chest radiograph {i} shows mild cardiomegaly and clear lungs.",
                "view_position": "PA",
                "indication": "Chest pain",
                "prior_ref_count": 0,
                "source_split": "train",
            }
        )
    df = pd.DataFrame(rows)
    splits = build_patient_disjoint_splits(
        df.iloc[:48],
        df.iloc[48:],
        corpus_size=20,
        finetune_train_size=14,
        finetune_val_size=6,
        eval_test_size=10,
        seed=42,
    )
    assert len(set(splits["corpus"]["subject_id"]) & set(splits["eval_test"]["subject_id"])) == 0
    assert len(set(splits["finetune_train"]["subject_id"]) & set(splits["eval_test"]["subject_id"])) == 0


def test_metrics_and_maxsim_loss() -> None:
    sim = np.eye(10, dtype=np.float32) * 0.9 + 0.05
    rm = compute_retrieval_metrics(sim)
    assert rm["Recall@1"] == 1.0 and rm["MRR@10"] == 1.0

    nlg = compute_nlg_metrics(
        ["Mild cardiomegaly and small bilateral pleural effusions."],
        ["Mild cardiomegaly with small bilateral pleural effusions."],
        compute_bertscore=False,
    )
    assert nlg["ROUGE-L"] > 0.7

    clin = compute_clinical_entity_metrics(
        ["Cardiomegaly and pleural effusion present."],
        ["Moderate cardiomegaly with bilateral pleural effusions."],
    )
    assert clin["Clinical_Micro_F1"] == 1.0

    # Differentiable MaxSim InfoNCE loss sanity check
    q = torch.nn.functional.normalize(torch.randn(4, 12, 128, requires_grad=True), dim=-1)
    d = torch.nn.functional.normalize(torch.randn(4, 32, 128, requires_grad=True), dim=-1)
    mask = torch.ones(4, 12)
    loss = symmetric_maxsim_infonce_loss(q, mask, d, temperature=0.05)
    loss.backward()
    assert torch.isfinite(loss).item()


if __name__ == "__main__":
    test_chexpert_labeler_negation_and_uncertainty()
    test_balanced_question_generator()
    test_qa_json_parser_and_prohibited_terms()
    test_structured_report_parser_and_reasoning_strip()
    test_patient_disjoint_splits()
    test_metrics_and_maxsim_loss()
    print("ALL_TESTS_PASSED")
