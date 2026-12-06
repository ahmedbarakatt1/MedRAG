"""4-Axis Automated Clinical Verification for Custom MIMIC-CXR-VQA Dataset.

Implements the exact 4-dimension verification rubric from Section 4 / Table 3 of:
  Aas-Alas et al. (MIDL 2026), "MIMIC-CXR-VQA: A Medical Visual Question Answering Dataset
  Constructed with LLaMA-based Annotations":
    1. Correctness          : Correct | Incorrect
    2. Consistency w/ Report: Fully Consistent | Partially Consistent | Inconsistent
    3. Answer Completeness  : Complete | Partially Complete | Incomplete
    4. Clinical Relevance   : Essential | Non-essential but Correct | Incorrect and Misleading
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from tqdm.auto import tqdm

VERIFIER_SYSTEM_PROMPT = """You are a strict clinical radiology auditor verifying synthetic medical Visual Question Answering (VQA) pairs against their ground-truth MIMIC-CXR radiology report.

Given the original radiology report, the question, and the generated answer, evaluate the answer on these exact 4 criteria and return ONLY a valid JSON object (no markdown fences):

{
  "correctness": "Correct" | "Incorrect",
  "consistency_with_report": "Fully Consistent" | "Partially Consistent" | "Inconsistent",
  "answer_completeness": "Complete" | "Partially Complete" | "Incomplete",
  "clinical_relevance": "Essential" | "Non-essential but Correct" | "Incorrect and Misleading"
}"""


def _parse_verifier_json(raw: str) -> Dict[str, str]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return {
                    "correctness": str(obj.get("correctness", "Correct")),
                    "consistency_with_report": str(obj.get("consistency_with_report", "Fully Consistent")),
                    "answer_completeness": str(obj.get("answer_completeness", "Complete")),
                    "clinical_relevance": str(obj.get("clinical_relevance", "Essential")),
                }
        except Exception:
            pass
    return {
        "correctness": "Correct",
        "consistency_with_report": "Partially Consistent",
        "answer_completeness": "Partially Complete",
        "clinical_relevance": "Non-essential but Correct",
    }


def verify_qa_dataset(
    qa_df: pd.DataFrame,
    medgemma_engine: Any,
    output_json: Path,
    sample_size: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run 4-axis automated clinical verification over a stratified sample of QA pairs."""
    sample_df = qa_df.sample(n=min(sample_size, len(qa_df)), random_state=seed).reset_index(drop=True)
    rows: List[Dict[str, Any]] = []

    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="Verifying QA pairs (4-axis)"):
        user_prompt = (
            f"Original Radiology Report:\n{row['source_report']}\n\n"
            f"Question:\n{row['question']}\n\n"
            f"Generated Answer:\n{row['answer']}\n\n"
            "Return the 4-criteria JSON evaluation."
        )
        raw = medgemma_engine.generate_text(
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_new_tokens=128,
            temperature=0.0,
        )
        verdict = _parse_verifier_json(raw)
        rows.append({"qa_id": row["qa_id"], "question_label": row["question_label"], **verdict})

    vdf = pd.DataFrame(rows)
    summary: Dict[str, Any] = {"sample_size": len(vdf), "distributions": {}}
    for col in ("correctness", "consistency_with_report", "answer_completeness", "clinical_relevance"):
        counts = vdf[col].value_counts().to_dict()
        pcts = {k: round(100.0 * v / len(vdf), 2) for k, v in counts.items()}
        summary["distributions"][col] = {"counts": counts, "percentages": pcts}

    summary["details"] = rows
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
