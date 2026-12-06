"""Custom MIMIC-CXR-VQA dataset synthesis pipeline adapted from LightVED-prhlt.

Key adaptations over LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation:
  1. Operates directly on Kaggle's `simhadrisadaram/mimic-cxr-dataset` (`text` column), extracting
     CheXpert-14 + `heart` labels and clinical indications without external PhysioNet files.
  2. Replaces local Ollama LLaMA-3.1-8B Q4 with `google/medgemma-2-26B-A4B-it` in native BF16
     using the exact Appendix B System Prompt and Appendix C User Prompt from the MIDL 2026 paper.
  3. Applies programmatic post-generation auditing for prohibited temporal/comparison words and
     report meta-references, ensuring single-study radiographic fidelity.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.data.chexpert_labeler import extract_chexpert_labels
from src.data.question_generator import BalancedQuestionGenerator

# Exact Appendix B System Prompt from Aas-Alas et al. (MIDL 2026)
QA_SYNTHESIS_SYSTEM_PROMPT = """You are an assistant that, given a medical report about a chest radiograph, an indication for the imaging study and a related question, will return a JSON response with the question and an answer strictly based on the radiographic findings.

Response Format: Your response must follow this exact JSON format with no markdown fences:
{"question": "question", "answer": "Your generated answer here."}

Strict Evidence-based Approach: The answer must include all relevant details present in the report without making inferences or assumptions beyond what is visible in the images. Ensure your answer fully addresses the question and is complete.

Prohibited Terms and Constraints: Do not use words that imply comparison or change, such as unchanged, new, previous, compared, remains, alteration, progressive, stable, worsening, improving, evolving, resolving, persistent, ongoing, recurrent, interval, follow-up.

Terminology Guidelines: Do not reference reports directly; instead, refer to them as images or radiographs (e.g., "as seen in the radiograph" instead of "as mentioned in the report"). Avoid verbs like mentioned or described and instead use direct observational terms such as seen, show, observe, identify, demonstrate.

Neutrality and Objectivity: Maintain an objective and neutral tone, strictly reporting what is present in the radiographic findings. Ensure that the response describes the findings as if the radiograph is being observed for the first time, avoiding terms that imply prior knowledge, comparison, or assumptions about previous states. Rephrase statements to remove any relative assessments (e.g., replace "relative increase in opacity" with "opacity is observed")."""

PROHIBITED_TERMS = [
    "unchanged", "previous", "compared", "comparison", "remains", "alteration",
    "progressive", "stable", "worsening", "improving", "evolving", "resolving",
    "persistent", "ongoing", "recurrent", "interval", "follow-up", "followup",
    "in the report", "mentioned in", "described in",
]
PROHIBITED_REGEX = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in PROHIBITED_TERMS) + r")\b",
    re.IGNORECASE,
)


def parse_qa_json_response(raw_text: str, fallback_question: str) -> str:
    """Safely extract the `answer` string from LLM JSON output without unsafe eval()."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Try direct JSON parse or first {...} substring
    for candidate in [cleaned]:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "answer" in obj:
                return str(obj["answer"]).strip()
        except Exception:
            pass

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                return str(obj["answer"]).strip()
        except Exception:
            pass

    # Regex fallback for "answer": "..."
    ans_m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', cleaned, re.DOTALL)
    if ans_m:
        return ans_m.group(1).replace('\\"', '"').strip()

    # Last resort: strip JSON keys and return clean text
    return re.sub(r"\s+", " ", cleaned)[:600]


def audit_prohibited_terms(answer: str) -> List[str]:
    """Return any prohibited comparative/meta-report terms found in an answer."""
    return sorted(set(m.group(0).lower() for m in PROHIBITED_REGEX.finditer(answer)))


def build_qa_user_prompt(indication: str, findings: str, question: str) -> str:
    """Exact Appendix C User Prompt format from the MIDL 2026 paper."""
    return (
        f"indication: {indication}\n"
        f"report findings: {findings}\n"
        f"question: {question}"
    )


def generate_custom_qa_dataset(
    studies_df: pd.DataFrame,
    medgemma_engine: Any,
    output_csv: Path,
    max_studies: int = 200,
    max_questions_per_study: int = 5,
    seed: int = 42,
    save_every: int = 25,
) -> pd.DataFrame:
    """
    Generate a balanced, evidence-based Medical VQA dataset from `simhadrisadaram/mimic-cxr-dataset`.

    Uses `BalancedQuestionGenerator` (15 categories) + `medgemma_engine.generate_text(...)`
    with the Appendix B/C prompt and automatic prohibited-term auditing.
    """
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    qgen = BalancedQuestionGenerator(seed=seed)
    subset = studies_df.head(max_studies).reset_index(drop=True)

    records: List[Dict[str, Any]] = []
    pbar = tqdm(subset.iterrows(), total=len(subset), desc="Synthesizing MIMIC-CXR-VQA")

    for idx, row in pbar:
        report = str(row["report_text"])
        indication = str(row.get("indication", "Routine chest radiograph clinical evaluation"))
        labels = extract_chexpert_labels(report)
        questions = qgen.generate_for_study(labels, max_questions_per_study=max_questions_per_study)

        for cat, val, question in questions:
            user_prompt = build_qa_user_prompt(indication=indication, findings=report, question=question)
            raw = medgemma_engine.generate_text(
                system_prompt=QA_SYNTHESIS_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_new_tokens=160,
                temperature=0.0,
            )
            answer = parse_qa_json_response(raw, fallback_question=question)
            violations = audit_prohibited_terms(answer)

            # Single self-correction pass if any prohibited comparison term slipped in
            if violations:
                fix_prompt = (
                    f"{user_prompt}\n\n"
                    f"Previous draft violated constraints by using: {', '.join(violations)}.\n"
                    f"Rewrite strictly in JSON format without any comparison or report-reference words."
                )
                raw_fix = medgemma_engine.generate_text(
                    system_prompt=QA_SYNTHESIS_SYSTEM_PROMPT,
                    user_prompt=fix_prompt,
                    max_new_tokens=160,
                    temperature=0.0,
                )
                answer_fix = parse_qa_json_response(raw_fix, fallback_question=question)
                if len(audit_prohibited_terms(answer_fix)) < len(violations):
                    answer = answer_fix
                    violations = audit_prohibited_terms(answer)

            val_str = "NaN" if (isinstance(val, float) and np.isnan(val)) else str(val)
            records.append(
                {
                    "qa_id": f"qa_{len(records):05d}",
                    "study_uid": row.get("study_uid", f"study_{idx:05d}"),
                    "subject_id": str(row["subject_id"]),
                    "image_path": str(row["image_path"]),
                    "view_position": str(row.get("view_position", "UNKNOWN")),
                    "indication": indication,
                    "question_label": cat,
                    "question_value": val_str,
                    "question": question,
                    "answer": answer,
                    "source_report": report,
                    "prohibited_terms_found": ",".join(violations),
                    "is_clean": len(violations) == 0,
                }
            )

        if (idx + 1) % save_every == 0:
            pd.DataFrame(records).to_csv(output_csv, index=False)

    qa_df = pd.DataFrame(records)
    qa_df.to_csv(output_csv, index=False)
    return qa_df
