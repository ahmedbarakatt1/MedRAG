"""Clinical prompts for Dual-Mode MedRAG (Structured Report Generation & RAG Clinical QA)."""

from __future__ import annotations

from typing import List

from src.retrieval.base import RetrievalHit

REPORT_SYSTEM_PROMPT = """You are an expert board-certified thoracic radiologist assisting with structured chest X-ray interpretation.

Follow these strict clinical rules:
1. Base all observations strictly on the provided query chest radiograph (and use retrieved reference cases only as phrasing/differential guidance when consistent with the query image).
2. Follow a systematic ABCDEFG chest radiograph review (Airways/Assessment, Bones, Cardiac silhouette & Mediastinum, Diaphragms, Effusions/Equipment, Lung Fields, Great vessels).
3. Do NOT mention prior studies, comparisons, temporal changes ("unchanged", "previous", "interval", "stable", "worsening", "improving", "new"), or follow-up recommendations. Describe the radiograph as a first-time single-study observation.
4. Output BOTH a clean clinical report AND a valid structured JSON block using this exact template:

FINDINGS:
<Concise systematic radiographic findings describing lungs, pleura, cardiac silhouette, mediastinum, bones, and any visible support devices.>

IMPRESSION:
<Concise 1-3 sentence diagnostic impression summarizing the key findings.>

STRUCTURED_JSON:
```json
{
  "impression": "<concise impression summary>",
  "normal_study": false,
  "findings": [
    {
      "pathology": "<e.g., pleural effusion | atelectasis | cardiomegaly | consolidation | edema | lung opacity | pneumonia | pneumothorax | fracture | support device | normal>",
      "positional": "<anatomical location e.g., bilateral bases | right lower lobe | left apex | cardiomediastinal | none>",
      "severity": "<mild | moderate | severe | subtle | none>",
      "size": "<small | moderate | large | none>"
    }
  ]
}
```"""


def format_retrieved_context(hits: List[RetrievalHit], max_chars_per_hit: int = 450) -> str:
    """Format top-K retrieved CXR cases into a clean grounded context block."""
    if not hits:
        return "No external reference cases retrieved."
    lines = []
    for h in hits:
        excerpt = h.report_text.strip().replace("\n", " ")[:max_chars_per_hit]
        lines.append(
            f"[Reference Case {h.rank} | View: {h.view_position} | Similarity: {h.score:.4f} | Retriever: {h.retriever_name}]\n"
            f"Report: {excerpt}"
        )
    return "\n\n".join(lines)


def build_report_direct_prompt(view_position: str = "UNKNOWN") -> str:
    view_hint = f"Radiograph projection view: {view_position}.\n" if view_position != "UNKNOWN" else ""
    return (
        f"{view_hint}"
        "Analyze the provided chest radiograph and produce a complete structured radiology report "
        "with FINDINGS, IMPRESSION, and STRUCTURED_JSON sections. Do not reference prior exams or follow-up actions."
    )


def build_report_rag_prompt(hits: List[RetrievalHit], view_position: str = "UNKNOWN") -> str:
    view_hint = f"Query radiograph projection view: {view_position}.\n" if view_position != "UNKNOWN" else ""
    ctx = format_retrieved_context(hits)
    return (
        f"{view_hint}"
        "Below are the top retrieved similar chest radiograph reference reports from the clinical knowledge base. "
        "Inspect the QUERY CHEST RADIOGRAPH directly, synthesize only clinically accurate findings visible on the query image "
        "grounded in standardized radiological terminology from the retrieved references, and exclude any references to prior studies "
        "or follow-up recommendations.\n\n"
        f"RETRIEVED REFERENCE CONTEXT:\n{ctx}\n\n"
        "Now produce the structured radiology report for the query radiograph with FINDINGS, IMPRESSION, and STRUCTURED_JSON."
    )


QA_SYSTEM_PROMPT = """You are an expert thoracic radiology assistant answering clinical questions about a chest radiograph.

Follow these strict guidelines:
1. Answer directly, accurately, and concisely (1-3 complete clinical sentences) strictly grounded in what is visible in the query chest radiograph and corroborated by the retrieved clinical reference context when applicable.
2. Never hallucinate findings not supported by the radiograph. If a finding is absent, state clearly that no signs of it are observed on the radiograph.
3. Do NOT use comparative/temporal words (unchanged, previous, compared, interval, stable, worsening, improving, follow-up, remains) and do NOT say "in the report"; refer directly to the radiograph/image using observational language (seen, observed, demonstrated, identified).
4. Return ONLY the clinical answer text with no markdown headings."""


def build_qa_direct_prompt(question: str, view_position: str = "UNKNOWN") -> str:
    view_hint = f"Projection view: {view_position}\n" if view_position != "UNKNOWN" else ""
    return (
        f"{view_hint}"
        f"Clinical Question: {question}\n\n"
        "Provide a clear, evidence-based radiological answer based on the chest radiograph."
    )


def build_qa_rag_prompt(question: str, hits: List[RetrievalHit], view_position: str = "UNKNOWN") -> str:
    view_hint = f"Query projection view: {view_position}\n" if view_position != "UNKNOWN" else ""
    ctx = format_retrieved_context(hits, max_chars_per_hit=400)
    return (
        f"{view_hint}"
        "Retrieved visually and clinically similar chest radiograph reference cases from the knowledge base:\n"
        f"{ctx}\n\n"
        f"Clinical Question about the QUERY chest radiograph: {question}\n\n"
        "Inspect the query chest radiograph directly while leveraging the retrieved clinical context for "
        "terminology and differential grounding. Provide a direct, evidence-based clinical answer (1-3 sentences) "
        "strictly describing the query radiograph."
    )
