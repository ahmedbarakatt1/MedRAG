"""Negation-aware CheXpert-14 + Heart clinical labeler for MIMIC-CXR report text.

Because Kaggle's simhadrisadaram/mimic-cxr-dataset ships only the consolidated `text` report
column without PhysioNet's `mimic-cxr-2.0.0-chexpert.csv`, this module extracts the exact 15
clinical categories (14 CheXpert labels + `heart`) used in the MIDL 2026 MIMIC-CXR-VQA paper
with four-state labeling:
  1.0  = Positive finding
  0.0  = Explicitly negative finding
 -1.0  = Uncertain finding
  NaN  = Not mentioned in report

It is also used to compute Clinical Entity Macro/Micro F1 when evaluating generated reports.
"""

from __future__ import annotations

import re
from typing import Dict, List

import numpy as np

CHEXPERT_14_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]

ALL_15_CATEGORIES: List[str] = CHEXPERT_14_LABELS + ["heart"]

# Clinical synonym regexes per CheXpert category
CATEGORY_PATTERNS: Dict[str, List[str]] = {
    "Atelectasis": [
        r"\batelecta(sis|tic)\b",
        r"\blung collapse\b",
        r"\bvolume loss\b",
        r"\bsubsegmental collapse\b",
    ],
    "Cardiomegaly": [
        r"\bcardiomegaly\b",
        r"\benlarged (cardiac silhouette|heart)\b",
        r"\bcardiac (silhouette )?(is )?(mildly |moderately |severely )?enlarged\b",
        r"\bheart size (is )?(mildly |moderately |severely )?(enlarged|accentuated|increased)\b",
    ],
    "Consolidation": [
        r"\bconsolidat(ion|ive|ed)\b",
        r"\bairspace (disease|consolidation)\b",
    ],
    "Edema": [
        r"\b(pulmonary |interstitial |alveolar )?edema\b",
        r"\bvascular congestion\b",
        r"\bpulmonary venous congestion\b",
        r"\bfluid overload\b",
        r"\bcephalization\b",
    ],
    "Enlarged Cardiomediastinum": [
        r"\b(enlarged|widened|prominent) (cardiomediastin\w+|mediastin\w+)\b",
        r"\bmediastinal widening\b",
        r"\bcardiomediastinal silhouette is (enlarged|widened)\b",
    ],
    "Fracture": [
        r"\bfracture(s|d)?\b",
        r"\brib fracture\b",
        r"\bclavic(le|ular) fracture\b",
    ],
    "Lung Lesion": [
        r"\b(lung |pulmonary |hilar )?(nodule|mass|lesion|neoplasm|malignancy|carcinoma|tumor)\b",
        r"\bgranuloma\b",
    ],
    "Lung Opacity": [
        r"\bopacit(y|ies)\b",
        r"\bopacification(s)?\b",
        r"\binfiltrate(s)?\b",
        r"\bhaziness\b",
        r"\bhazy\b",
        r"\bairspace opacity\b",
    ],
    "Pleural Effusion": [
        r"\b(pleural )?effusion(s)?\b",
        r"\bblunting of (the )?(right |left |bilateral )?costophrenic\b",
        r"\bpleural fluid\b",
    ],
    "Pleural Other": [
        r"\bpleural (thickening|plaque|calcification|scarring|abnormality)\b",
        r"\bfibrothorax\b",
    ],
    "Pneumonia": [
        r"\bpneumonia\b",
        r"\binfectio(n|us process)\b",
        r"\bpneumonitis\b",
        r"\bbronchopneumonia\b",
    ],
    "Pneumothorax": [
        r"\bpneumothora(x|ces)\b",
    ],
    "Support Devices": [
        r"\b(endotracheal|et|ng|nasogastric|orogastric|chest|thoracostomy|feeding|dobhoff|dobbhoff) tube\b",
        r"\b(central venous |picc |swan-ganz |ij |subclavian |port-a-cath |tunneled )?(catheter|line)\b",
        r"\bpacemaker\b",
        r"\bdefibrillator\b",
        r"\bicd\b",
        r"\bsternotomy (wires|clips)\b",
        r"\bsurgical clips\b",
        r"\btracheostomy\b",
        r"\bport\b",
    ],
}

NEGATION_PRE_REGEX = re.compile(
    r"\b(no|without|absent|absence of|negative for|free of|rules? out|ruled out|"
    r"no evidence of|no signs? of|no acute|no focal|no definite|no significant|"
    r"neither|nor|clear of|unremarkable)\b",
    re.IGNORECASE,
)

NEGATION_POST_REGEX = re.compile(
    r"\b(is|are) (absent|excluded|not (seen|present|identified|observed|detected))\b",
    re.IGNORECASE,
)

UNCERTAINTY_REGEX = re.compile(
    r"\b(possible|possibly|probable|probably|may represent|might represent|"
    r"could represent|cannot be excluded|cannot exclude|not excluded|suspicious for|"
    r"concerning for|questionable|equivocal|differential|versus|vs\.?|likely|unlikely|"
    r"suggest(s|ive of)?|suspect(ed)?)\b",
    re.IGNORECASE,
)

NORMAL_REPORT_REGEX = re.compile(
    r"\b(no acute cardiopulmonary (process|abnormality|disease)|"
    r"lungs are clear|clear lungs|normal chest|no acute intrathoracic|"
    r"no radiographic evidence of acute)\b",
    re.IGNORECASE,
)


def _split_clauses(text: str) -> List[str]:
    return [c.strip() for c in re.split(r"[.;\n]+", text) if c.strip()]


def extract_chexpert_labels(report_text: str) -> Dict[str, float]:
    """Extract CheXpert-14 + `heart` four-state labels from a single radiology report."""
    labels: Dict[str, float] = {cat: np.nan for cat in ALL_15_CATEGORIES}
    if not isinstance(report_text, str) or not report_text.strip():
        return labels

    clauses = _split_clauses(report_text)

    for cat, patterns in CATEGORY_PATTERNS.items():
        compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
        found_states: List[float] = []

        for clause in clauses:
            for rx in compiled:
                m = rx.search(clause)
                if not m:
                    continue
                pre_window = clause[max(0, m.start() - 55): m.start()]
                post_window = clause[m.end(): min(len(clause), m.end() + 45)]
                local_ctx = clause[max(0, m.start() - 45): min(len(clause), m.end() + 45)]

                if NEGATION_PRE_REGEX.search(pre_window) or NEGATION_POST_REGEX.search(post_window):
                    # Watch out for double-negative uncertainty like "cannot be excluded"
                    if re.search(r"\bcannot (be )?exclud", local_ctx, re.IGNORECASE):
                        found_states.append(-1.0)
                    else:
                        found_states.append(0.0)
                elif UNCERTAINTY_REGEX.search(local_ctx):
                    found_states.append(-1.0)
                else:
                    found_states.append(1.0)
                break  # matched this clause for this category

        if found_states:
            # Priority: positive (1.0) > uncertain (-1.0) > explicitly negative (0.0)
            if 1.0 in found_states:
                labels[cat] = 1.0
            elif -1.0 in found_states:
                labels[cat] = -1.0
            else:
                labels[cat] = 0.0

    # Derive "No Finding": 1.0 if no positive/uncertain pathology (excluding Support Devices)
    pathology_cats = [c for c in CHEXPERT_14_LABELS if c not in ("No Finding", "Support Devices")]
    has_pos_or_unc = any(labels[c] in (1.0, -1.0) for c in pathology_cats)
    if not has_pos_or_unc and NORMAL_REPORT_REGEX.search(report_text):
        labels["No Finding"] = 1.0
    elif has_pos_or_unc:
        labels["No Finding"] = 0.0

    # Extra 15th category from MIDL 2026 paper: "heart"
    if re.search(r"\b(heart|cardiac silhouette|cardiomegaly)\b", report_text, re.IGNORECASE):
        labels["heart"] = 1.0
    else:
        labels["heart"] = np.nan

    return labels


def labels_to_binary_vector(labels: Dict[str, float], include_uncertain_as_pos: bool = False) -> np.ndarray:
    """Convert CheXpert-14 dict to binary vector for Clinical Entity F1 computation."""
    vec = []
    for cat in CHEXPERT_14_LABELS:
        val = labels.get(cat, np.nan)
        if val == 1.0 or (include_uncertain_as_pos and val == -1.0):
            vec.append(1)
        else:
            vec.append(0)
    return np.array(vec, dtype=np.int32)
