"""Balanced clinical question generator adapted from LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation.

Implements all 15 clinical categories x 6 question templates (90 templates) from Appendix A of:
  Aas-Alas et al. (MIDL 2026), "MIMIC-CXR-VQA: A Medical Visual Question Answering Dataset
  Constructed with LLaMA-based Annotations".
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import numpy as np

QUESTION_TEMPLATES: Dict[str, List[str]] = {
    "Atelectasis": [
        "Is Atelectasis observed?",
        "Can Atelectasis be identified?",
        "Are there signs of Atelectasis?",
        "What evidence of Atelectasis is present?",
        "Does the patient have Atelectasis?",
        "Are there indications of Atelectasis?",
    ],
    "Cardiomegaly": [
        "Is Cardiomegaly present?",
        "Can Cardiomegaly be detected?",
        "Are there signs of Cardiomegaly?",
        "What suggests Cardiomegaly in the findings?",
        "Is there evidence of Cardiomegaly?",
        "Does the image show Cardiomegaly?",
    ],
    "Consolidation": [
        "Is Consolidation observed?",
        "Can Consolidation be identified?",
        "Are there signs of Consolidation?",
        "What evidence of Consolidation is visible?",
        "Does the image indicate Consolidation?",
        "Are there indications of Consolidation?",
    ],
    "Edema": [
        "Is Edema observed?",
        "Can Edema be detected?",
        "Are there signs of Edema?",
        "What evidence of Edema is present?",
        "Does the image suggest Edema?",
        "Are there indications of Edema?",
    ],
    "Enlarged Cardiomediastinum": [
        "Is the Cardiomediastinum enlarged?",
        "Can an enlarged Cardiomediastinum be detected?",
        "Are there signs of an enlarged Cardiomediastinum?",
        "What suggests an enlarged Cardiomediastinum?",
        "Is the Cardiomediastinum abnormal in size?",
        "Are there indications of an enlarged Cardiomediastinum?",
    ],
    "Fracture": [
        "Is a Fracture visible?",
        "Can a Fracture be identified?",
        "Are there signs of a Fracture?",
        "What evidence of a Fracture is present?",
        "Does the image indicate a Fracture?",
        "Are there indications of a Fracture?",
    ],
    "Lung Lesion": [
        "Is a Lung Lesion observed?",
        "Can a Lung Lesion be detected?",
        "Are there signs of a Lung Lesion?",
        "What suggests a Lung Lesion in the findings?",
        "Is there evidence of a Lung Lesion?",
        "Does the image show a Lung Lesion?",
    ],
    "Lung Opacity": [
        "Is Lung Opacity present?",
        "Can Lung Opacity be identified?",
        "Are there signs of Lung Opacity?",
        "What evidence of Lung Opacity is visible?",
        "Does the image indicate Lung Opacity?",
        "Are there indications of Lung Opacity?",
    ],
    "No Finding": [
        "Are there any findings?",
        "Is there any finding in the image?",
        "Can any abnormalities be detected?",
        "Are there indications of findings in the image?",
        "Are there any abnormalities present?",
        "Do you see any findings in the image?",
    ],
    "Pleural Effusion": [
        "Is Pleural Effusion present?",
        "Can Pleural Effusion be detected?",
        "Are there signs of Pleural Effusion?",
        "What evidence of Pleural Effusion is visible?",
        "Does the image suggest Pleural Effusion?",
        "Are there indications of Pleural Effusion?",
    ],
    "Pleural Other": [
        "Is there any Pleural abnormality?",
        "Can Pleural findings be identified?",
        "Are there signs of Pleural conditions?",
        "What Pleural abnormalities are present?",
        "Are there unusual Pleural findings?",
        "Does the image suggest any Pleural conditions?",
    ],
    "Pneumonia": [
        "Is Pneumonia observed?",
        "Can Pneumonia be detected?",
        "Are there signs of Pneumonia?",
        "What evidence of Pneumonia is present?",
        "Does the image indicate Pneumonia?",
        "Are there indications of Pneumonia?",
    ],
    "Pneumothorax": [
        "Is Pneumothorax present?",
        "Can Pneumothorax be detected?",
        "Are there signs of Pneumothorax?",
        "What evidence of Pneumothorax is visible?",
        "Does the image suggest Pneumothorax?",
        "Are there indications of Pneumothorax?",
    ],
    "Support Devices": [
        "Which Support Devices are found?",
        "What types of support devices are present?",
        "Which support devices can be identified?",
        "Are there any support devices observed?",
        "What support devices are detected?",
        "Can any support devices be found?",
    ],
    "heart": [
        "Is the heart size normal?",
        "Does the heart appear enlarged?",
        "How is the size of the heart?",
        "Is the heart size within the expected range?",
        "Does the radiograph suggest a normal heart size?",
        "Is there any indication of an enlarged heart?",
    ],
}


class BalancedQuestionGenerator:
    """
    Adapted from LightVED-prhlt/MIMIC-CXR-VQA-Dataset_Creation/GenerateQuestions.py.

    Key adaptation for Kaggle simhadrisadaram/mimic-cxr-dataset:
      - Works directly on per-report CheXpert-14 + `heart` labels extracted from `text`.
      - Supports doubly-balanced sampling (positive + explicit negative + uncertain + NaN negatives)
        with a configurable `max_questions_per_study` cap to keep dataset size tractable while
        maintaining balanced category & polarity coverage.
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def generate_for_study(
        self,
        labels_dict: Dict[str, float],
        max_questions_per_study: int = 6,
    ) -> List[Tuple[str, float, str]]:
        """Generate balanced `(label_category, label_value, question_text)` tuples for one study."""
        pos_items: List[Tuple[str, float, str]] = []
        neg_or_unc_items: List[Tuple[str, float, str]] = []
        nan_categories: List[str] = []

        for cat, val in labels_dict.items():
            if cat not in QUESTION_TEMPLATES:
                continue
            if isinstance(val, float) and np.isnan(val):
                if cat != "No Finding":
                    nan_categories.append(cat)
            elif val == 1.0:
                q = self.rng.choice(QUESTION_TEMPLATES[cat])
                pos_items.append((cat, 1.0, q))
            elif val in (0.0, -1.0):
                q = self.rng.choice(QUESTION_TEMPLATES[cat])
                neg_or_unc_items.append((cat, float(val), q))

        # Mirror LightVED-prhlt balancing: pair positive findings with explicit/NaN negatives
        selected: List[Tuple[str, float, str]] = []
        self.rng.shuffle(pos_items)
        self.rng.shuffle(neg_or_unc_items)
        self.rng.shuffle(nan_categories)

        # Target ~50% positive / ~50% negative+uncertain
        max_pos = max(1, max_questions_per_study // 2)
        selected.extend(pos_items[:max_pos])

        remaining = max_questions_per_study - len(selected)
        take_explicit_neg = min(len(neg_or_unc_items), max(1, remaining // 2))
        selected.extend(neg_or_unc_items[:take_explicit_neg])

        remaining = max_questions_per_study - len(selected)
        for cat in nan_categories[:remaining]:
            q = self.rng.choice(QUESTION_TEMPLATES[cat])
            selected.append((cat, float("nan"), q))

        # Always include a general "No Finding" question if we still have room
        if len(selected) < max_questions_per_study and not any(x[0] == "No Finding" for x in selected):
            nf_val = labels_dict.get("No Finding", float("nan"))
            selected.append(("No Finding", float(nf_val), self.rng.choice(QUESTION_TEMPLATES["No Finding"])))

        return selected[:max_questions_per_study]
