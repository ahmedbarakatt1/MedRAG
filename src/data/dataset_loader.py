"""Dataset loader for Kaggle simhadrisadaram/mimic-cxr-dataset with patient-disjoint splits."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PRIOR_REFERENCE_PATTERNS = [
    r"\bprior\b",
    r"\bprevious(ly)?\b",
    r"\bcompar(ed|ison)\b",
    r"\bunchanged\b",
    r"\binterval\b",
    r"\bstable\b",
    r"\bworsen(ed|ing)\b",
    r"\bimprov(ed|ing|ement)\b",
    r"\bnew(ly)?\b",
    r"\bremains?\b",
    r"\bfollow[\s-]?up\b",
    r"\bpersist(s|ent|ing)\b",
    r"\bresolv(ed|ing)\b",
]
PRIOR_REFERENCE_REGEX = re.compile("|".join(PRIOR_REFERENCE_PATTERNS), re.IGNORECASE)


def download_mimic_cxr_kaggle(
    handle: str = "simhadrisadaram/mimic-cxr-dataset",
    local_override: Optional[str] = None,
) -> Path:
    """Download or locate the Kaggle MIMIC-CXR dataset directory."""
    if local_override and Path(local_override).exists():
        return Path(local_override)
    env_override = os.environ.get("MIMIC_CXR_DIR")
    if env_override and Path(env_override).exists():
        return Path(env_override)

    # Prefer Kaggle's read-only mounted input directory when attached (0 GB disk overhead)
    for k_cand in (
        Path("/kaggle/input/mimic-cxr-dataset"),
        Path("/kaggle/input/datasets/simhadrisadaram/mimic-cxr-dataset"),
    ):
        if k_cand.exists():
            print(f"[DatasetLoader] Using mounted Kaggle input dataset: {k_cand}", flush=True)
            return k_cand

    import kagglehub

    path = Path(kagglehub.dataset_download(handle))
    return path


def _parse_image_field(raw_val: object) -> Optional[str]:
    """Handle both bare path strings and Python-list-formatted strings like \"['files/p10/...jpg']\"."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)) and len(parsed) > 0:
                s = str(parsed[0]).strip()
        except Exception:
            s = s.strip("[]'\" ")
    return s.replace("\\", "/").lstrip("/")


def _find_image_root(dataset_root: Path, sample_rel_paths: List[str]) -> Path:
    """Locate the base directory under dataset_root (shallow depth<=2 scan, fast on FUSE mounts)."""
    candidates = [dataset_root]
    for d1 in dataset_root.iterdir():
        if d1.is_dir():
            candidates.append(d1)
            for name in ("official_data_iccv_final", "files", "images", "mimic-cxr-jpg"):
                sub = d1 / name
                if sub.is_dir():
                    candidates.append(sub)
    for name in ("official_data_iccv_final", "files", "images", "mimic-cxr-jpg"):
        sub = dataset_root / name
        if sub.is_dir():
            candidates.append(sub)
            for sub2_name in ("files", "images"):
                sub2 = sub / sub2_name
                if sub2.is_dir():
                    candidates.append(sub2)

    seen = set()
    unique_candidates = []
    for c in candidates:
        rc = c.resolve()
        if rc not in seen:
            seen.add(rc)
            unique_candidates.append(c)

    best_root = dataset_root
    best_hits = -1
    for cand in unique_candidates:
        hits = 0
        for rel in sample_rel_paths[:20]:
            if (cand / rel).exists():
                hits += 1
            elif rel.startswith("files/") and (cand / rel[len("files/"):]).exists():
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_root = cand
    return best_root


def _resolve_single_image(img_root: Path, rel_path: str) -> Optional[str]:
    p1 = img_root / rel_path
    if p1.exists():
        return str(p1)
    if rel_path.startswith("files/"):
        p2 = img_root / rel_path[len("files/"):]
        if p2.exists():
            return str(p2)
    p3 = img_root / "official_data_iccv_final" / rel_path
    if p3.exists():
        return str(p3)
    p4 = img_root / "official_data_iccv_final" / "files" / rel_path
    if p4.exists():
        return str(p4)
    return None


def clean_report_text(text: str) -> str:
    """Normalize whitespace and de-identification artifacts in MIMIC-CXR report text."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def count_prior_references(text: str) -> int:
    """Count temporal/prior-study reference tokens (for CXR-PRO / CXR-RePaiR-Gen analysis)."""
    if not isinstance(text, str):
        return 0
    return len(PRIOR_REFERENCE_REGEX.findall(text))


def extract_view_label(row: pd.Series) -> str:
    """Determine radiographic projection view (PA, AP, Lateral, or Unknown)."""
    for col in ("view", "ViewPosition", "view_position"):
        if col in row and pd.notna(row[col]) and str(row[col]).strip():
            return str(row[col]).strip().upper()
    for col in ("PA", "AP", "Lateral", "LATERAL"):
        if col in row and pd.notna(row[col]):
            try:
                if float(row[col]) == 1.0:
                    return col.upper()
            except Exception:
                pass
    return "UNKNOWN"


def extract_indication_from_text(text: str) -> str:
    """Fallback indication extractor when raw MIMIC .txt headers are not present."""
    if not isinstance(text, str):
        return "Chest radiograph clinical evaluation"
    patterns = [
        r"(?i)INDICATION[:;]\s*(.*?)(?:\n|FINDINGS:|IMPRESSION:|$)",
        r"(?i)HISTORY[:;]\s*(.*?)(?:\n|FINDINGS:|IMPRESSION:|$)",
        r"(?i)CLINICAL INFORMATION[:;]\s*(.*?)(?:\n|FINDINGS:|IMPRESSION:|$)",
        r"(?i)REASON FOR EXAM(?:INATION)?[:;]\s*(.*?)(?:\n|FINDINGS:|IMPRESSION:|$)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL)
        if m and m.group(1).strip():
            return " ".join(m.group(1).split())[:300]
    return "Routine chest radiograph clinical evaluation (single-study assessment)"


def load_mimic_cxr_dataframe(
    dataset_root: Path,
    max_scan_rows: Optional[int] = 6000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and validate CSVs from Kaggle simhadrisadaram/mimic-cxr-dataset (shallow fast scan)."""
    csv_files: List[Path] = list(dataset_root.glob("*.csv"))
    if not csv_files:
        csv_files = list(dataset_root.glob("*/*.csv"))
    if not csv_files:
        csv_files = list(dataset_root.glob("*/*/*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {dataset_root}")

    train_csv = None
    val_csv = None
    for f in sorted(csv_files):
        lname = f.name.lower()
        if "train" in lname and train_csv is None:
            train_csv = f
        elif ("val" in lname or "test" in lname) and val_csv is None:
            val_csv = f

    if train_csv is None:
        train_csv = sorted(csv_files)[0]

    train_df = pd.read_csv(train_csv, nrows=max_scan_rows)
    val_df = pd.read_csv(val_csv, nrows=max_scan_rows) if val_csv else pd.DataFrame()

    # Standardize columns
    def _normalize(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.copy()
        # Identify text column (assignment states: "the text column is the report")
        text_col = "text" if "text" in df.columns else next(
            (c for c in df.columns if "report" in c.lower() or "text" in c.lower()),
            None,
        )
        img_col = "image" if "image" in df.columns else next(
            (c for c in df.columns if "img" in c.lower() or "image" in c.lower() or "path" in c.lower()),
            None,
        )
        subj_col = "subject_id" if "subject_id" in df.columns else next(
            (c for c in df.columns if "subject" in c.lower() or "patient" in c.lower()),
            None,
        )
        if text_col is None or img_col is None:
            raise ValueError(f"Expected text & image columns in {list(df.columns)}")

        df["report_text"] = df[text_col].apply(clean_report_text)
        df["rel_image"] = df[img_col].apply(_parse_image_field)
        if subj_col is not None:
            df["subject_id"] = df[subj_col].astype(str)
        else:
            df["subject_id"] = [f"{split_name}_subj_{i}" for i in range(len(df))]

        df["view_position"] = df.apply(extract_view_label, axis=1)
        df["indication"] = df["report_text"].apply(extract_indication_from_text)
        df["prior_ref_count"] = df["report_text"].apply(count_prior_references)
        df["source_split"] = split_name

        # Filter empty reports / missing paths
        df = df[df["report_text"].str.len() >= 25].copy()
        df = df[df["rel_image"].notna()].copy()
        return df

    train_df = _normalize(train_df, "train")
    val_df = _normalize(val_df, "validate")

    # Resolve image root using sample relative paths
    sample_rels = train_df["rel_image"].head(50).tolist()
    img_root = _find_image_root(dataset_root, sample_rels)

    def _attach_paths(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.copy()
        df["image_path"] = df["rel_image"].apply(lambda r: _resolve_single_image(img_root, r))
        df = df[df["image_path"].notna()].copy()
        df = df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
        return df

    train_df = _attach_paths(train_df)
    val_df = _attach_paths(val_df)
    return train_df, val_df


def build_patient_disjoint_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    corpus_size: int = 2500,
    finetune_train_size: int = 1500,
    finetune_val_size: int = 250,
    eval_test_size: int = 250,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Create strictly patient-disjoint splits across:
      - corpus: Retrieval knowledge base indexed by CLIP, BiomedCLIP, ColPali
      - finetune_train: Image-report pairs for ColPali LoRA fine-tuning
      - finetune_val: Validation split for LoRA early stopping & Recall@K tracking
      - eval_test: Held-out unseen patients for Retrieval, Report Generation, and QA evaluation
    """
    rng = np.random.default_rng(seed)

    # Prefer official validate CSV for held-out eval_test (removing any overlapping subjects from train)
    if not val_df.empty and len(val_df) >= eval_test_size:
        val_subjects = val_df["subject_id"].unique()
        rng.shuffle(val_subjects)
        test_subjs = set()
        test_rows = []
        for s in val_subjects:
            sub = val_df[val_df["subject_id"] == s]
            test_rows.append(sub)
            test_subjs.add(s)
            if sum(len(x) for x in test_rows) >= eval_test_size:
                break
        eval_test_df = pd.concat(test_rows, ignore_index=True).head(eval_test_size).copy()
        # Exclude any subject present in eval_test from train_df
        clean_train = train_df[~train_df["subject_id"].isin(test_subjs)].copy()
    else:
        combined = pd.concat([train_df, val_df], ignore_index=True)
        all_subjs = combined["subject_id"].unique()
        rng.shuffle(all_subjs)
        n_test_subjs = max(1, int(len(all_subjs) * 0.12))
        test_subjs = set(all_subjs[:n_test_subjs])
        eval_test_df = combined[combined["subject_id"].isin(test_subjs)].head(eval_test_size).copy()
        clean_train = combined[~combined["subject_id"].isin(test_subjs)].copy()

    # Partition clean_train by subject_id into corpus, finetune_train, finetune_val
    train_subjs = clean_train["subject_id"].unique()
    rng.shuffle(train_subjs)

    def _take_by_subject(df_pool: pd.DataFrame, subj_list: np.ndarray, target_n: int, start_idx: int):
        picked = []
        used_subjs = set()
        idx = start_idx
        total = 0
        while idx < len(subj_list) and total < target_n:
            s = subj_list[idx]
            sub = df_pool[df_pool["subject_id"] == s]
            picked.append(sub)
            used_subjs.add(s)
            total += len(sub)
            idx += 1
        out_df = pd.concat(picked, ignore_index=True).head(target_n).copy() if picked else df_pool.head(0).copy()
        return out_df, used_subjs, idx

    corpus_df, corpus_subjs, ptr = _take_by_subject(clean_train, train_subjs, corpus_size, 0)
    ft_train_df, ft_train_subjs, ptr = _take_by_subject(clean_train, train_subjs, finetune_train_size, ptr)
    ft_val_df, ft_val_subjs, ptr = _take_by_subject(clean_train, train_subjs, finetune_val_size, ptr)

    # Verify zero subject overlap across all splits
    assert len(set(corpus_df["subject_id"]) & set(eval_test_df["subject_id"])) == 0
    assert len(set(ft_train_df["subject_id"]) & set(eval_test_df["subject_id"])) == 0
    assert len(set(ft_val_df["subject_id"]) & set(eval_test_df["subject_id"])) == 0

    for name, d in [
        ("corpus", corpus_df),
        ("finetune_train", ft_train_df),
        ("finetune_val", ft_val_df),
        ("eval_test", eval_test_df),
    ]:
        d["study_uid"] = [f"{name}_{i:05d}" for i in range(len(d))]

    return {
        "corpus": corpus_df.reset_index(drop=True),
        "finetune_train": ft_train_df.reset_index(drop=True),
        "finetune_val": ft_val_df.reset_index(drop=True),
        "eval_test": eval_test_df.reset_index(drop=True),
    }
