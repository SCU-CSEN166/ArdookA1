"""Spreadsheet ingestion, schema normalization, training pair loading, and serialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

# Canonical column aliases mapped from heterogeneous tracker spreadsheets
COLUMN_ALIASES: Dict[str, List[str]] = {
    "program": ["program", "grant name", "name", "title", "opportunity", "grant"],
    "grant_type": ["type", "grant type", "grant_type", "category", "funding type"],
    "amount": ["amount / benefit", "amount", "benefit", "funding", "award", "prize"],
    "deadline": ["deadline", "due date", "closing date", "application deadline"],
    "status": [
        "current status (as last reported)",
        "current status",
        "status",
        "application_status",
        "state",
    ],
    "requirements": [
        "core requirements",
        "requirements",
        "eligibility",
        "criteria",
        "description",
    ],
    "fit_rationale": [
        "why it fits ardook data",
        "why it fits",
        "fit_rationale",
        "rationale",
        "notes",
    ],
    "disqualifier": [
        "key concern / disqualifier",
        "disqualifier",
        "concerns",
        "risks",
        "exclusions",
    ],
    "link": ["official source", "link", "url", "website", "source"],
}

CANONICAL_ORDER = [
    "program",
    "requirements",
    "grant_type",
    "amount",
    "deadline",
    "status",
    "fit_rationale",
    "disqualifier",
    "link",
    "name_english",
    "requirements_english",
    "grant_text",
]


@dataclass
class TrainingPair:
    """Single Cross-Encoder training example."""

    sentence_1: str
    sentence_2: str
    label: float

def build_grant_text(row: pd.Series | dict) -> str:
    """Build structured text with eligibility, status, and disqualifiers before secondary notes."""
    program = str(row.get("program_english") or row.get("program") or "").strip()
    grant_type = str(row.get("grant_type") or "").strip()
    requirements = str(
        row.get("requirements_english") or row.get("requirements") or ""
    ).strip()
    status = str(row.get("status") or "").strip()
    amount = str(row.get("amount") or "").strip()
    deadline = str(row.get("deadline") or "").strip()
    disqualifier = str(row.get("disqualifier") or "").strip()
    fit_rationale = str(row.get("fit_rationale") or "").strip()

    fields = [
        ("Program", program),
        ("Type", grant_type),
        ("Eligibility & Requirements", requirements),
        ("Disqualifier / Concern", disqualifier),
        ("Status", status),
        ("Amount", amount),
        ("Deadline", deadline),
        ("Fit Notes", fit_rationale),
    ]
    return " | ".join(f"{label}: {val}" for label, val in fields if val)


def _match_canonical_column(col_name: str) -> str | None:
    normalized = str(col_name).strip().lower()
    for canonical, aliases in COLUMN_ALIASES.items():
        if normalized in aliases:
            return canonical
    return None


def load_grants_df(
    filepath: str | Path,
    sheet_name: str | int | None = 0,
) -> pd.DataFrame:
    """Load an Excel or CSV grant tracker, normalize schema, and preserve extra columns."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Grant file not found: {path}")

    if path.suffix.lower() == ".csv":
        raw_df = pd.read_csv(path)
    else:
        xls = pd.ExcelFile(path)
        target_sheet = sheet_name if sheet_name is not None else 0
        if isinstance(sheet_name, str) and sheet_name not in xls.sheet_names:
            target_sheet = xls.sheet_names[0]
        raw_df = pd.read_excel(xls, sheet_name=target_sheet)

    raw_df = raw_df.dropna(how="all").reset_index(drop=True)

    rename_map: Dict[str, str] = {}
    used_targets: set[str] = set()
    for col in raw_df.columns:
        target = _match_canonical_column(col)
        if target and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)

    df = raw_df.rename(columns=rename_map).copy()

    for canonical in CANONICAL_ORDER:
        if canonical not in df.columns:
            df[canonical] = ""

    text_cols = [
        "program",
        "requirements",
        "grant_type",
        "amount",
        "deadline",
        "status",
        "fit_rationale",
        "disqualifier",
        "link",
        "name_english",
        "requirements_english",
    ]
    for col in text_cols:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["grant_text"] = df.apply(build_grant_text, axis=1)

    extra_cols = [c for c in df.columns if c not in CANONICAL_ORDER]
    return df[CANONICAL_ORDER + extra_cols]


def _parse_training_label(val: object) -> float:
    """Normalize numeric (0..1 or 0..3) or string labels into [0.0, 1.0]."""
    if isinstance(val, (int, float)) and not pd.isna(val):
        fval = float(val)
        if fval > 1.0:
            # Map 0..3 ordinal scale (Poor=0, Moderate=1, Strong=2, Excellent=3) to [0, 1]
            return min(1.0, max(0.0, fval / 3.0))
        return min(1.0, max(0.0, fval))

    text = str(val).strip().lower()
    mapping = {
        "excellent": 1.0,
        "strong": 0.85,
        "good": 1.0,
        "useful": 1.0,
        "yes": 1.0,
        "1": 1.0,
        "moderate": 0.4,
        "poor": 0.0,
        "bad": 0.0,
        "not useful": 0.0,
        "no": 0.0,
        "0": 0.0,
    }
    return mapping.get(text, 0.0)


def load_training_pairs(
    filepath: str | Path,
    sheet_name: str | int | None = None,
) -> List[TrainingPair]:
    """Load (sentence_1, sentence_2, label) pairs for Cross-Encoder fine-tuning."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        xls = pd.ExcelFile(path)
        target_sheet = sheet_name if sheet_name is not None else xls.sheet_names[0]
        if isinstance(target_sheet, str) and target_sheet not in xls.sheet_names:
            target_sheet = xls.sheet_names[0]
        df = pd.read_excel(xls, sheet_name=target_sheet)

    df = df.dropna(how="all").reset_index(drop=True)
    col_map = {str(c).strip().lower(): c for c in df.columns}

    s1_col = next(
        (col_map[k] for k in ["sentence_1", "profile", "query", "org_profile", "organization"] if k in col_map),
        None,
    )
    s2_col = next(
        (col_map[k] for k in ["sentence_2", "grant_text", "grant", "document", "text"] if k in col_map),
        None,
    )
    lbl_col = next(
        (col_map[k] for k in ["label", "score", "fit", "target", "y"] if k in col_map),
        None,
    )

    if s1_col is None or lbl_col is None:
        raise ValueError(
            f"Training file {path} missing required columns. Found: {list(df.columns)}"
        )

    # If sentence_2 / grant_text is absent, synthesize it from canonical grant columns
    if s2_col is None:
        norm_df = load_grants_df(path, sheet_name=sheet_name)
        s2_series = norm_df["grant_text"]
    else:
        s2_series = df[s2_col].fillna("").astype(str).str.strip()

    pairs: List[TrainingPair] = []
    for idx, row in df.iterrows():
        s1 = str(row[s1_col]).strip() if pd.notna(row[s1_col]) else ""
        s2 = str(s2_series.iloc[idx]).strip()
        if not s1 or not s2 or pd.isna(row[lbl_col]):
            continue
        pairs.append(
            TrainingPair(
                sentence_1=s1,
                sentence_2=s2,
                label=_parse_training_label(row[lbl_col]),
            )
        )

    if not pairs:
        raise ValueError(f"No valid training pairs parsed from {path}")
    return pairs


def save_dataframe(
    df: pd.DataFrame,
    output_path: str | Path,
    sheet_name: str = "Ranked Grants",
) -> Path:
    """Save a DataFrame to .xlsx or .csv based on file extension."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
    else:
        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return out
