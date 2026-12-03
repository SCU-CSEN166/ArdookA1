"""Spreadsheet ingestion, schema normalization, and output serialization."""

from __future__ import annotations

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


def build_grant_text(row: pd.Series | dict) -> str:
    """Build structured text putting eligibility and grant type before long descriptions."""
    program = str(row.get("program_english") or row.get("program") or "").strip()
    grant_type = str(row.get("grant_type") or "").strip()
    requirements = str(
        row.get("requirements_english") or row.get("requirements") or ""
    ).strip()
    status = str(row.get("status") or "").strip()
    amount = str(row.get("amount") or "").strip()
    deadline = str(row.get("deadline") or "").strip()

    fields = [
        ("Program", program),
        ("Type", grant_type),
        ("Eligibility & Requirements", requirements),
        ("Status", status),
        ("Amount", amount),
        ("Deadline", deadline),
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
        target_sheet = sheet_name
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

    # Clean text fields while keeping extra unmapped columns (e.g., Grant ID, Fit, Applied?) intact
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
