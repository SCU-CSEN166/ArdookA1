from dataclasses import dataclass, field
import os
from typing import Dict, List, Optional
import pandas as pd


COLUMN_ALIASES: Dict[str, List[str]] = {
    "program": ["program", "name", "grant name", "title"],
    "requirements": ["requirements", "core requirements", "description"],
    "grant_type": ["type", "grant type"],
    "amount": ["amount", "amount / benefit"],
    "deadline": ["deadline"],
    "status": ["current status (as last reported)", "status", "application_status"],
    "fit_rationale": ["why it fits ardook data", "why it fits"],
    "disqualifier": ["key concern / disqualifier", "disqualifier", "concerns"],
    "link": ["link", "official source", "url"],
    "name_english": ["name_english"],
    "requirements_english": ["requirements_english"],
}


@dataclass
class GrantRecord:
    program: str = "Unknown Program"
    requirements: str = ""
    grant_type: str = ""
    amount: str = ""
    deadline: str = ""
    status: str = ""
    fit_rationale: str = ""
    disqualifier: str = ""
    link: str = ""
    name_english: str = ""
    requirements_english: str = ""
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def effective_program(self) -> str:
        return self.name_english.strip() or self.program.strip()

    @property
    def effective_requirements(self) -> str:
        return self.requirements_english.strip() or self.requirements.strip()

    def to_grant_text(self, include_metadata: bool = True) -> str:
        parts: List[str] = []
        if self.effective_program and self.effective_program.lower() != "nan":
            parts.append(f"Program: {self.effective_program}")
        if self.effective_requirements and self.effective_requirements.lower() != "nan":
            parts.append(f"Requirements: {self.effective_requirements}")

        if include_metadata:
            for label, val in [
                ("Type", self.grant_type),
                ("Amount", self.amount),
                ("Deadline", self.deadline),
                ("Fit Notes", self.fit_rationale),
                ("Disqualifier", self.disqualifier),
            ]:
                if val and val.strip().lower() not in {"", "nan", "none"}:
                    parts.append(f"{label}: {val.strip()}")

        return " | ".join(parts)


@dataclass
class TrainingPair:
    sentence_1: str
    sentence_2: str
    label: float
    metadata: Optional[Dict[str, object]] = None


def _clean_cell(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    text = str(val).strip()
    return "" if text.lower() == "nan" else text


def _build_lookup_map(df: pd.DataFrame) -> Dict[str, str]:
    return {str(col).strip().lower(): str(col) for col in df.columns}


def _extract_value(row: pd.Series, lookup: Dict[str, str], canonical_key: str) -> str:
    for alias in COLUMN_ALIASES.get(canonical_key, []):
        actual_col = lookup.get(alias.lower())
        if actual_col is not None:
            cleaned = _clean_cell(row.get(actual_col))
            if cleaned:
                return cleaned
    return ""


def load_grants_df(
    file_path: str,
    sheet_name: Optional[str] = None,
    drop_empty_core: bool = True,
) -> pd.DataFrame:
    """
    Load grant opportunities from .xlsx or .xlsm and add normalized columns:
    `program`, `requirements`, `grant_type`, `amount`, `deadline`, `status`,
    `fit_rationale`, `disqualifier`, `link`, `name_english`, `requirements_english`,
    and `grant_text`.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Grant file not found: {file_path}")

    target_sheet = sheet_name if sheet_name is not None else 0
    df = pd.read_excel(file_path, sheet_name=target_sheet)
    if df.empty:
        return pd.DataFrame(
            columns=[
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
        )

    lookup = _build_lookup_map(df)

    records: List[GrantRecord] = []
    known_actual_cols = set()
    for aliases in COLUMN_ALIASES.values():
        for alias in aliases:
            if alias.lower() in lookup:
                known_actual_cols.add(lookup[alias.lower()])

    for _, row in df.iterrows():
        extra = {
            col: row[col]
            for col in df.columns
            if col not in known_actual_cols
        }
        records.append(
            GrantRecord(
                program=_extract_value(row, lookup, "program") or "Unknown Program",
                requirements=_extract_value(row, lookup, "requirements"),
                grant_type=_extract_value(row, lookup, "grant_type"),
                amount=_extract_value(row, lookup, "amount"),
                deadline=_extract_value(row, lookup, "deadline"),
                status=_extract_value(row, lookup, "status"),
                fit_rationale=_extract_value(row, lookup, "fit_rationale"),
                disqualifier=_extract_value(row, lookup, "disqualifier"),
                link=_extract_value(row, lookup, "link"),
                name_english=_extract_value(row, lookup, "name_english"),
                requirements_english=_extract_value(row, lookup, "requirements_english"),
                extra=extra,
            )
        )

    if drop_empty_core:
        records = [
            r for r in records
            if not (r.program == "Unknown Program" and not r.requirements)
        ]

    normalized_rows = []
    for r in records:
        base = {
            "program": r.program,
            "requirements": r.requirements,
            "grant_type": r.grant_type,
            "amount": r.amount,
            "deadline": r.deadline,
            "status": r.status,
            "fit_rationale": r.fit_rationale,
            "disqualifier": r.disqualifier,
            "link": r.link,
            "name_english": r.name_english,
            "requirements_english": r.requirements_english,
            "grant_text": r.to_grant_text(include_metadata=True),
        }
        base.update(r.extra)
        normalized_rows.append(base)

    return pd.DataFrame(normalized_rows).reset_index(drop=True)


def load_training_pairs(file_path: str, sheet_name: Optional[str] = None) -> List[TrainingPair]:
    """Load (Sentence_1, Sentence_2, Label) training pairs with positional fallback."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Training file not found: {file_path}")

    df = pd.read_excel(file_path, sheet_name=sheet_name if sheet_name is not None else 0)
    if df.empty:
        return []

    lookup = _build_lookup_map(df)
    s1_col = lookup.get("sentence_1") or df.columns[0]
    s2_col = lookup.get("sentence_2") or df.columns[1]
    label_col = lookup.get("label") or df.columns[2]

    pairs: List[TrainingPair] = []
    for _, row in df.iterrows():
        s1 = _clean_cell(row[s1_col])
        s2 = _clean_cell(row[s2_col])
        if not s1 or not s2 or pd.isna(row[label_col]):
            continue
        pairs.append(
            TrainingPair(
                sentence_1=s1,
                sentence_2=s2,
                label=float(row[label_col]),
            )
        )
    return pairs


def export_dataframe(df: pd.DataFrame, output_path: str, sheet_name: str = "Results") -> str:
    """Export a DataFrame to .xlsx or .csv based on file extension."""
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".csv":
        df.to_csv(output_path, index=False)
    else:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return output_path