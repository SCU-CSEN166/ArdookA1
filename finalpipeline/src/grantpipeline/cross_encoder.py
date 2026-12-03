"""Stage-2 Cross-Encoder training, reranking, fit tier mapping, and threshold calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd
import re
import torch
from datasets import Dataset
from sentence_transformers import (
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

FIT_LABELS = {
    0: "Poor",
    1: "Moderate",
    2: "Strong",
    3: "Excellent",
}

# Calibrated for compressed fine-tuned sigmoid scores (~0.003-0.028):
# [Poor/Moderate, Moderate/Strong (Useful cutoff), Strong/Excellent]
DEFAULT_BINS: Tuple[float, float, float] = (0.005, 0.012, 0.022)


def score_to_fit_id(
    score: float,
    bins: Sequence[float] = DEFAULT_BINS,
) -> int:
    """Map a continuous [0, 1] Cross-Encoder score to an ordinal fit ID (0..3)."""
    if len(bins) != 3:
        raise ValueError(f"Expected 3 bin thresholds, got {len(bins)}: {bins}")
    t_mod, t_strong, t_exc = bins
    if score < t_mod:
        return 0
    if score < t_strong:
        return 1
    if score < t_exc:
        return 2
    return 3


def fit_id_to_label(fit_id: int) -> str:
    """Convert ordinal fit ID (0..3) to human-readable label."""
    return FIT_LABELS.get(int(fit_id), "Poor")


def fit_id_to_utility(fit_id: int) -> str:
    """Map ordinal fit ID (0..3) to binary utility label."""
    return "Useful" if int(fit_id) >= 2 else "Not Useful"


def find_optimal_useful_threshold(
    y_true: Iterable[int],
    scores: Iterable[float],
    grid: np.ndarray | None = None,
) -> float:
    """Select the score threshold maximizing binary F1 for Useful (Strong/Excellent)."""
    y_arr = np.asarray(list(y_true), dtype=int)
    s_arr = np.asarray(list(scores), dtype=float)
    if grid is None:
        s_min = float(s_arr.min()) if len(s_arr) > 0 else 0.003
        s_max = float(s_arr.max()) if len(s_arr) > 0 else 0.05
        low = max(0.001, s_min)
        high = max(low + 0.01, min(0.50, s_max * 1.1))
        grid = np.linspace(low, high, 100)

    best_thresh = DEFAULT_BINS[1]
    best_f1 = -1.0
    for t in grid:
        preds = (s_arr >= t).astype(int)
        score = f1_score(y_arr, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thresh = float(t)
    return round(float(best_thresh), 6)


def make_bins_with_useful_threshold(
    useful_threshold: float,
    base_bins: Sequence[float] = DEFAULT_BINS,
) -> Tuple[float, float, float]:
    """Construct valid 3-element bins centered on a custom Useful (Strong) cutoff."""
    t_strong = float(useful_threshold)
    t_mod = min(float(base_bins[0]), round(t_strong * 0.45, 6))
    t_exc = max(float(base_bins[2]), round(min(0.99, t_strong * 1.8), 6))
    if t_mod >= t_strong:
        t_mod = round(t_strong * 0.5, 6)
    if t_exc <= t_strong:
        t_exc = round(min(0.99, t_strong + 0.01), 6)
    return (t_mod, t_strong, t_exc)


def format_grant_for_cross_encoder(row: pd.Series | dict) -> str:
    """Format a grant row with eligibility, status, and disqualifiers first."""
    program = str(row.get("program_english") or row.get("program") or "").strip()
    grant_type = str(row.get("grant_type") or "").strip()
    requirements = str(
        row.get("requirements_english") or row.get("requirements") or ""
    ).strip()
    disqualifier = str(row.get("disqualifier") or "").strip()
    status = str(row.get("status") or "").strip()
    amount = str(row.get("amount") or "").strip()
    deadline = str(row.get("deadline") or "").strip()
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


def _pairs_to_dataset(pairs: Sequence[Tuple[str, str, float]]) -> Dataset:
    """Build a clean 3-column HF Dataset so loss functions never see extra columns."""
    return Dataset.from_dict(
        {
            "sentence_1": [str(s1) for s1, _, _ in pairs],
            "sentence_2": [str(s2) for _, s2, _ in pairs],
            "label": [float(lbl) for _, _, lbl in pairs],
        }
    )


def train_cross_encoder_model(
    pairs: Sequence[Tuple[str, str, float]],
    output_dir: str = "./grant_cross_encoder_finetuned",
    base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    batch_size: int = 8,
    epochs: int = 3,
    warmup_steps: int = 10,
    test_size: float = 0.2,
    seed: int = 42,
    max_length: int = 512,
    learning_rate: float = 2e-5,
) -> str:
    """Fine-tune a CrossEncoder on (sentence_1, sentence_2, label) pairs and return saved path."""
    if not pairs:
        raise ValueError("Cannot train CrossEncoder with an empty pairs list.")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pair_list = list(pairs)
    if 0.0 < test_size < 1.0 and len(pair_list) >= 5:
        binary_strata = [1 if float(p[2]) >= 0.5 else 0 for p in pair_list]
        stratify = binary_strata if len(set(binary_strata)) > 1 else None
        train_pairs, val_pairs = train_test_split(
            pair_list,
            test_size=test_size,
            random_state=seed,
            stratify=stratify,
        )
    else:
        train_pairs, val_pairs = pair_list, []

    model = CrossEncoder(base_model, num_labels=1, max_length=max_length)
    train_dataset = _pairs_to_dataset(train_pairs)
    eval_dataset = _pairs_to_dataset(val_pairs) if val_pairs else None
    loss = BinaryCrossEntropyLoss(model=model)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    args = CrossEncoderTrainingArguments(
        output_dir=str(out_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        seed=seed,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="no",
        logging_strategy="epoch",
        report_to="none",
    )

    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=loss,
    )
    trainer.train()
    model.save(str(out_path))
    return str(out_path)
    
def apply_eligibility_gate(
    df: pd.DataFrame,
    allow_nonprofit_only: bool = False,
    allow_closed: bool = False,
) -> pd.DataFrame:
    """Flag and downgrade grants with hard status, round, or nonprofit-only disqualifiers."""
    out = df.copy()
    status_col = (
        out.get("status", pd.Series("", index=out.index))
        .fillna("")
        .astype(str)
        .str.lower()
    )
    disq_col = (
        out.get("disqualifier", pd.Series("", index=out.index))
        .fillna("")
        .astype(str)
        .str.lower()
    )
    req_col = (
        out.get("requirements", pd.Series("", index=out.index))
        .fillna("")
        .astype(str)
        .str.lower()
    )
    combined = status_col + " " + disq_col + " " + req_col

    blocked = pd.Series(False, index=out.index)
    if not allow_closed:
        blocked |= status_col.str.contains(
            r"\b(?:closed|expired|inactive|excluded|watchlist only|no active .* round|no current open call)\b",
            regex=True,
        )
    if not allow_nonprofit_only:
        blocked |= combined.str.contains(
            r"\b(?:501\(c\)\(3\)|nonprofit[- ]only|for-profit structure is disqualifying|cannot directly apply if for-profit|only for .* nonprofit)\b",
            regex=True,
        )

    out["eligibility_blocked"] = blocked
    out.loc[blocked, "predicted_fit_id"] = 0
    out.loc[blocked, "predicted_fit"] = "Poor"
    out.loc[blocked, "utility"] = "Not Useful"
    if "y_pred_useful" in out.columns:
        out.loc[blocked, "y_pred_useful"] = 0
    return out

class GrantCrossEncoder:
    """Wrapper around sentence-transformers CrossEncoder for grant reranking."""

    def __init__(
        self,
        model_name_or_path: str = "./grant_cross_encoder_finetuned",
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.model = CrossEncoder(
            model_name_or_path,
            max_length=max_length,
            device=device,
        )

    def predict_scores(
        self,
        profile_text: str,
        grant_texts: Sequence[str],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Score (profile_text, grant_text) pairs in [0, 1]."""
        if not grant_texts:
            return np.array([], dtype=float)
        pairs = [(profile_text, text) for text in grant_texts]
        scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        scores = np.asarray(scores, dtype=float)
        if scores.min() < 0.0 or scores.max() > 1.0:
            scores = 1.0 / (1.0 + np.exp(-scores))
        return np.clip(scores, 0.0, 1.0)

    def rerank(
        self,
        df: pd.DataFrame,
        profile_text: str,
        bins: Sequence[float] = DEFAULT_BINS,
        useful_threshold: float | None = None,
        gate_closed: bool = False,
        batch_size: int = 16,
    ) -> pd.DataFrame:
        """Score, assign ordinal fit tiers, and sort a grant DataFrame by relevance."""
        out = df.copy()
        active_bins = (
            make_bins_with_useful_threshold(useful_threshold, bins)
            if useful_threshold is not None
            else tuple(bins)
        )

        texts = [format_grant_for_cross_encoder(row) for _, row in out.iterrows()]
        scores = self.predict_scores(profile_text, texts, batch_size=batch_size)
        out["cross_encoder_score"] = scores

        fit_ids = [score_to_fit_id(s, active_bins) for s in scores]

        if gate_closed and "status" in out.columns:
            closed_mask = (
                out["status"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.lower()
                .isin({"closed", "expired", "inactive"})
            )
            fit_ids = [0 if is_closed else fid for fid, is_closed in zip(fit_ids, closed_mask)]

        out["predicted_fit_id"] = fit_ids
        out["predicted_fit"] = [fit_id_to_label(fid) for fid in fit_ids]
        out["utility"] = [fit_id_to_utility(fid) for fid in fit_ids]

        out = out.sort_values(
            by=["cross_encoder_score"],
            ascending=False,
            kind="mergesort",
        ).reset_index(drop=True)
        out.insert(0, "rerank_rank", np.arange(1, len(out) + 1))
        return out
