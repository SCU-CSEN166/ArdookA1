"""CLI script to evaluate a Cross-Encoder model on a test grant spreadsheet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Ensure src/ is importable whether invoked from repo root or finalpipeline/
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from grantpipeline.cross_encoder import (  # noqa: E402
    DEFAULT_BINS,
    GrantCrossEncoder,
    find_optimal_useful_threshold,
)
from grantpipeline.io import load_grants_df, save_dataframe  # noqa: E402

PROFILES = {
    "ardook": (
        "Ardook is a women-led social enterprise and for-profit impact venture based in "
        "Yerevan, Armenia and expanding to Georgia. We provide equipment, training, and "
        "courier logistics so mothers of children with disabilities and single mothers can "
        "earn stable income from home providing professional laundry services to households "
        "and B2B clients, advancing UN SDGs 8 and 10 and sustainable packaging."
    ),
    "ardook_data": (
        "Ardook Data is a U.S.-based, woman-founded, early-stage for-profit technology "
        "startup (pre-revenue, under $75K annual revenue, active website, validated offering) "
        "providing real-world household video and sensor data for robotics and physical AI R&D, "
        "recorded by home-based operators from marginalized communities. Seeking equity-free "
        "startup grants, women-founder pitch competitions, AI-for-good prizes, and cloud/GPU "
        "credits (AWS Activate, NVIDIA Inception)."
    ),
}
PROFILES["combined"] = (
    "COMBINED ORGANIZATION PROFILE:\n"
    f"1) U.S. Tech Startup Branch — {PROFILES['ardook_data']}\n"
    f"2) Armenia/Georgia Social Enterprise Branch — {PROFILES['ardook']}"
)

GROUND_TRUTH_CANDIDATES = [
    "label",
    "ground_truth",
    "true_fit",
    "fit",
    "score",
    "useful",
]

POSITIVE_STRINGS = {
    "1",
    "true",
    "yes",
    "good",
    "useful",
    "strong",
    "excellent",
    "high",
}


def resolve_profile(profile_arg: str | None) -> str:
    """Resolve a named profile ('combined', 'ardook', 'ardook_data') or custom string."""
    if not profile_arg:
        return PROFILES["combined"]
    key = profile_arg.strip().lower()
    return PROFILES.get(key, profile_arg)


def _binarize_labels(series: pd.Series) -> pd.Series:
    """Convert ground-truth labels (Good/Bad, Strong/Excellent/Poor, 0/1, etc.) to binary."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        max_val = numeric.max()
        if max_val > 1:
            return (numeric >= 2).astype(int)
        return (numeric > 0).astype(int)

    cleaned = series.fillna("").astype(str).str.strip().str.lower()
    return cleaned.isin(POSITIVE_STRINGS).astype(int)


def _blocked_series(df: pd.DataFrame) -> pd.Series:
    """Return a boolean mask of rows blocked by deterministic eligibility gating."""
    if "eligibility_blocked" in df.columns:
        return df["eligibility_blocked"].fillna(False).astype(bool)
    return pd.Series(False, index=df.index, dtype=bool)


def attach_ground_truth(
    preds_df: pd.DataFrame,
    labels_path: str | Path | None = None,
    labels_sheet: str | int = 0,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Attach binary ground-truth labels either from a separate file or an existing column."""
    df = preds_df.copy()

    if labels_path:
        lpath = Path(labels_path)
        if not lpath.exists():
            raise FileNotFoundError(f"Labels file not found: {lpath}")
        if lpath.suffix.lower() == ".csv":
            labels_df = pd.read_csv(lpath)
        else:
            xls = pd.ExcelFile(lpath)
            target_sheet = (
                labels_sheet
                if isinstance(labels_sheet, str) and labels_sheet in xls.sheet_names
                else xls.sheet_names[0]
            )
            labels_df = pd.read_excel(xls, sheet_name=target_sheet)

        labels_df.columns = [str(c).strip() for c in labels_df.columns]
        id_col_left = next(
            (c for c in df.columns if str(c).strip().lower() in {"grant_id", "grant id", "id"}),
            None,
        )
        id_col_right = next(
            (c for c in labels_df.columns if str(c).strip().lower() in {"grant_id", "grant id", "id"}),
            None,
        )
        label_col = next(
            (
                c
                for c in labels_df.columns
                if str(c).strip().lower() in {"label", "ground_truth", "target", "y_true"}
            ),
            None,
        )
        if label_col is None:
            raise ValueError(
                f"Could not find label column in {lpath}; columns: {list(labels_df.columns)}"
            )

        if id_col_left and id_col_right:
            df["_merge_id"] = pd.to_numeric(df[id_col_left], errors="coerce")
            labels_df["_merge_id"] = pd.to_numeric(labels_df[id_col_right], errors="coerce")
            merged = df.merge(
                labels_df[["_merge_id", label_col]].drop_duplicates(subset=["_merge_id"]),
                on="_merge_id",
                how="left",
            ).drop(columns=["_merge_id"])
            df = merged
        elif len(labels_df) == len(df):
            df[label_col] = labels_df[label_col].values

        y_true = _binarize_labels(df[label_col])
        df["y_true"] = y_true
        return df, y_true

    lower_to_orig = {str(c).strip().lower(): c for c in df.columns}
    for cand in GROUND_TRUTH_CANDIDATES:
        if cand in lower_to_orig:
            orig_col = lower_to_orig[cand]
            y_true = _binarize_labels(df[orig_col])
            df["y_true"] = y_true
            return df, y_true

    return df, None


def compute_metrics_table(
    preds_df: pd.DataFrame,
    y_true: pd.Series | None = None,
    tune_threshold: bool = False,
) -> tuple[pd.DataFrame, float | None]:
    """Build summary metrics DataFrame (with or without ground-truth classification metrics)."""
    blocked = _blocked_series(preds_df)
    useful_count = int(((preds_df["utility"] == "Useful") & (~blocked)).sum())
    not_useful_count = int(len(preds_df) - useful_count)

    rows: list[dict[str, object]] = [
        {
            "Category": "Summary Counts",
            "Metric": "Total Grants Evaluated",
            "Value": int(len(preds_df)),
        },
        {
            "Category": "Summary Counts",
            "Metric": "Likely Useful (Strong/Excellent)",
            "Value": useful_count,
        },
        {
            "Category": "Summary Counts",
            "Metric": "Likely Not Useful (Poor/Moderate)",
            "Value": not_useful_count,
        },
        {
            "Category": "Summary Counts",
            "Metric": "Blocked by Eligibility Gate",
            "Value": int(blocked.sum()),
        },
    ]

    tuned_thresh: float | None = None
    if y_true is not None and len(y_true) > 0:
        valid_mask = y_true.notna()
        y_t = y_true[valid_mask].astype(int).to_numpy()
        scores = preds_df.loc[valid_mask, "cross_encoder_score"].astype(float).to_numpy()
        blocked_valid = blocked.loc[valid_mask].to_numpy()

        if tune_threshold and len(np.unique(y_t)) > 1:
            tuned_thresh = find_optimal_useful_threshold(y_t, scores)
            y_p = ((scores >= tuned_thresh) & (~blocked_valid)).astype(int)
            rows.append(
                {
                    "Category": "Calibration",
                    "Metric": "Tuned Useful Threshold",
                    "Value": round(float(tuned_thresh), 6),
                }
            )
        else:
            y_p = (
                (preds_df.loc[valid_mask, "utility"] == "Useful") & (~blocked_valid)
            ).astype(int).to_numpy()

        acc = accuracy_score(y_t, y_p)
        prec = precision_score(y_t, y_p, zero_division=0)
        rec = recall_score(y_t, y_p, zero_division=0)
        f1 = f1_score(y_t, y_p, zero_division=0)
        bal_acc = balanced_accuracy_score(y_t, y_p)
        kappa = cohen_kappa_score(y_t, y_p) if len(np.unique(y_t)) > 1 else 0.0
        roc = roc_auc_score(y_t, scores) if len(np.unique(y_t)) > 1 else float("nan")
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()

        classification_rows: Iterable[tuple[str, float | int]] = [
            ("Accuracy", round(float(acc), 4)),
            ("Precision", round(float(prec), 4)),
            ("Recall", round(float(rec), 4)),
            ("F1 Score", round(float(f1), 4)),
            ("Balanced Accuracy", round(float(bal_acc), 4)),
            ("Cohen Kappa", round(float(kappa), 4)),
            ("ROC AUC", round(float(roc), 4) if pd.notna(roc) else "N/A"),
            ("True Positives (TP)", int(tp)),
            ("False Positives (FP)", int(fp)),
            ("True Negatives (TN)", int(tn)),
            ("False Negatives (FN)", int(fn)),
        ]
        for metric_name, val in classification_rows:
            rows.append({"Category": "Classification Metrics", "Metric": metric_name, "Value": val})

    return pd.DataFrame(rows), tuned_thresh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Cross-Encoder on grants.")
    parser.add_argument("--test-file", required=True, help="Path to test grants (.xlsx or .csv)")
    parser.add_argument("--sheet-name", default="Grant Tracker", help="Excel sheet name or index")
    parser.add_argument("--labels-file", default=None, help="Optional ground-truth labels file")
    parser.add_argument("--labels-sheet", default=0, help="Optional labels sheet name or index")
    parser.add_argument(
        "--model-path",
        default="./grant_cross_encoder_finetuned",
        help="Path or HuggingFace ID of Cross-Encoder model",
    )
    parser.add_argument(
        "--profile",
        default="combined",
        help="Profile key ('combined', 'ardook', 'ardook_data') or custom profile text",
    )
    parser.add_argument(
        "--useful-threshold",
        type=float,
        default=DEFAULT_BINS[1],
        help="Cross-Encoder score threshold for Useful (Strong/Excellent)",
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Automatically tune Useful threshold to maximize F1 when ground truth is present",
    )
    parser.add_argument(
        "--gate-closed",
        action="store_true",
        help="Override grants marked Closed/Expired/Inactive to Poor",
    )
    parser.add_argument(
        "--no-strict-eligibility",
        action="store_true",
        help="Disable deterministic closed-round and nonprofit-only eligibility filtering",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--max-length", type=int, default=512, help="Max token length")
    parser.add_argument(
        "--predictions-out",
        default="hidden_test_predictions.xlsx",
        help="Output path for row-level predictions (.xlsx or .csv)",
    )
    parser.add_argument(
        "--metrics-out",
        default="hidden_test_metrics.csv",
        help="Output path for summary metrics (.csv or .xlsx)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grants_df = load_grants_df(args.test_file, sheet_name=args.sheet_name)
    profile_text = resolve_profile(args.profile)

    model = GrantCrossEncoder(
        model_name_or_path=args.model_path,
        max_length=args.max_length,
    )
    preds_df = model.rerank(
        grants_df,
        profile_text=profile_text,
        bins=DEFAULT_BINS,
        useful_threshold=args.useful_threshold,
        gate_closed=args.gate_closed,
        strict_eligibility=not args.no_strict_eligibility,
        batch_size=args.batch_size,
    )

    preds_df, y_true = attach_ground_truth(
        preds_df,
        labels_path=args.labels_file,
        labels_sheet=args.labels_sheet,
    )
    metrics_df, tuned_thresh = compute_metrics_table(
        preds_df,
        y_true=y_true,
        tune_threshold=args.tune_threshold,
    )

    blocked_mask = _blocked_series(preds_df)
    if tuned_thresh is not None:
        preds_df["y_pred_useful"] = (
            (preds_df["cross_encoder_score"] >= tuned_thresh) & (~blocked_mask)
        ).astype(int)
    else:
        preds_df["y_pred_useful"] = (
            (preds_df["utility"] == "Useful") & (~blocked_mask)
        ).astype(int)

    pred_path = save_dataframe(preds_df, args.predictions_out, sheet_name="Predictions")
    metrics_path = save_dataframe(metrics_df, args.metrics_out, sheet_name="Metrics")

    print(f"Saved predictions to: {pred_path}")
    print(f"Saved metrics to:     {metrics_path}")
    print("\n" + metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
