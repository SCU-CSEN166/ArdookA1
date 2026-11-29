from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from .cross_encoder import score_grants_with_cross_encoder


FIT_MAPPING: Dict[str, int] = {
    "poor": 0,
    "moderate": 1,
    "strong": 2,
    "excellent": 3,
}


def has_ground_truth_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if str(col).strip().lower() in {"fit", "label", "score"}:
            return str(col)
    return None


def compute_evaluation_metrics(
    df: pd.DataFrame,
    preds: np.ndarray,
    pred_labels: np.ndarray,
    ground_truth_col: Optional[str] = None,
) -> pd.DataFrame:
    useful_count = int((pred_labels >= 2).sum())
    not_useful_count = int((pred_labels < 2).sum())

    rows: List[Dict[str, object]] = [
        {"Category": "Summary Counts", "Metric": "Total Grants Evaluated", "Value": len(df)},
        {"Category": "Summary Counts", "Metric": "Likely Useful (Strong/Excellent)", "Value": useful_count},
        {"Category": "Summary Counts", "Metric": "Likely Not Useful (Poor/Moderate)", "Value": not_useful_count},
    ]

    if not ground_truth_col or ground_truth_col not in df.columns:
        return pd.DataFrame(rows)

    true_labels = (
        df[ground_truth_col]
        .astype(str)
        .map(lambda x: FIT_MAPPING.get(x.strip().lower(), 1))
        .values
    )

    acc = accuracy_score(true_labels, pred_labels)
    balanced_acc = balanced_accuracy_score(true_labels, pred_labels)
    precision_macro = precision_score(true_labels, pred_labels, average="macro", zero_division=0)
    recall_macro = recall_score(true_labels, pred_labels, average="macro", zero_division=0)
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    qwk = cohen_kappa_score(true_labels, pred_labels, weights="quadratic")

    sigmoid_preds = 1.0 / (1.0 + np.exp(-preds))

    try:
        y_bin = label_binarize(true_labels, classes=[0, 1, 2, 3])
        y_score = np.vstack(
            [1.0 - sigmoid_preds, sigmoid_preds * 0.33, sigmoid_preds * 0.66, sigmoid_preds]
        ).T
        roc_auc_multi = roc_auc_score(y_bin, y_score, multi_class="ovr", average="macro")
    except Exception:
        roc_auc_multi = 0.0

    bin_true = (true_labels >= 2).astype(int)
    bin_pred = (pred_labels >= 2).astype(int)

    bin_acc = accuracy_score(bin_true, bin_pred)
    bin_balanced_acc = balanced_accuracy_score(bin_true, bin_pred)
    bin_prec = precision_score(bin_true, bin_pred, zero_division=0)
    bin_rec = recall_score(bin_true, bin_pred, zero_division=0)
    bin_f1 = f1_score(bin_true, bin_pred, zero_division=0)

    try:
        bin_roc_auc = roc_auc_score(bin_true, sigmoid_preds)
    except Exception:
        bin_roc_auc = 0.0

    actual_poor = true_labels == 0
    false_positives_poor = int(np.sum((pred_labels >= 2) & actual_poor))
    fpr_poor = (
        float(false_positives_poor) / float(np.sum(actual_poor))
        if np.sum(actual_poor) > 0
        else 0.0
    )

    rows.extend(
        [
            {"Category": "Ordinal / Multi-Class", "Metric": "Accuracy", "Value": round(float(acc), 4)},
            {"Category": "Ordinal / Multi-Class", "Metric": "Balanced Accuracy", "Value": round(float(balanced_acc), 4)},
            {"Category": "Ordinal / Multi-Class", "Metric": "Macro Precision", "Value": round(float(precision_macro), 4)},
            {"Category": "Ordinal / Multi-Class", "Metric": "Macro Recall", "Value": round(float(recall_macro), 4)},
            {"Category": "Ordinal / Multi-Class", "Metric": "Macro-F1 Score", "Value": round(float(macro_f1), 4)},
            {"Category": "Ordinal / Multi-Class", "Metric": "Quadratic Weighted Kappa (QWK)", "Value": round(float(qwk), 4)},
            {"Category": "Ordinal / Multi-Class", "Metric": "Macro ROC-AUC (OvR)", "Value": round(float(roc_auc_multi), 4)},
            {"Category": "Binary Classification", "Metric": "Binary Accuracy", "Value": round(float(bin_acc), 4)},
            {"Category": "Binary Classification", "Metric": "Binary Balanced Accuracy", "Value": round(float(bin_balanced_acc), 4)},
            {"Category": "Binary Classification", "Metric": "Binary Precision", "Value": round(float(bin_prec), 4)},
            {"Category": "Binary Classification", "Metric": "Binary Recall", "Value": round(float(bin_rec), 4)},
            {"Category": "Binary Classification", "Metric": "Binary F1-Score", "Value": round(float(bin_f1), 4)},
            {"Category": "Binary Classification", "Metric": "Binary ROC-AUC", "Value": round(float(bin_roc_auc), 4)},
            {"Category": "Business Constraint", "Metric": "False Positive Rate (Poor Fit)", "Value": round(fpr_poor, 4)},
        ]
    )
    return pd.DataFrame(rows)


def evaluate_grants_df(
    df: pd.DataFrame,
    org_profile: str,
    model_path: str = "./grant_cross_encoder_finetuned",
    text_col: str = "grant_text",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    scored = score_grants_with_cross_encoder(
        df=df,
        org_profile=org_profile,
        model_path=model_path,
        text_col=text_col,
    )
    preds = scored["cross_encoder_score"].to_numpy(dtype=float)
    pred_labels = scored["predicted_fit_id"].to_numpy(dtype=int)
    gt_col = has_ground_truth_column(df)
    metrics_df = compute_evaluation_metrics(
        df=scored,
        preds=preds,
        pred_labels=pred_labels,
        ground_truth_col=gt_col,
    )
    return scored, metrics_df
```[cite: 2, 3]

---

### Final Wiring Step

All core library modules are now written (`schemas.py`, `io.py`, `translate.py`, `retriever.py`, `cross_encoder.py`, and `evaluate.py`)[cite: 1, 2, 3]. Next is wiring them together with `orchestrate.py` and the CLI scripts (`run_ranking.py` and `run_evaluation.py`) so you can run the combined pipeline from the command line or notebook.

Would you like to write `orchestrate.py` and the CLI scripts next?