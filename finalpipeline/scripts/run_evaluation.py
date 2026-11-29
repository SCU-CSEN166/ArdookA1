import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from grant_pipeline.evaluate import evaluate_grants_df, has_ground_truth_column
from grant_pipeline.io import export_dataframe, load_grants_df


DEFAULT_PROFILE = (
    "We are a women-led NGO in Armenia focused on gender equality, "
    "women's rights, women's empowerment, and supporting women and "
    "girls through social, educational, and community-based initiatives."
)


def resolve_test_file(explicit_path: str | None) -> str:
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f"Evaluation dataset not found: {explicit_path}")
        return explicit_path

    candidates = [
        "Ardook_hidden_test_grants.xlsx",
        "ardook_hidden_test_labels.xlsx",
        "synthetic_grant_recommendations_balanced_120.xlsx",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find any evaluation dataset among: {candidates}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned CrossEncoder on a grant dataset.")
    parser.add_argument("--test-file", default=None, help="Path to evaluation Excel dataset.")
    parser.add_argument("--sheet-name", default=None, help="Optional worksheet name.")
    parser.add_argument("--model-path", default="./grant_cross_encoder_finetuned", help="Trained CrossEncoder path.")
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="Organization profile used for scoring.")
    parser.add_argument(
        "--predictions-out",
        default="grant_predictions_detailed.xlsx",
        help="Output path for detailed predictions.",
    )
    parser.add_argument(
        "--metrics-out",
        default="evaluation_metrics_summary.csv",
        help="Output path for evaluation metrics summary.",
    )
    args = parser.parse_args()

    test_path = resolve_test_file(args.test_file)
    df = load_grants_df(test_path, sheet_name=args.sheet_name, drop_empty_core=False)

    scored_df, metrics_df = evaluate_grants_df(
        df=df,
        org_profile=args.profile,
        model_path=args.model_path,
    )

    export_dataframe(scored_df, args.predictions_out, sheet_name="Predictions")
    export_dataframe(metrics_df, args.metrics_out)

    print(f"Saved detailed predictions to: {args.predictions_out}")
    print(f"Saved evaluation metrics to: {args.metrics_out}")
    if not has_ground_truth_column(df):
        print("Note: No ground-truth fit/label column found; only summary counts were exported.")


if __name__ == "__main__":
    main()