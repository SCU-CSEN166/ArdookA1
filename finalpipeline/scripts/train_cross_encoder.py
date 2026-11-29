import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from grant_pipeline.cross_encoder import train_cross_encoder_model
from grant_pipeline.io import load_training_pairs


def resolve_training_file(data_file: str, fallback_file: str) -> str:
    if data_file and os.path.exists(data_file):
        return data_file
    if fallback_file and os.path.exists(fallback_file):
        return fallback_file
    raise FileNotFoundError(
        f"Neither primary training file '{data_file}' nor fallback file '{fallback_file}' was found."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune CrossEncoder on grant recommendation pairs.")
    parser.add_argument(
        "--data-file",
        default="cross_encoder_training_ready.xlsx",
        help="Path to primary training Excel file.",
    )
    parser.add_argument(
        "--fallback-file",
        default="synthetic_grant_recommendations_balanced_120.xlsx",
        help="Fallback training Excel file if --data-file does not exist.",
    )
    parser.add_argument(
        "--sheet-name",
        default=None,
        help="Optional worksheet name in the training Excel file.",
    )
    parser.add_argument(
        "--base-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        help="Base CrossEncoder model name or local path.",
    )
    parser.add_argument(
        "--output-dir",
        default="./grant_cross_encoder_finetuned",
        help="Directory to save the fine-tuned CrossEncoder.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--warmup-steps", type=int, default=10, help="Linear warmup steps.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/validation split.")
    args = parser.parse_args()

    training_path = resolve_training_file(args.data_file, args.fallback_file)
    print(f"Loading training pairs from: {training_path}")

    pairs = load_training_pairs(training_path, sheet_name=args.sheet_name)
    pair_tuples = [(p.sentence_1, p.sentence_2, p.label) for p in pairs]

    saved_dir = train_cross_encoder_model(
        pairs=pair_tuples,
        output_dir=args.output_dir,
        base_model=args.base_model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        test_size=args.test_size,
        seed=args.seed,
    )

    print(f"Successfully fine-tuned and saved CrossEncoder to: {saved_dir}")


if __name__ == "__main__":
    main()