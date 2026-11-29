import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from grant_pipeline.orchestrate import CombinedPipelineConfig, run_combined_pipeline


DEFAULT_PROFILE = (
    "We are a women-led NGO in Armenia focused on gender equality, "
    "women's rights, women's empowerment, and supporting women and "
    "girls through social, educational, and community-based initiatives."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run combined grant retrieval, translation, and reranking.")
    parser.add_argument("input_path", help="Path to input grant Excel file (.xlsx or .xlsm).")
    parser.add_argument("--sheet-name", default=None, help="Optional worksheet name.")
    parser.add_argument("--output-path", default="ranked_grants_combined.xlsx", help="Output .xlsx or .csv path.")
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="Target organization profile description.")
    parser.add_argument(
        "--translate",
        action="store_true",
        help="Translate non-English grant names and requirements to English via NLLB-200.",
    )
    parser.add_argument(
        "--cache-path",
        default=".cache/translations.json",
        help="Path to JSON translation cache.",
    )
    parser.add_argument(
        "--retriever-mode",
        choices=["minilm", "bge_m3", "none"],
        default="bge_m3",
        help="First-stage retriever mode.",
    )
    parser.add_argument("--retriever-model", default=None, help="Override retriever Hugging Face model ID.")
    parser.add_argument(
        "--only-applicable",
        action="store_true",
        help="Filter to grants marked Potentially Applicable.",
    )
    parser.add_argument("--threshold", type=float, default=0.45, help="MiniLM strong-match score threshold.")
    parser.add_argument("--top-k-rerank", type=int, default=None, help="Optionally rerank only top K retrieved grants.")
    parser.add_argument(
        "--cross-encoder-path",
        default="./grant_cross_encoder_finetuned",
        help="Path to fine-tuned CrossEncoder directory (use 'none' to skip reranking).",
    )
    args = parser.parse_args()

    ce_path = None if args.cross_encoder_path.strip().lower() == "none" else args.cross_encoder_path

    cfg = CombinedPipelineConfig(
        org_profile=args.profile,
        input_path=args.input_path,
        output_path=args.output_path,
        sheet_name=args.sheet_name,
        translate_non_english=args.translate,
        translation_cache_path=args.cache_path,
        retriever_mode=args.retriever_mode,
        retriever_model=args.retriever_model,
        only_potentially_applicable=args.only_applicable,
        match_threshold=args.threshold,
        top_k_rerank=args.top_k_rerank,
        cross_encoder_path=ce_path,
    )

    result = run_combined_pipeline(cfg)
    print(f"Completed ranking for {len(result)} grants -> {args.output_path}")


if __name__ == "__main__":
    main()