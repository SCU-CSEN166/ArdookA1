import gc
from dataclasses import dataclass
from typing import List, Optional, Sequence
import pandas as pd
import torch

from .cross_encoder import score_grants_with_cross_encoder
from .io import export_dataframe, load_grants_df
from .retriever import (
    DEFAULT_SEARCH_QUERIES,
    attach_eligibility_and_keywords,
    score_with_bge_m3,
    score_with_minilm,
)
from .translate import NLLBTranslator, translate_grant_dataframe


@dataclass
class CombinedPipelineConfig:
    org_profile: str
    input_path: str
    output_path: str
    sheet_name: Optional[str] = None
    translate_non_english: bool = False
    translation_cache_path: str = ".cache/translations.json"
    retriever_mode: str = "minilm"  # "minilm", "bge_m3", or "none"
    retriever_model: Optional[str] = None
    queries: Optional[Sequence[str]] = None
    only_potentially_applicable: bool = False
    match_threshold: float = 0.45
    top_k_rerank: Optional[int] = None
    cross_encoder_path: Optional[str] = "./grant_cross_encoder_finetuned"
    release_memory_between_stages: bool = True


def _free_torch_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_combined_pipeline(cfg: CombinedPipelineConfig) -> pd.DataFrame:
    if not cfg.org_profile or not cfg.org_profile.strip():
        raise ValueError("org_profile must be a non-empty string.")

    df = load_grants_df(cfg.input_path, sheet_name=cfg.sheet_name)
    if df.empty:
        export_dataframe(df, cfg.output_path, sheet_name="Ranked Grants")
        return df

    if cfg.translate_non_english:
        translator = NLLBTranslator(cache_path=cfg.translation_cache_path)
        df = translate_grant_dataframe(
            df,
            columns=["program", "requirements"],
            translator=translator,
        )
        if cfg.release_memory_between_stages:
            translator._model = None
            translator._tokenizer = None
            _free_torch_memory()

    mode = cfg.retriever_mode.strip().lower()
    if mode == "minilm":
        model_name = cfg.retriever_model or "sentence-transformers/all-MiniLM-L6-v2"
        df = score_with_minilm(
            df=df,
            org_profile=cfg.org_profile,
            queries=cfg.queries or DEFAULT_SEARCH_QUERIES,
            model_name=model_name,
            match_threshold=cfg.match_threshold,
            only_potentially_applicable=cfg.only_potentially_applicable,
        )
    elif mode == "bge_m3":
        model_name = cfg.retriever_model or "BAAI/bge-m3"
        df = score_with_bge_m3(
            df=df,
            org_profile=cfg.org_profile,
            model_name=model_name,
        )
        if cfg.only_potentially_applicable and "application_status" in df.columns:
            df = df[df["application_status"] == "Potentially Applicable"].reset_index(drop=True)
    elif mode == "none":
        df = attach_eligibility_and_keywords(df)
        if cfg.only_potentially_applicable and "application_status" in df.columns:
            df = df[df["application_status"] == "Potentially Applicable"].reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported retriever_mode '{cfg.retriever_mode}'. Choose 'minilm', 'bge_m3', or 'none'.")

    if cfg.release_memory_between_stages:
        _free_torch_memory()

    if cfg.top_k_rerank is not None and cfg.top_k_rerank > 0:
        candidates = df.head(cfg.top_k_rerank).copy()
    else:
        candidates = df.copy()

    if cfg.cross_encoder_path:
        candidates = score_grants_with_cross_encoder(
            df=candidates,
            org_profile=cfg.org_profile,
            model_path=cfg.cross_encoder_path,
        )

    export_dataframe(candidates, cfg.output_path, sheet_name="Ranked Grants")
    return candidates