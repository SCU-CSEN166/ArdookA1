from typing import List, Optional, Sequence
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_SEARCH_QUERIES: List[str] = [
    "Grants for female founders and female entrepreneurs",
    "Funding for women-owned businesses",
    "Grants for women-led startups",
    "Funding for women in technology and AI",
    "Grants for small business owners",
    "Funding for small and independently owned businesses",
    "Grants for female-owned technology companies",
    "Funding for mothers who own businesses",
    "Grants supporting women entrepreneurs and business development",
]

DEFAULT_KEYWORDS: List[str] = [
    "female",
    "women",
    "woman",
    "women-owned",
    "woman-owned",
    "women-led",
    "female founder",
    "female-owned",
    "small business",
    "small-business",
    "small business owner",
    "entrepreneur",
    "mother",
]


def classify_application_status(row: pd.Series) -> str:
    """Classify grant rows into Closed, Watchlist, Review - Not Confirmed Grant, or Potentially Applicable."""
    status = str(row.get("status") or "").lower()
    grant_type = str(row.get("grant_type") or "").lower()

    if "closed" in status:
        return "Closed"

    if any(word in grant_type for word in ["accelerator", "pitch platform", "competition", "challenge"]):
        if "grant" not in grant_type and "funding" not in grant_type:
            return "Review - Not Confirmed Grant"

    if any(word in status for word in ["watchlist", "monitor", "not verified", "coming soon"]):
        return "Watchlist"

    return "Potentially Applicable"


def attach_eligibility_and_keywords(
    df: pd.DataFrame,
    keywords: Sequence[str] = DEFAULT_KEYWORDS,
    text_col: str = "grant_text",
) -> pd.DataFrame:
    """Attach `application_status`, `matched_keywords`, and `keyword_count`."""
    if df.empty:
        return df.copy()

    out = df.copy()
    out["application_status"] = out.apply(classify_application_status, axis=1)

    kw_list = [k.lower() for k in keywords]
    matched_lists: List[str] = []
    counts: List[int] = []

    for val in out.get(text_col, pd.Series([""] * len(out))):
        text_lower = str(val or "").lower()
        hits = [kw for kw in kw_list if kw in text_lower]
        matched_lists.append(", ".join(hits))
        counts.append(len(hits))

    out["matched_keywords"] = matched_lists
    out["keyword_count"] = counts
    return out


def score_with_minilm(
    df: pd.DataFrame,
    org_profile: str,
    queries: Optional[Sequence[str]] = None,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    text_col: str = "grant_text",
    match_threshold: float = 0.45,
    only_potentially_applicable: bool = False,
) -> pd.DataFrame:
    """
    Score grants using normalized embeddings + cosine similarity across queries
    (with optional profile text prepended) and rank by `relevance_score`.
    """
    if df.empty:
        return df.copy()

    from sentence_transformers import SentenceTransformer

    out = attach_eligibility_and_keywords(df, text_col=text_col)
    if only_potentially_applicable:
        out = out[out["application_status"] == "Potentially Applicable"].copy()
        if out.empty:
            return out

    active_queries = list(queries) if queries else list(DEFAULT_SEARCH_QUERIES)
    if org_profile and org_profile.strip():
        active_queries = [f"{org_profile.strip()} — {q}" for q in active_queries]

    model = SentenceTransformer(model_name)
    doc_texts = out[text_col].fillna("").astype(str).tolist()

    grant_emb = model.encode(doc_texts, normalize_embeddings=True)
    query_emb = model.encode(active_queries, normalize_embeddings=True)

    sim_matrix = cosine_similarity(grant_emb, query_emb)
    out["similarity_score"] = sim_matrix.mean(axis=1)
    out["best_match_score"] = sim_matrix.max(axis=1)
    out["relevance_score"] = (
        out["similarity_score"] * 80.0
        + np.minimum(out["keyword_count"], 5) * 4.0
    )
    out["strong_match"] = out["best_match_score"] >= match_threshold

    ranked = out.sort_values(
        by=["relevance_score", "best_match_score"],
        ascending=False,
    ).reset_index(drop=True)
    ranked.insert(0, "retriever_rank", ranked.index + 1)
    return ranked


def score_with_bge_m3(
    df: pd.DataFrame,
    org_profile: str,
    model_name: str = "BAAI/bge-m3",
    text_col: str = "grant_text",
    weights: Sequence[float] = (0.4, 0.2, 0.4),
    max_passage_length: int = 2048,
    use_fp16: bool = True,
) -> pd.DataFrame:
    """Score (org_profile, grant_text) pairs with BGE-M3 dense, sparse, and ColBERT signals."""
    if df.empty:
        return df.copy()

    from FlagEmbedding import BGEM3FlagModel

    out = attach_eligibility_and_keywords(df, text_col=text_col)
    model = BGEM3FlagModel(model_name, use_fp16=use_fp16)

    docs = out[text_col].fillna("").astype(str).tolist()
    pairs = [[org_profile, doc] for doc in docs]

    raw_scores = model.compute_score(
        pairs,
        max_passage_length=max_passage_length,
        weights_of_each_score=list(weights),
    )

    out["score_dense"] = raw_scores["dense"]
    out["score_sparse"] = raw_scores["sparse"]
    out["score_colbert"] = raw_scores["colbert"]
    out["retriever_score"] = raw_scores["colbert+sparse+dense"]

    ranked = out.sort_values(by="retriever_score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "retriever_rank", ranked.index + 1)
    return ranked