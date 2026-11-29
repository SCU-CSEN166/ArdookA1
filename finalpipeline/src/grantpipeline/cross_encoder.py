import os
from typing import List, Optional, Sequence
import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, InputExample
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader


FIT_LABELS = {0: "Poor", 1: "Moderate", 2: "Strong", 3: "Excellent"}
DEFAULT_BINS = [0.2, 0.5, 0.8]


def train_cross_encoder_model(
    pairs: Sequence[tuple],
    output_dir: str,
    base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    batch_size: int = 8,
    epochs: int = 3,
    warmup_steps: int = 10,
    test_size: float = 0.2,
    seed: int = 42,
) -> str:
    """
    Fine-tune a CrossEncoder on `(sentence_1, sentence_2, label)` tuples and
    verify that model weights and `config.json` are written to `output_dir`.
    """
    abs_output = os.path.abspath(output_dir)
    os.makedirs(abs_output, exist_ok=True)

    examples = [
        InputExample(texts=[str(s1), str(s2)], label=float(label))
        for s1, s2, label in pairs
    ]
    if not examples:
        raise ValueError("Cannot fine-tune CrossEncoder on an empty pair list.")

    train_exs, _ = train_test_split(examples, test_size=test_size, random_state=seed)
    train_dataloader = DataLoader(train_exs, shuffle=True, batch_size=batch_size)

    model = CrossEncoder(base_model, num_labels=1)
    model.fit(
        train_dataloader=train_dataloader,
        epochs=epochs,
        warmup_steps=warmup_steps,
        output_path=abs_output,
    )

    if not os.path.exists(os.path.join(abs_output, "config.json")):
        model.model.save_pretrained(abs_output)
        model.tokenizer.save_pretrained(abs_output)

    if not os.path.exists(os.path.join(abs_output, "config.json")):
        raise RuntimeError(f"Failed to write CrossEncoder artifacts to {abs_output}")

    return abs_output


def load_cross_encoder(model_path: str, local_files_only: bool = True) -> CrossEncoder:
    abs_path = os.path.abspath(model_path)
    if not os.path.exists(abs_path) or not os.path.exists(os.path.join(abs_path, "config.json")):
        raise FileNotFoundError(
            f"CrossEncoder model directory or config.json not found at: {abs_path}"
        )
    return CrossEncoder(abs_path, local_files_only=local_files_only)


def score_grants_with_cross_encoder(
    df: pd.DataFrame,
    org_profile: str,
    model_path: str = "./grant_cross_encoder_finetuned",
    text_col: str = "grant_text",
    bins: Optional[List[float]] = None,
    local_files_only: bool = True,
) -> pd.DataFrame:
    """
    Score `(org_profile, grant_text)` pairs using a trained CrossEncoder and attach
    `cross_encoder_score`, `predicted_fit_id`, `predicted_fit`, `utility`, and `rerank_rank`.
    """
    if df.empty:
        return df.copy()

    model = load_cross_encoder(model_path=model_path, local_files_only=local_files_only)
    grant_texts = df[text_col].fillna("").astype(str).tolist()
    pairs = [[org_profile, g_text] for g_text in grant_texts]

    preds = np.asarray(model.predict(pairs), dtype=float)
    active_bins = bins if bins is not None else DEFAULT_BINS
    pred_labels = np.digitize(preds, bins=active_bins)

    out = df.copy()
    out["cross_encoder_score"] = preds
    out["predicted_fit_id"] = pred_labels
    out["predicted_fit"] = [FIT_LABELS.get(int(val), "Moderate") for val in pred_labels]
    out["utility"] = ["Useful" if int(val) >= 2 else "Not Useful" for val in pred_labels]

    ranked = out.sort_values(by="cross_encoder_score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rerank_rank", ranked.index + 1)
    return ranked