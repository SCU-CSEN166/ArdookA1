import json
import os
import time
from typing import Dict, Iterable, Optional, Tuple
import pandas as pd
import torch
from langdetect import detect
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


LANGUAGE_CODES: Dict[str, str] = {
    "Armenian": "hye_Armn",
    "Georgian": "kat_Geor",
    "English": "eng_Latn",
    "Russian": "rus_Cyrl",
    "French": "fra_Latn",
    "Spanish": "spa_Latn",
    "German": "deu_Latn",
}

LANGDETECT_MAP: Dict[str, str] = {
    "en": "English",
    "ru": "Russian",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
}


def detect_source_language(text: str) -> str:
    """Detect Armenian/Georgian via Unicode blocks first, then fall back to langdetect."""
    armenian_count = sum(0x0530 <= ord(ch) <= 0x058F for ch in text)
    georgian_count = sum(
        (0x10A0 <= ord(ch) <= 0x10FF) or (0x2D00 <= ord(ch) <= 0x2D2F)
        for ch in text
    )

    if armenian_count > georgian_count and armenian_count > 0:
        return "Armenian"
    if georgian_count > armenian_count and georgian_count > 0:
        return "Georgian"

    try:
        detected = detect(text)
    except Exception:
        return "Unknown"

    return LANGDETECT_MAP.get(detected, "Unknown")


class NLLBTranslator:
    """Lazy-loaded NLLB-200 translator with optional disk cache."""

    def __init__(
        self,
        model_name: str = "facebook/nllb-200-distilled-600M",
        cache_path: Optional[str] = ".cache/translations.json",
        device: Optional[str] = None,
        max_chunk_tokens: int = 400,
        num_beams: int = 4,
    ) -> None:
        self.model_name = model_name
        self.cache_path = cache_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_chunk_tokens = max_chunk_tokens
        self.num_beams = num_beams

        self._tokenizer = None
        self._model = None
        self._cache: Dict[str, str] = self._load_cache()

    def _load_cache(self) -> Dict[str, str]:
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
            except Exception:
                pass
        return {}

    def save_cache(self) -> None:
        if not self.cache_path:
            return
        parent = os.path.dirname(os.path.abspath(self.cache_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self._cache, f, ensure_ascii=False, indent=2)

    def _ensure_model_loaded(self) -> Tuple[AutoTokenizer, AutoModelForSeq2SeqLM]:
        if self._tokenizer is None or self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            self._model.eval()
        return self._tokenizer, self._model

    def translate_text(self, text: object) -> str:
        if text is None or pd.isna(text):
            return ""
        cleaned = str(text).strip()
        if not cleaned or cleaned.lower() == "nan":
            return ""

        cache_key = f"{self.model_name}::{cleaned}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            source_lang = detect_source_language(cleaned)
            if source_lang == "English":
                self._cache[cache_key] = cleaned
                return cleaned
            if source_lang == "Unknown":
                self._cache[cache_key] = cleaned
                return cleaned

            tokenizer, model = self._ensure_model_loaded()
            src_code = LANGUAGE_CODES[source_lang]
            tokenizer.src_lang = src_code
            forced_bos_id = tokenizer.convert_tokens_to_ids("eng_Latn")

            token_ids = tokenizer(cleaned, add_special_tokens=False)["input_ids"]
            if not token_ids:
                self._cache[cache_key] = cleaned
                return cleaned

            chunks = [
                token_ids[i : i + self.max_chunk_tokens]
                for i in range(0, len(token_ids), self.max_chunk_tokens)
            ]
            translated_chunks = []

            for chunk in chunks:
                chunk_text = tokenizer.decode(chunk, skip_special_tokens=True)
                inputs = tokenizer(
                    chunk_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.no_grad():
                    generated = model.generate(
                        **inputs,
                        forced_bos_token_id=forced_bos_id,
                        max_length=512,
                        num_beams=self.num_beams,
                    )

                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
                translated_chunks.append(decoded)

            result = " ".join(translated_chunks).strip() or cleaned
            self._cache[cache_key] = result
            return result
        except Exception:
            return cleaned


def translate_grant_dataframe(
    df: pd.DataFrame,
    columns: Iterable[str] = ("program", "requirements"),
    translator: Optional[NLLBTranslator] = None,
    sleep_seconds: float = 0.0,
) -> pd.DataFrame:
    """
    Populate `<col>_english` columns for target columns without overwriting raw text,
    and refresh `grant_text` if present.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    active_translator = translator or NLLBTranslator()

    for col in columns:
        if col not in out.columns:
            continue
        target_col = f"{col}_english"
        translated_vals = []
        for val in out[col]:
            translated_vals.append(active_translator.translate_text(val))
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
        out[target_col] = translated_vals

    active_translator.save_cache()

    # Rebuild grant_text using translated fields when available
    if {"program", "requirements"}.issubset(out.columns):
        rebuilt = []
        for _, row in out.iterrows():
            prog = str(row.get("program_english") or row.get("program") or "").strip()
            reqs = str(row.get("requirements_english") or row.get("requirements") or "").strip()
            parts = []
            if prog and prog.lower() != "nan":
                parts.append(f"Program: {prog}")
            if reqs and reqs.lower() != "nan":
                parts.append(f"Requirements: {reqs}")
            for label, field_name in [
                ("Type", "grant_type"),
                ("Amount", "amount"),
                ("Deadline", "deadline"),
                ("Fit Notes", "fit_rationale"),
                ("Disqualifier", "disqualifier"),
            ]:
                extra_val = str(row.get(field_name) or "").strip()
                if extra_val and extra_val.lower() not in {"", "nan", "none"}:
                    parts.append(f"{label}: {extra_val}")
            rebuilt.append(" | ".join(parts))
        out["grant_text"] = rebuilt

    return out