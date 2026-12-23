"""
Shared preprocessing and leakage-free feature engineering module.
Kept in its own module so joblib-serialized pipelines load reliably in Streamlit.
"""

import math
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CONTRACTION_MAP = {
    "n 't": " not",
    "n't": " not",
    "'re": " are",
    "'ve": " have",
    "'ll": " will",
    "'d": " would",
    "'m": " am",
    " 're": " are",
    " 've": " have",
    " 'll": " will",
    " 'd": " would",
    " 'm": " am",
}

NEGATION_WORDS = {
    "not", "no", "never", "none", "nothing", "nowhere",
    "neither", "nobody", "hardly", "barely", "without", "cannot",
}
PRONOUN_WORDS = {"it", "its", "this", "that", "these", "those", "they", "them", "their"}
GENERAL_CAT_TOKENS = {"general", "miscellaneous"}

META_FEATURE_NAMES = [
    "log_tokens", "log_chars", "avg_word_len",
    "has_digit", "digit_ratio", "has_currency",
    "excl_count", "quest_count", "comma_count",
    "negation_count", "pronoun_count", "pronoun_ratio",
    "cat_is_general", "cat_word_overlap",
]


def clean_text(text: str) -> str:
    t = str(text).lower().strip()
    for k, v in CONTRACTION_MAP.items():
        t = t.replace(k, v)
    return re.sub(r"\s+", " ", t).strip()


def clean_category(cat: str) -> str:
    t = str(cat).lower().replace("#", " ").replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def compute_meta_dict(sentence_clean: str, cat_clean: str) -> dict:
    tokens = sentence_clean.split()
    n_tok = max(len(tokens), 1)
    n_char = len(sentence_clean)
    avg_word_len = sum(len(w) for w in tokens) / n_tok
    has_digit = 1.0 if any(c.isdigit() for c in sentence_clean) else 0.0
    n_digits = sum(c.isdigit() for c in sentence_clean) / max(n_char, 1)
    has_currency = 1.0 if any(k in sentence_clean for k in ("$", "£", "€", "buck", "price")) else 0.0
    has_excl = float(sentence_clean.count("!"))
    has_quest = float(sentence_clean.count("?"))
    has_comma = float(sentence_clean.count(","))
    n_neg = float(sum(w in NEGATION_WORDS for w in tokens))
    n_pron = float(sum(w in PRONOUN_WORDS for w in tokens))
    pron_ratio = n_pron / n_tok
    cat_tokens = set(cat_clean.split())
    cat_is_general = 1.0 if len(cat_tokens & GENERAL_CAT_TOKENS) > 0 else 0.0
    non_gen_cat = cat_tokens - GENERAL_CAT_TOKENS - {"laptop", "restaurant"}
    cat_overlap = float(len(non_gen_cat & set(tokens)))
    return {
        "log_tokens": math.log1p(n_tok),
        "log_chars": math.log1p(n_char),
        "avg_word_len": avg_word_len,
        "has_digit": has_digit,
        "digit_ratio": n_digits,
        "has_currency": has_currency,
        "excl_count": has_excl,
        "quest_count": has_quest,
        "comma_count": has_comma,
        "negation_count": n_neg,
        "pronoun_count": n_pron,
        "pronoun_ratio": pron_ratio,
        "cat_is_general": cat_is_general,
        "cat_word_overlap": cat_overlap,
    }


class LexicalMetaExtractor(BaseEstimator, TransformerMixin):
    """Lightweight surface features derived strictly from (sentence, category)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        for sent, cat in zip(X["sentence"], X["category"]):
            d = compute_meta_dict(sent, cat)
            feats.append([d[k] for k in META_FEATURE_NAMES])
        return np.asarray(feats, dtype=np.float64)


def build_preprocessor(config: str) -> ColumnTransformer:
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.95,
        sublinear_tf=True, norm="l2",
        token_pattern=r"(?u)\b\w+\b|[!?.,;:$%]",
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_df=0.95,
        max_features=12000, sublinear_tf=True, norm="l2",
    )
    cat_vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, sublinear_tf=True, norm="l2",
    )
    if config == "A":
        return ColumnTransformer([("text_w", word_vec, "sentence")], remainder="drop")
    elif config == "B":
        return ColumnTransformer([
            ("text_w", word_vec, "sentence"),
            ("cat", cat_vec, "category"),
        ], remainder="drop")
    elif config == "D":
        meta_pipe = Pipeline([("ext", LexicalMetaExtractor()), ("scaler", StandardScaler())])
        return ColumnTransformer([
            ("text_w", word_vec, "sentence"),
            ("text_c", char_vec, "sentence"),
            ("cat", cat_vec, "category"),
            ("meta", meta_pipe, ["sentence", "category"]),
        ], remainder="drop")
    raise ValueError(f"Unsupported config: {config}")


def make_input_df(sentence: str, category_raw: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "sentence": clean_text(sentence),
        "category": clean_category(category_raw),
    }])
