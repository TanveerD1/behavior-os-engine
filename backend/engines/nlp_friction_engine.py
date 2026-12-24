"""CPU-only NLP behavioral friction theme extractor (TF-IDF + SVD + NMF/KMeans)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

_POSITIVE_LEXICON = {
    "love", "great", "fast", "clear", "helpful", "easy", "smooth", "reliable",
    "intuitive", "valuable", "excellent", "accurate", "quick", "awesome", "saved",
    "trust", "simple", "responsive", "good", "better", "clean", "best",
}
_NEGATIVE_LEXICON = {
    "confusing", "slow", "hidden", "fee", "fees", "broken", "crash", "error",
    "frustrating", "wait", "waiting", "delay", "delays", "expensive", "hard",
    "unclear", "stuck", "failed", "bug", "unreliable", "opaque", "distrust",
    "annoying", "difficult", "lost", "timeout", "dropped", "friction", "poor",
    "never", "bad", "complicated", "cluttered", "overwhelming", "ignored",
}

_THEME_LABELS: dict[str, tuple[str, ...]] = {
    "Hidden Fee Anxiety": ("fee", "fees", "hidden", "price", "cost", "pricing", "charge", "charged", "billing", "expensive"),
    "Onboarding Confusion": ("onboarding", "setup", "confusing", "unclear", "steps", "tutorial", "started", "guide", "cluttered"),
    "Support Delay": ("support", "reply", "ticket", "wait", "waiting", "response", "agent", "email", "days", "ignored"),
    "Performance & Latency": ("slow", "loading", "lag", "latency", "timeout", "crash", "mobile", "network", "freeze"),
    "Trust & Privacy Deficit": ("trust", "privacy", "data", "security", "permission", "kyc", "scam", "safe", "consent"),
    "Core Product Value": ("love", "valuable", "fast", "clear", "helpful", "accurate", "saved", "dashboard", "easy", "great"),
}


@dataclass
class NLPFrictionResult:
    """Structured output of qualitative friction theme extraction."""

    summary: dict[str, Any]
    coded_df: pd.DataFrame
    theme_table: pd.DataFrame


def _score_sentiment(text: str) -> float:
    """Compute bounded lexicon polarity score in [-1, 1]."""
    tokens = re.findall(r"[a-z]+", str(text).lower())
    if not tokens:
        return 0.0
    pos = sum(1 for tok in tokens if tok in _POSITIVE_LEXICON)
    neg = sum(1 for tok in tokens if tok in _NEGATIVE_LEXICON)
    total = pos + neg
    if total == 0:
        return 0.0
    return float(np.clip((pos - neg) / total, -1.0, 1.0))


def _label_topic(keywords: list[str], fallback_idx: int) -> str:
    """Map top TF-IDF/NMF keywords to the closest canonical behavioral theme."""
    kw_set = set(w.lower() for w in keywords)
    best_name = f"Behavioral Theme {fallback_idx + 1}"
    best_overlap = 0
    for theme_name, seed_words in _THEME_LABELS.items():
        overlap = len(kw_set.intersection(seed_words))
        if overlap > best_overlap:
            best_overlap = overlap
            best_name = theme_name
    return best_name


def extract_friction_themes(
    texts: list[str] | pd.Series,
    n_topics: int = 5,
    random_state: int = 42,
) -> NLPFrictionResult:
    """Extract latent behavioral friction themes and sentiment scores from feedback text.

    Args:
        texts: Collection of open-ended customer or respondent comments.
        n_topics: Number of latent NMF themes to extract.
        random_state: Deterministic seed for factorization.

    Returns:
        NLPFrictionResult with summary dictionary, row-level coded DataFrame, and theme table.
    """
    cleaned_texts = [str(t).strip() for t in texts if str(t).strip()]
    if len(cleaned_texts) < max(6, n_topics):
        raise ValueError("Need at least max(6, n_topics) non-empty text records for topic extraction.")

    k = int(max(2, min(n_topics, len(cleaned_texts) // 2)))
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=1200,
        min_df=1,
        max_df=0.92,
        ngram_range=(1, 2),
    )
    tfidf = vectorizer.fit_transform(cleaned_texts)
    feature_names = vectorizer.get_feature_names_out()

    # Variance explained summary via TruncatedSVD (diagnostic complement to NMF)
    svd_dims = min(k, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
    explained_var_pct = 0.0
    if svd_dims >= 1:
        svd = TruncatedSVD(n_components=svd_dims, random_state=random_state)
        svd.fit(tfidf)
        explained_var_pct = float(svd.explained_variance_ratio_.sum() * 100.0)

    nmf = NMF(n_components=k, init="nndsvda", max_iter=300, random_state=random_state)
    doc_topic = nmf.fit_transform(tfidf)
    topic_term = nmf.components_

    topic_names: list[str] = []
    topic_keywords: list[list[str]] = []
    used_labels: dict[str, int] = {}
    for idx in range(k):
        top_idx = np.argsort(topic_term[idx])[::-1][:6]
        kws = [str(feature_names[j]) for j in top_idx]
        raw_label = _label_topic(kws, idx)
        count = used_labels.get(raw_label, 0)
        used_labels[raw_label] = count + 1
        final_label = raw_label if count == 0 else f"{raw_label} ({count + 1})"
        topic_names.append(final_label)
        topic_keywords.append(kws)

    assigned_idx = np.argmax(doc_topic, axis=1)
    confidence = doc_topic.max(axis=1) / np.clip(doc_topic.sum(axis=1), 1e-9, None)
    sentiments = np.array([_score_sentiment(t) for t in cleaned_texts], dtype=float)

    coded_df = pd.DataFrame(
        {
            "text": cleaned_texts,
            "theme": [topic_names[i] for i in assigned_idx],
            "theme_confidence": np.round(confidence, 4),
            "sentiment": np.round(sentiments, 4),
        }
    )

    rows: list[dict[str, Any]] = []
    for idx, tname in enumerate(topic_names):
        sub = coded_df[coded_df["theme"] == tname]
        share = float(len(sub) / len(coded_df) * 100.0)
        mean_sent = float(sub["sentiment"].mean()) if not sub.empty else 0.0
        rows.append(
            {
                "theme": tname,
                "count": int(len(sub)),
                "share_pct": round(share, 2),
                "mean_sentiment": round(mean_sent, 3),
                "top_keywords": ", ".join(topic_keywords[idx][:5]),
            }
        )
    theme_table = pd.DataFrame(rows).sort_values("count", ascending=False).reset_index(drop=True)

    summary = {
        "total_texts": int(len(cleaned_texts)),
        "n_topics": int(k),
        "svd_variance_explained_pct": round(explained_var_pct, 2),
        "overall_mean_sentiment": round(float(sentiments.mean()), 3),
        "top_theme": str(theme_table.iloc[0]["theme"]),
        "themes": theme_table.to_dict(orient="records"),
    }
    logger.info("nlp_friction_complete texts=%d topics=%d top_theme=%s", len(cleaned_texts), k, summary["top_theme"])
    return NLPFrictionResult(summary=summary, coded_df=coded_df, theme_table=theme_table)
