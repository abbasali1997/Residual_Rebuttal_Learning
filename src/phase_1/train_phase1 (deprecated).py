"""
Random Forest regression: learn how *paper section text patterns* relate to overall paper score.

We create:
- Text features: TF-IDF from all sections present in the JSON
- (Optional) handcrafted features: length/readability/sentiment etc. from concatenated section text
- Target: mean(review_final_ratings_unified) as a continuous value

Train: RandomForestRegressor
"""

import argparse
import json
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor

# Optional NLP helpers
from nltk import sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import textstat


# -------------------------------
# Section formatting
# -------------------------------

def join_sections(paper: dict) -> str:
    """
    Concatenate all section titles and contents from the JSON.
    Assumes JSON already contains only relevant sections.
    """
    chunks = []
    for sec in paper.get("sections", []):
        title = sec.get("title", "")
        content = sec.get("content", "").strip()
        if not content:
            continue
        chunks.append(f"{title}\n{content}")
    return "\n\n".join(chunks)


# -------------------------------
# Target
# -------------------------------

def paper_mean_score(paper: dict) -> float:
    scores = paper.get("review_final_ratings_unified", None)
    if not scores:
        return float("nan")
    return float(np.mean(scores))


# -------------------------------
# Handcrafted features
# -------------------------------

HEDGING_TERMS = ['we believe', 'we think', 'may', 'might', 'possibly', 'could', 'suggest', 'appears']
CONFIDENCE_TERMS = ['clearly', 'obviously', 'undoubtedly', 'evident', 'certainly', 'definitely']
PRONOUNS = ['we', 'our', 'ourselves']

def extract_handcrafted_features(texts: pd.Series) -> pd.DataFrame:
    sid = SentimentIntensityAnalyzer()
    feats = []

    for text in texts.fillna("").astype(str):
        t = text
        t_low = t.lower()

        tone = sid.polarity_scores(t)
        sentences = sent_tokenize(t_low) if t_low.strip() else []
        word_list = re.findall(r'\b\w+\b', t_low)

        total_sentences = len(sentences) if sentences else 1
        total_words = len(word_list) if word_list else 1

        hedging_sentences = sum(any(term in s for term in HEDGING_TERMS) for s in sentences)
        confidence_sentences = sum(any(term in s for term in CONFIDENCE_TERMS) for s in sentences)

        pronoun_count = sum(w in PRONOUNS for w in word_list)

        feats.append({
            "char_length": len(t),
            "word_count": len(word_list),
            "sentence_count": len(sentences),
            "paragraphs": t.count('\n\n') + 1 if t.strip() else 0,

            "flesch_readability": textstat.flesch_reading_ease(t) if t.strip() else 0.0,

            "tone_pos": tone["pos"],
            "tone_neg": tone["neg"],
            "tone_neu": tone["neu"],
            "tone_compound": tone["compound"],

            "hedging_terms_ratio": hedging_sentences / total_sentences,
            "confidence_terms_ratio": confidence_sentences / total_sentences,
            "personal_pronoun_ratio": pronoun_count / total_words,
        })

    return pd.DataFrame(feats)


# -------------------------------
# Load data
# -------------------------------

def load_data(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for paper in data:
        text = join_sections(paper)
        mean_score = paper_mean_score(paper)

        if not np.isfinite(mean_score):
            continue
        if not text:
            continue

        rows.append({
            "paper_id": paper.get("paper_id", ""),
            "text": text,
            "mean_score": mean_score
        })

    return pd.DataFrame(rows)


# -------------------------------
# Main
# -------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, default='data/train/papers_without_rebuttals.json')
    parser.add_argument("--test_path", type=str, default='data/test/papers_without_rebuttals.json')
    parser.add_argument("--max_features", type=int, default=5000)
    parser.add_argument("--ngrams", type=str, default="1,2", help="ngram range like '1,2'")
    parser.add_argument("--use_handcrafted", action="store_true",
                        help="Add handcrafted features (length/readability/sentiment)")
    parser.add_argument("--n_estimators", type=int, default=500)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--min_samples_leaf", type=int, default=1)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    ngram_min, ngram_max = [int(x.strip()) for x in args.ngrams.split(",")]

    # Load
    train_df = load_data(args.train_path)
    if args.test_path:
        test_df = load_data(args.test_path)
    else:
        test_df = None

    # Targets (continuous)
    y_train = train_df["mean_score"].astype(float).values
    if test_df is not None:
        y_test = test_df["mean_score"].astype(float).values

    # TF-IDF
    tfidf = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(ngram_min, ngram_max),
        stop_words="english"
    )
    X_train_tfidf = tfidf.fit_transform(train_df["text"])
    X_train = X_train_tfidf

    if test_df is not None:
        X_test_tfidf = tfidf.transform(test_df["text"])
        X_test = X_test_tfidf
    else:
        X_test = None

    # Handcrafted
    if args.use_handcrafted:
        X_train_hand = extract_handcrafted_features(train_df["text"])
        X_test_hand = extract_handcrafted_features(test_df["text"]) if test_df is not None else None

        scaler = StandardScaler()
        X_train_hand_scaled = scaler.fit_transform(X_train_hand)
        if X_test_hand is not None:
            X_test_hand_scaled = scaler.transform(X_test_hand)

        # Combine (dense concat; OK for moderate sizes)
        X_train = np.hstack([X_train_tfidf.toarray(), X_train_hand_scaled])
        if test_df is not None:
            X_test = np.hstack([X_test_tfidf.toarray(), X_test_hand_scaled])

    # If no explicit test set, create split
    if test_df is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train,
            test_size=0.2,
            random_state=args.random_state
        )

    # Model
    reg = RandomForestRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
        n_jobs=-1
    )
    reg.fit(X_train, y_train)

    preds = reg.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)
    r2 = r2_score(y_test, preds)

    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R^2:", r2)

    # Feature importance (works best for TF-IDF-only mode)
    if not args.use_handcrafted:
        feature_names = tfidf.get_feature_names_out()
        importances = reg.feature_importances_
        topk = 30
        idx = np.argsort(importances)[::-1][:topk]
        print(f"\nTop {topk} important TF-IDF features:")
        for i in idx:
            print(f"{feature_names[i]:<35} {importances[i]:.6f}")
    else:
        print("\nNote: Feature importances are less interpretable when mixing TF-IDF + handcrafted in a dense matrix.")


if __name__ == "__main__":
    main()