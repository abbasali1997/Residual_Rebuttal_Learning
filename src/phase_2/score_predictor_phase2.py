#!/usr/bin/env python3
"""
Phase 2 inference:
Use the trained Phase 1 neural network to predict mean scores for papers WITH rebuttals.

"""
import argparse
import json
import pickle
import re
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from nltk import sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import textstat


# -------------------------------
# Section formatting
# -------------------------------

def get_text(paper: dict) -> str:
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
# Load rebuttal papers
# -------------------------------

def load_data(path: str) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for paper in data:
        text = get_text(paper)
        mean_score = paper_mean_score(paper)

        if not text:
            continue

        rows.append({
            "paper_id": paper.get("paper_id", ""),
            "text": text,
            "mean_score": mean_score if np.isfinite(mean_score) else np.nan,
            "raw_paper": paper,
        })

    return pd.DataFrame(rows)


# -------------------------------
# Neural network definition
# -------------------------------

class PaperScoreMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim1: int = 512, hidden_dim2: int = 128, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


# -------------------------------
# Main
# -------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuttal_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tfidf_path", type=str, required=True)
    parser.add_argument("--feature_scaler_path", type=str, required=True)
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--handcrafted_scaler_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default="predicted_rebuttal_papers.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load config
    with open(args.config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    use_handcrafted = config.get("use_handcrafted", False)
    hidden_dim1 = config.get("hidden_dim1", 512)
    hidden_dim2 = config.get("hidden_dim2", 128)
    dropout = config.get("dropout", 0.3)

    # Load artifacts
    with open(args.tfidf_path, "rb") as f:
        tfidf = pickle.load(f)

    with open(args.feature_scaler_path, "rb") as f:
        feature_scaler = pickle.load(f)

    handcrafted_scaler = None
    if use_handcrafted:
        if args.handcrafted_scaler_path is None:
            raise ValueError("Handcrafted features were used in training, but no handcrafted scaler path was provided.")
        with open(args.handcrafted_scaler_path, "rb") as f:
            handcrafted_scaler = pickle.load(f)

    # Load rebuttal papers
    df = load_data(args.rebuttal_path)

    # Build features
    X_tfidf = tfidf.transform(df["text"])

    if use_handcrafted:
        X_hand = extract_handcrafted_features(df["text"])
        X_hand_scaled = handcrafted_scaler.transform(X_hand)
        X = np.hstack([X_tfidf.toarray(), X_hand_scaled])
    else:
        X = X_tfidf.toarray()

    X = feature_scaler.transform(X)

    # Load model
    model = PaperScoreMLP(
        input_dim=X.shape[1],
        hidden_dim1=hidden_dim1,
        hidden_dim2=hidden_dim2,
        dropout=dropout
    ).to(device)

    state = torch.load(args.model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Predict
    with torch.no_grad():
        xb = torch.tensor(X, dtype=torch.float32).to(device)
        preds = model(xb).cpu().numpy()

    # Save outputs
    outputs = []
    for i, row in df.iterrows():
        true_score = row["mean_score"]
        pred_score = float(preds[i])

        out = {
            row["paper_id"]: {
                "predicted_mean_score": pred_score,
                "true_mean_score": None if pd.isna(true_score) else float(true_score),
                "score_shift": None if pd.isna(true_score) else float(true_score - pred_score),
                "sections": row["raw_paper"].get("sections", []),
                "reviews": row["raw_paper"].get("reviews", []),
                "metareview": row["raw_paper"].get("metareview", ""),
                "decision": row["raw_paper"].get("decision", "")
            }
        }
        outputs.append(out)

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)

    print(f"Saved predictions for {len(outputs)} rebuttal papers to {args.output_path}")


if __name__ == "__main__":
    main()