#!/usr/bin/env python3
"""
Neural network regression: learn how paper section text patterns relate to overall paper score.

We create:
- Text features: TF-IDF from all sections present in the JSON
- (Optional) handcrafted features: length/readability/sentiment etc. from concatenated section text
- Target: mean(review_final_ratings_unified) as a continuous value

Train: PyTorch MLP regressor
"""

import argparse
import json
import re
import random
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from nltk import sent_tokenize
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import textstat

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import os
import pickle

# -------------------------------
# Reproducibility
# -------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------------
# Section formatting
# -------------------------------

def get_text(paper: dict) -> str:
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
        text = get_text(paper)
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
# Neural network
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


def evaluate(model: nn.Module, dataloader: DataLoader, device: torch.device):
    model.eval()
    preds = []
    gold = []

    with torch.no_grad():
        for xb, yb in dataloader:
            xb = xb.to(device)
            yb = yb.to(device)

            out = model(xb)
            preds.extend(out.cpu().numpy().tolist())
            gold.extend(yb.cpu().numpy().tolist())

    preds = np.array(preds, dtype=np.float32)
    gold = np.array(gold, dtype=np.float32)

    mae = mean_absolute_error(gold, preds)
    rmse = mean_squared_error(gold, preds, squared=False)
    r2 = r2_score(gold, preds)
    return mae, rmse, r2, preds, gold


# -------------------------------
# Main
# -------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=str, default="data/train/papers_without_rebuttals.json")
    parser.add_argument("--test_path", type=str, default="data/test/papers_without_rebuttals.json")
    parser.add_argument("--max_features", type=int, default=5000)
    parser.add_argument("--ngrams", type=str, default="1,2", help="ngram range like '1,2'")
    parser.add_argument("--use_handcrafted", action="store_true",
                        help="Add handcrafted features (length/readability/sentiment)")
    parser.add_argument("--random_state", type=int, default=42)

    # NN args
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim1", type=int, default=512)
    parser.add_argument("--hidden_dim2", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    args = parser.parse_args()

    set_seed(args.random_state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ngram_min, ngram_max = [int(x.strip()) for x in args.ngrams.split(",")]

    # Load data
    train_df = load_data(args.train_path)
    test_df = load_data(args.test_path) if args.test_path else None

    y_train = train_df["mean_score"].astype(float).values
    y_test = test_df["mean_score"].astype(float).values if test_df is not None else None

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

    # Handcrafted features
    if args.use_handcrafted:
        X_train_hand = extract_handcrafted_features(train_df["text"])
        X_test_hand = extract_handcrafted_features(test_df["text"]) if test_df is not None else None

        scaler = StandardScaler()
        X_train_hand_scaled = scaler.fit_transform(X_train_hand)
        if X_test_hand is not None:
            X_test_hand_scaled = scaler.transform(X_test_hand)

        X_train = np.hstack([X_train_tfidf.toarray(), X_train_hand_scaled])
        if test_df is not None:
            X_test = np.hstack([X_test_tfidf.toarray(), X_test_hand_scaled])
    else:
        # PyTorch MLP expects dense tensors
        X_train = X_train_tfidf.toarray()
        if test_df is not None:
            X_test = X_test_tfidf.toarray()

    # If no explicit test set, split train
    if test_df is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train,
            test_size=0.2,
            random_state=args.random_state
        )

    # Standardize inputs for NN
    feature_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(X_train)
    X_test = feature_scaler.transform(X_test)

    # Tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=args.batch_size,
        shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor),
        batch_size=args.batch_size,
        shuffle=False
    )

    # Model
    model = PaperScoreMLP(
        input_dim=X_train.shape[1],
        hidden_dim1=args.hidden_dim1,
        hidden_dim2=args.hidden_dim2,
        dropout=args.dropout
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Train
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_examples = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

            batch_size = xb.size(0)
            running_loss += loss.item() * batch_size
            n_examples += batch_size

        train_loss = running_loss / max(n_examples, 1)
        mae, rmse, r2, _, _ = evaluate(model, test_loader, device)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Test MAE: {mae:.4f} | Test RMSE: {rmse:.4f} | Test R^2: {r2:.4f}"
        )

    # Final evaluation
    mae, rmse, r2, preds, gold = evaluate(model, test_loader, device)

    print("\nFinal Evaluation")
    print("----------------")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2:  {r2:.4f}")

    os.makedirs("artifacts", exist_ok=True)

    # save model weights
    torch.save(model.state_dict(), "artifacts/model.pt")

    # save tfidf
    with open("artifacts/tfidf.pkl", "wb") as f:
        pickle.dump(tfidf, f)

    # save feature scaler
    with open("artifacts/feature_scaler.pkl", "wb") as f:
        pickle.dump(feature_scaler, f)

    # save handcrafted scaler if used
    if args.use_handcrafted:
        with open("artifacts/handcrafted_scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

    # save config
    config = {
        "use_handcrafted": args.use_handcrafted,
        "hidden_dim1": args.hidden_dim1,
        "hidden_dim2": args.hidden_dim2,
        "dropout": args.dropout,
    }
    with open("artifacts/config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("Saved model artifacts to artifacts/")


if __name__ == "__main__":
    main()