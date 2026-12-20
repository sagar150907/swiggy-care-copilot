from pathlib import Path
import hashlib
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.lower()
    s = re.sub(r"http\S+|www\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class SafeHashVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, n_features: int = 4096):
        self.n_features = n_features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        mat = np.zeros((len(X), self.n_features), dtype=np.float32)
        for i, doc in enumerate(X):
            tokens = clean_text(doc).split()
            grams = list(tokens)
            grams.extend(f"{tokens[j]}_{tokens[j+1]}" for j in range(len(tokens) - 1))
            for g in grams:
                digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.n_features
                sign = -1.0 if (digest[4] & 1) else 1.0
                mat[i, idx] += sign
            norms = np.linalg.norm(mat[i])
            if norms > 0:
                mat[i] /= norms
        return mat


class NonNegShift(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.min_val_ = float(np.min(X)) if len(X) else 0.0
        return self

    def transform(self, X):
        return np.clip(X - self.min_val_, 0.0, None)


def _pick_columns(df: pd.DataFrame):
    text_candidates = ["ticket_text", "text", "message", "description", "query", "body"]
    target_candidates = ["category", "issue_type", "intent", "label", "topic", "queue"]
    text_col = next((c for c in text_candidates if c in df.columns), None)
    target_col = next((c for c in target_candidates if c in df.columns), None)
    if not text_col or not target_col:
        raise ValueError(f"Check columns in tickets.csv: {df.columns.tolist()}")
    return text_col, target_col


def train_ticket_models(tickets_path: str | Path = "data/raw/tickets.csv"):
    df = pd.read_csv(tickets_path)
    text_col, target_col = _pick_columns(df)
    data = df[[text_col, target_col]].dropna().copy()
    data["clean_text"] = data[text_col].map(clean_text)

    strat = data[target_col] if data[target_col].value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_text"], data[target_col], test_size=0.2, random_state=42, stratify=strat
    )

    clf_nb = Pipeline([
        ("vec", SafeHashVectorizer(n_features=4096)),
        ("shift", NonNegShift()),
        ("clf", MultinomialNB()),
    ])
    clf_lr = Pipeline([
        ("vec", SafeHashVectorizer(n_features=4096)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    clf_nb.fit(X_train, y_train)
    clf_lr.fit(X_train, y_train)

    pred_nb = clf_nb.predict(X_test)
    pred_lr = clf_lr.predict(X_test)

    score_nb = f1_score(y_test, pred_nb, average="weighted", zero_division=0)
    score_lr = f1_score(y_test, pred_lr, average="weighted", zero_division=0)

    best_name, best_pipe, best_pred = (
        ("logreg", clf_lr, pred_lr) if score_lr >= score_nb else ("nb", clf_nb, pred_nb)
    )

    Path("models").mkdir(exist_ok=True)
    Path("docs").mkdir(exist_ok=True)
    joblib.dump(best_pipe, "models/ticket_clf.pkl")

    cls_rep = classification_report(y_test, best_pred, zero_division=0)
    lines = [
        "# Ticket Classification Report",
        "",
        f"- Text column: `{text_col}` | Target column: `{target_col}` | Rows: {len(data)}",
        f"- MultinomialNB weighted F1: {score_nb:.4f} (acc={accuracy_score(y_test, pred_nb):.4f})",
        f"- LogisticRegression weighted F1: {score_lr:.4f} (acc={accuracy_score(y_test, pred_lr):.4f})",
        f"- Champion saved to `models/ticket_clf.pkl`: `{best_name}`",
        "",
        f"## Classification Report ({best_name})",
        "```text",
        cls_rep,
        "```",
    ]
    Path("docs/ticket_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"NLP OK | nb_f1={score_nb:.4f} | lr_f1={score_lr:.4f} | champ={best_name}")


if __name__ == "__main__":
    train_ticket_models()