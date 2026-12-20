from pathlib import Path
import joblib
import pandas as pd
from src.nlp import clean_text

DATA_DIR = Path("data/raw")
POLICIES_PATH = Path("policies.md")
TICKET_MODEL_PATH = Path("models/ticket_clf.pkl")


def lookup_order(order_id: str) -> dict:
    df = pd.read_csv(DATA_DIR / "orders.csv")
    row = df[df["order_id"].astype(str) == str(order_id)]
    if row.empty:
        return {"found": False, "order_id": order_id}
    return {"found": True, "order": row.iloc[0].to_dict()}


def lookup_ticket(ticket_id: str) -> dict:
    df = pd.read_csv(DATA_DIR / "tickets.csv")
    row = df[df["ticket_id"].astype(str) == str(ticket_id)]
    if row.empty:
        return {"found": False, "ticket_id": ticket_id}
    return {"found": True, "ticket": row.iloc[0].to_dict()}


def classify_ticket_text(text: str) -> dict:
    clf = joblib.load(TICKET_MODEL_PATH)
    cleaned = clean_text(text)
    pred = clf.predict([cleaned])[0]
    probs = clf.predict_proba([cleaned])[0] if hasattr(clf, "predict_proba") else None
    conf = float(max(probs)) if probs is not None else None
    return {"category": str(pred), "confidence": conf}


def check_policy(query: str) -> dict:
    text = POLICIES_PATH.read_text(encoding="utf-8") if POLICIES_PATH.exists() else ""
    terms = [t.lower() for t in clean_text(query).split() if len(t) > 2]
    matches = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and any(t in line.lower() for t in terms)
    ]
    return {"matches": matches[:5], "policy_loaded": bool(text)}


def draft_resolution(ticket_id: str, risk_prob: float, threshold: float = 0.3) -> dict:
    t = lookup_ticket(ticket_id)
    if not t["found"]:
        return {"ticket_id": ticket_id, "action": "escalate_missing_ticket"}
    order_id = str(t["ticket"].get("order_id", ""))
    order_info = lookup_order(order_id) if order_id else {"found": False}
    text_col = next(
        (c for c in ["ticket_text", "text", "message", "description"] if c in t["ticket"]),
        None,
    )
    category = (
        classify_ticket_text(str(t["ticket"][text_col]))["category"]
        if text_col
        else "unknown"
    )
    needs_review = risk_prob >= threshold
    return {
        "ticket_id": ticket_id,
        "order_id": order_id,
        "order_found": order_info["found"],
        "category": category,
        "risk_prob": round(float(risk_prob), 4),
        "action": "human_review_required" if needs_review else "auto_resolve_within_policy",
    }