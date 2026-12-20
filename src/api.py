from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd

from src.tools import (
    check_policy,
    classify_ticket_text,
    draft_resolution,
    lookup_order,
    lookup_ticket,
)

DATA_DIR = Path("data/raw")
OUTPUT_PATH = Path("reports/triage_queue.csv")


def triage_ticket(ticket_id: str, risk_prob: float = 0.25, threshold: float = 0.3) -> dict[str, Any]:
    ticket_info = lookup_ticket(ticket_id)
    if not ticket_info["found"]:
        return {"ticket_id": ticket_id, "status": "not_found", "action": "escalate_missing_ticket"}

    ticket = ticket_info["ticket"]
    order_id = str(ticket.get("order_id", ""))
    order_info = lookup_order(order_id) if order_id else {"found": False}
    text_col = next(
        (c for c in ["ticket_text", "text", "message", "description", "query", "body"] if c in ticket),
        None,
    )
    text_val = str(ticket[text_col]) if text_col else ""
    clf_res = classify_ticket_text(text_val) if text_val else {"category": "unknown", "confidence": None}
    policy_res = check_policy(f"{clf_res['category']} {text_val}")
    draft = draft_resolution(ticket_id=ticket_id, risk_prob=risk_prob, threshold=threshold)

    return {
        "ticket_id": ticket_id,
        "order_id": order_id,
        "order_found": order_info["found"],
        "category": clf_res["category"],
        "confidence": clf_res["confidence"],
        "risk_prob": round(float(risk_prob), 4),
        "action": draft["action"],
        "policy_matches": len(policy_res["matches"]),
    }


def run_batch_triage(limit: int = 50, risk_prob: float = 0.25, threshold: float = 0.3) -> Path:
    df = pd.read_csv(DATA_DIR / "tickets.csv").head(limit)
    id_col = "ticket_id" if "ticket_id" in df.columns else df.columns[0]
    rows = [triage_ticket(str(tid), risk_prob=risk_prob, threshold=threshold) for tid in df[id_col]]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_PATH, index=False)
    return OUTPUT_PATH


try:
    from fastapi import FastAPI

    app = FastAPI(title="Swiggy Care Copilot Triage API")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/triage/{ticket_id}")
    def get_triage(ticket_id: str, risk_prob: float = 0.25, threshold: float = 0.3) -> dict[str, Any]:
        return triage_ticket(ticket_id=ticket_id, risk_prob=risk_prob, threshold=threshold)
except Exception:
    app = None


if __name__ == "__main__":
    path = run_batch_triage()
    print(f"API TRIAGE OK | saved={path}")