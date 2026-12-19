from pathlib import Path
import joblib
import pandas as pd
from src.features import build_features

RISK_THRESHOLD = 0.3  # docs/modelling_report.md ke cheapest threshold se update karein


def load_model(version: str):
    key = str(version).lower().lstrip("v")
    mapping = {"1": "models/model_v1.pkl", "2": "models/model_v2.pkl"}
    if key not in mapping:
        raise ValueError(f"Unknown model version: {version}")
    return joblib.load(mapping[key])


def _prepare_frame(df: pd.DataFrame, segments_path: str | Path = "data/processed/customer_segments.csv") -> pd.DataFrame:
    feat = build_features(df)
    segs = pd.read_csv(segments_path)
    out = feat.merge(segs, on="customer_id", how="left")
    out["segment"] = out["segment"].fillna("Occasional Light")
    return out.drop(columns=["refund_requested", "order_id", "customer_id"], errors="ignore")


def predict_one(order_dict: dict, version: str = "v2") -> float:
    model = load_model(version)
    X = _prepare_frame(pd.DataFrame([order_dict]))
    return float(model.predict_proba(X)[:, 1][0])


def predict_batch(input_csv: str | Path, output_csv: str | Path, version: str = "v2") -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    model = load_model(version)
    X = _prepare_frame(df)
    probs = model.predict_proba(X)[:, 1]
    res = df.copy()
    res["refund_risk_prob"] = probs
    res["is_high_risk"] = (probs >= RISK_THRESHOLD).astype(int)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(output_csv, index=False)
    return res