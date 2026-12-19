import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_segments(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    delay_term = np.clip(out["delivery_delay_min"] / 30.0, 0, 1)
    rating_term = np.clip((5.0 - out["restaurant_rating"]) / 4.0, 0, 1)
    value_term = np.clip(out["order_value_inr"] / 1500.0, 0, 1)

    out["risk_score"] = (
        0.5 * delay_term + 0.3 * rating_term + 0.2 * value_term
    ).round(3)

    out["risk_segment"] = pd.cut(
        out["risk_score"],
        bins=[-0.01, 0.35, 0.65, 1.5],
        labels=["low", "medium", "high"],
    ).astype(str)
    return out


def train_refund_model(
    in_path: str = os.path.join("data", "processed", "orders_features.csv"),
    model_path: str = os.path.join("models", "refund_model.joblib"),
    out_path: str = os.path.join("data", "processed", "orders_segmented.csv"),
) -> None:
    df = pd.read_csv(in_path)
    segmented = add_segments(df)

    num_cols = [
        "order_hour",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "delivery_delay_min",
        "items_count",
        "order_value_inr",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
        "order_dow",
        "is_weekend",
        "is_late_order",
        "value_per_item",
        "risk_score",
    ]
    cat_cols = ["city_tier"]

    X = segmented[num_cols + cat_cols].copy()
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)
    for c in cat_cols:
        X[c] = X[c].astype(str).fillna("unknown")

    y = segmented["refund_requested"].fillna(0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2604, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    pipe = Pipeline(
        [
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipe.fit(X_train, y_train)

    probs = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(
        {"model": pipe, "num_features": num_cols, "cat_features": cat_cols},
        model_path,
    )

    segmented["refund_risk_prob"] = pipe.predict_proba(X)[:, 1].round(4)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    segmented.to_csv(out_path, index=False)

    print(f"segments={segmented['risk_segment'].value_counts().to_dict()}")
    print(f"ROC-AUC={auc:.4f}")


if __name__ == "__main__":
    train_refund_model()