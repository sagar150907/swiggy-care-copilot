import os
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"], errors="coerce")
    out["order_dow"] = out["order_date"].dt.dayofweek.fillna(0).astype(int)
    out["is_weekend"] = out["order_dow"].isin([5, 6]).astype(int)
    out["delivery_delay_min"] = (
        out["actual_delivery_min"] - out["promised_eta_min"]
    )
    out["is_late_order"] = (out["delivery_delay_min"] > 15).astype(int)
    out["value_per_item"] = (
        out["order_value_inr"] / out["items_count"].replace(0, 1)
    ).round(2)
    return out


def run_features(
    in_path: str = os.path.join("data", "processed", "orders_clean.csv"),
    out_path: str = os.path.join("data", "processed", "orders_features.csv"),
) -> pd.DataFrame:
    df = pd.read_csv(in_path)
    feat = build_features(df)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    feat.to_csv(out_path, index=False)
    return feat


if __name__ == "__main__":
    feat = run_features()
    print(f"orders_features {feat.shape}")