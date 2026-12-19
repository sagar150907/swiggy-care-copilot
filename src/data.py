import os
import pandas as pd


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"], errors="coerce")
    out["refund_requested"] = out["refund_requested"].fillna(0).astype(int)
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].astype(str).str.strip()
    return out.drop_duplicates(subset=["order_id"]).reset_index(drop=True)


def run_cleaning(
    raw_path: str = os.path.join("data", "raw", "orders.csv"),
    out_path: str = os.path.join("data", "processed", "orders_clean.csv"),
) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    cleaned = clean_orders(df)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cleaned.to_csv(out_path, index=False)
    return cleaned


if __name__ == "__main__":
    cleaned = run_cleaning()
    print(f"orders_clean {cleaned.shape}")