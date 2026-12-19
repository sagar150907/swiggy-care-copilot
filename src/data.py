from pathlib import Path
import pandas as pd


def read_orders(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def read_tickets(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    numeric_cols = df.select_dtypes(include="number")
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_per_col": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": numeric_cols.describe().T,
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")

    # Median is robust to skewed ratings/ages and keeps integer-like scale sensible
    rating_fill = out["restaurant_rating"].median()
    age_fill = out["customer_age"].median()
    out["restaurant_rating"] = out["restaurant_rating"].fillna(rating_fill)
    out["customer_age"] = out["customer_age"].fillna(age_fill).round().astype(int)

    q1 = out["order_value_inr"].quantile(0.25)
    q3 = out["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    out["is_high_value_order"] = out["order_value_inr"] > upper_fence

    out = out.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)
    assert len(out) == 4000, f"Expected 4000 rows, got {len(out)}"
    assert out.isna().sum().sum() == 0, "Unexpected missing values after cleaning"
    return out