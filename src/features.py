import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()
    order_dt = pd.to_datetime(feat["order_date"])

    # Date features
    feat["order_month"] = order_dt.dt.month
    feat["order_dayofweek"] = order_dt.dt.dayofweek
    feat["is_weekend"] = feat["order_dayofweek"].isin([5, 6]).astype(int)

    # Delay & value-per-item features
    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"].replace(0, pd.NA)
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"].replace(0, pd.NA)

    # Distance bands (every row covered)
    max_dist = max(float(feat["delivery_distance_km"].max()), 100.0)
    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=[-0.001, 3.0, 6.0, 10.0, max_dist],
        labels=["0-3km", "3-6km", "6-10km", "10km+"],
        include_lowest=True,
    )

    # Basic < Silver < Gold (alphabetical encoding avoid karne ke liye)
    membership_map = {"Basic": 0, "Silver": 1, "Gold": 2}
    feat["membership_level_code"] = feat["membership_level"].map(membership_map)

    # One-hot encoding (yahan scaling nahi karni)
    nominal_cols = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    feat = pd.get_dummies(feat, columns=nominal_cols, drop_first=False, dtype=int)

    keep_cols = [
        "customer_id",
        "order_id",
        "refund_requested",
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
    ]
    ohe_cols = [
        c for c in feat.columns
        if c.startswith(("city_tier_", "cuisine_category_", "payment_mode_", "weather_"))
    ]
    return feat[[c for c in keep_cols + ohe_cols if c in feat.columns]]