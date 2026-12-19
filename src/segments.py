from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def build_segments(
    clean_path: str | Path = "data/processed/orders_clean.csv",
    features_path: str | Path = "data/processed/orders_features.csv",
    chosen_k: int = 3,
):
    clean_df = pd.read_csv(clean_path)
    feat_df = pd.read_csv(features_path)

    cust = (
        clean_df.groupby("customer_id", as_index=False)
        .agg(
            orders_last_90d=("orders_last_90d", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            customer_tenure_days=("customer_tenure_days", "mean"),
        )
    )

    cols = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(cust[cols])

    metrics = []
    models = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(x_scaled)
        sil = silhouette_score(x_scaled, labels)
        metrics.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
        models[k] = km

    final_km = models[chosen_k]
    cust["cluster_id"] = final_km.labels_

    # Short business names based on cluster means
    means = cust.groupby("cluster_id")[cols].mean()
    order_ids = means["orders_last_90d"].sort_values(ascending=False).index.tolist()
    name_map = {
        order_ids[0]: "VIP Repeaters",
        order_ids[1]: "Steady Regulars",
        order_ids[2]: "Occasional Light",
    }
    for idx, cid in enumerate(order_ids[3:], start=4):
        name_map[cid] = f"Segment {idx}"
    cust["segment"] = cust["cluster_id"].map(name_map)

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("models").mkdir(parents=True, exist_ok=True)

    seg_map = cust[["customer_id", "segment"]]
    seg_map.to_csv("data/processed/customer_segments.csv", index=False)

    orders_model = feat_df.merge(seg_map, on="customer_id", how="left")
    orders_model.to_csv("data/processed/orders_model.csv", index=False)

    joblib.dump({"scaler": scaler, "kmeans": final_km, "name_map": name_map, "features": cols}, "models/segmenter.pkl")

    profile = (
        cust.groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            orders_last_90d=("orders_last_90d", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            customer_tenure_days=("customer_tenure_days", "mean"),
        )
    )
    refund_rates = orders_model.groupby("segment")["refund_requested"].mean().reset_index(name="refund_rate")
    profile = profile.merge(refund_rates, on="segment", how="left")
    return pd.DataFrame(metrics), profile


if __name__ == "__main__":
    metrics_df, profile_df = build_segments()
    print("=== K=2..6 ===")
    print(metrics_df.to_string(index=False))
    print("\n=== SEGMENT PROFILE ===")
    print(profile_df.to_string(index=False))