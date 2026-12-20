from pathlib import Path
import pandas as pd
from src.data import read_orders, audit_orders

Path("docs").mkdir(exist_ok=True)
raw = read_orders("data/raw/orders.csv")
clean = pd.read_csv("data/processed/orders_clean.csv")
audit = audit_orders(raw)

miss_rows = "\n".join(f"| {col} | {cnt} |" for col, cnt in audit["missing_per_col"].items())
data_audit = f"""# Data Audit

- Raw shape: {audit["shape"]}
- Duplicate rows: {audit["duplicate_rows"]}
- Cleaned rows: {len(clean)}

| Column | Missing |
|---|---:|
{miss_rows}

## Cleaning & Feature Notes
- Imputed `restaurant_rating` and `customer_age` with median (robust to skew and outliers).
- Flagged `is_high_value_order` via 1.5x IQR without dropping rows so high-value refund risk is preserved.
- `membership_level_code` maps `Basic < Silver < Gold` (alphabetical encoding would break order).
- No scaling inside `build_features` to avoid test-set leakage (full-data stats remain a known simplification).
"""
Path("docs/data_audit.md").write_text(data_audit, encoding="utf-8")

cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
lines = [
    "# EDA Findings",
    "",
    "## (a) Five-Number Summary & (b) 1.5x IQR Outliers",
    "| Column | Min | Q1 | Median | Q3 | Max | Outliers |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for col in cols:
    s = clean[col]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    out_cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    lines.append(f"| {col} | {s.min():.2f} | {q1:.2f} | {s.median():.2f} | {q3:.2f} | {s.max():.2f} | {out_cnt} |")

num = clean.select_dtypes(include="number")
if "refund_requested" in num.columns:
    corr = num.corr()["refund_requested"].drop("refund_requested")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)
    lines += ["", "## (c) Correlation with refund_requested"]
    lines += [f"- {k}: {v:.4f}" for k, v in corr.items()]

dedup = raw.drop_duplicates(keep="first")
for grp in ["city_tier", "payment_mode", "weather"]:
    if grp in dedup.columns and "refund_requested" in dedup.columns:
        rates = dedup.groupby(grp)["refund_requested"].mean()
        lines += ["", f"## (d) Refund Rate by {grp}"]
        lines += [f"- {k}: {v * 100:.2f}%" for k, v in rates.items()]

Path("docs/eda_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("DOCS OK")