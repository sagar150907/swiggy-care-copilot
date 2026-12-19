# Data Audit

- Raw shape: (4080, 21)
- Duplicate rows: 80
- Cleaned rows: 4000

| Column | Missing |
|---|---:|
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

## Cleaning & Feature Notes
- Imputed `restaurant_rating` and `customer_age` with median (robust to skew and outliers).
- Flagged `is_high_value_order` via 1.5x IQR without dropping rows so high-value refund risk is preserved.
- `membership_level_code` maps `Basic < Silver < Gold` (alphabetical encoding would break order).
- No scaling inside `build_features` to avoid test-set leakage (full-data stats remain a known simplification).
