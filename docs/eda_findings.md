# EDA Findings

## (a) Five-Number Summary & (b) 1.5x IQR Outliers
| Column | Min | Q1 | Median | Q3 | Max | Outliers |
|---|---:|---:|---:|---:|---:|---:|
| order_value_inr | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 | 410 |
| delivery_distance_km | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 | 105 |
| actual_delivery_min | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 | 105 |
| restaurant_rating | 2.50 | 3.80 | 4.10 | 4.40 | 5.00 | 23 |

## (c) Correlation with refund_requested
- actual_delivery_min: 0.3323
- restaurant_rating: -0.1200
- order_hour: 0.0784
- items_count: 0.0503
- avg_order_value_inr: 0.0366
- orders_last_90d: -0.0364
- customer_tenure_days: -0.0175
- delivery_distance_km: 0.0161
- promised_eta_min: 0.0143
- customer_age: -0.0072
- order_value_inr: 0.0032

## (d) Refund Rate by city_tier
- Metro: 10.05%
- Tier-2: 13.10%

## (d) Refund Rate by payment_mode
- Card: 10.77%
- Cash on Delivery: 12.10%
- UPI: 10.06%
- Wallet: 11.33%

## (d) Refund Rate by weather
- Clear: 9.72%
- Rain: 14.68%
