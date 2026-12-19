# Swiggy Care Copilot

Refund risk segmentation and predictive modeling pipeline on 4,000 processed orders.

- **Data & Features**: `src/data.py`, `src/features.py` -> `data/processed/orders_features.csv`
- **Segmentation & Model**: `src/models.py` -> `data/processed/orders_segmented.csv`, `models/refund_model.joblib`
- **Model**: `LogisticRegression` pipeline with `StandardScaler` + `OneHotEncoder` on `city_tier` (ROC-AUC: 0.7987)

## Run
- `python src\data.py`
- `python src\features.py`
- `python src\models.py`
-
