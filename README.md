# Swiggy Care Copilot

Refund risk segmentation and predictive modeling pipeline on 4,000 processed orders.

* Data# Swiggy Care Copilot
* 
* Refund risk segmentation and predictive modeling pipeline on 4,000 processed orders.
* 
* \- Data \& Features: `src/data.py`, `src/features.py` -> `data/processed/orders\_features.csv`
* \- Segmentation \& Model: `src/models.py` -> `data/processed/orders\_segmented.csv`, `models/refund\_model.joblib`
* \- Model: LogisticRegression pipeline with StandardScaler + OneHotEncoder on `city\_tier` (ROC-AUC: 0.7987)
* 
* \## Run
* \- `python src\\data.py`
* \- `python src\\features.py`
* \- `python src\\models.py`
* \-

