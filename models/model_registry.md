# Model Registry

| Version | File | Data | Type | Params | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv | logreg | default baseline | 0.7599 | 0.3269 | 2026-12-20 |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv | rf_grid | {'clf__max_depth': 8, 'clf__min_samples_leaf': 3, 'clf__n_estimators': 300} | 0.7509 | 0.3718 | 2026-12-20 |
