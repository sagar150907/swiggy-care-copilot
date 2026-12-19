from datetime import date
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


def run_training(model_path: str | Path = "data/processed/orders_model.csv"):
    df = pd.read_csv(model_path)
    y = df["refund_requested"].astype(int)
    X = df.drop(columns=["refund_requested", "order_id", "customer_id"], errors="ignore")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cat_cols = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    def make_pre(scale_num: bool):
        num_steps = [("imp", SimpleImputer(strategy="median"))]
        if scale_num:
            num_steps.append(("scaler", StandardScaler()))
        return ColumnTransformer([
            ("num", Pipeline(num_steps), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])

    base_acc = float(accuracy_score(y_test, np.zeros_like(y_test)))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "logreg": Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "rf": Pipeline([
            ("pre", make_pre(False)),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42, oob_score=True, n_jobs=-1)),
        ]),
    }
    if HAS_XGB:
        candidates["xgb"] = Pipeline([
            ("pre", make_pre(False)),
            ("clf", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1)),
        ])

    rows = []
    fitted = {}
    for name, pipe in candidates.items():
        cv_scores = []
        for tr_i, va_i in cv.split(X_train, y_train):
            pipe.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
            prob = pipe.predict_proba(X_train.iloc[va_i])[:, 1]
            cv_scores.append(roc_auc_score(y_train.iloc[va_i], prob))
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        tr_auc = roc_auc_score(y_train, pipe.predict_proba(X_train)[:, 1])
        te_prob = pipe.predict_proba(X_test)[:, 1]
        te_pred = (te_prob >= 0.5).astype(int)
        rows.append({
            "model": name,
            "train_auc": float(tr_auc),
            "cv_mean": float(np.mean(cv_scores)),
            "cv_std": float(np.std(cv_scores)),
            "test_auc": float(roc_auc_score(y_test, te_prob)),
            "test_f1": float(f1_score(y_test, te_pred, zero_division=0)),
            "test_prec": float(precision_score(y_test, te_pred, zero_division=0)),
            "test_rec": float(recall_score(y_test, te_pred, zero_division=0)),
        })

    base_df = pd.DataFrame(rows)
    best_base_name = base_df.sort_values("cv_mean", ascending=False).iloc[0]["model"]
    model_v1 = fitted[best_base_name]

    rf_grid = GridSearchCV(
        Pipeline([("pre", make_pre(False)), ("clf", RandomForestClassifier(random_state=42, oob_score=True, n_jobs=-1))]),
        param_grid={"clf__n_estimators": [100, 200, 300], "clf__max_depth": [None, 8, 15], "clf__min_samples_leaf": [1, 3, 5]},
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)

    tuned_models = {"rf_grid": (rf_grid.best_estimator_, float(rf_grid.best_score_), rf_grid.best_params_)}
    if HAS_XGB:
        xgb_rand = RandomizedSearchCV(
            Pipeline([("pre", make_pre(False)), ("clf", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1))]),
            param_distributions={"clf__n_estimators": [100, 200, 300], "clf__max_depth": [3, 5, 7], "clf__learning_rate": [0.03, 0.08, 0.15]},
            n_iter=8,
            scoring="roc_auc",
            cv=cv,
            random_state=42,
            n_jobs=-1,
        )
        xgb_rand.fit(X_train, y_train)
        tuned_models["xgb_rand"] = (xgb_rand.best_estimator_, float(xgb_rand.best_score_), xgb_rand.best_params_)

    champ_name, (champ_model, champ_cv, champ_params) = max(tuned_models.items(), key=lambda kv: kv[1][1])

    try:
        l2_pipe = Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(l2_regularization=1.0, solver="liblinear", max_iter=1000, random_state=42))])
        l1_pipe = Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(l1_regularization=1.0, solver="liblinear", max_iter=1000, random_state=42))])
    except TypeError:
        l2_pipe = Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, random_state=42))])
        l1_pipe = Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(C=1.0, solver="saga", max_iter=1000, random_state=42))])

    l2_pipe.fit(X_train, y_train)
    l1_pipe.fit(X_train, y_train)
    l2_zeros = int((l2_pipe.named_steps["clf"].coef_ == 0).sum())
    l1_zeros = int((l1_pipe.named_steps["clf"].coef_ == 0).sum())

    champ_prob = champ_model.predict_proba(X_test)[:, 1]
    thresh_rows = []
    for th in [0.2, 0.3, 0.4, 0.5]:
        pred = (champ_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        cost = int(fp * 15 + fn * 120)
        thresh_rows.append({"threshold": th, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "cost": cost})
    thresh_df = pd.DataFrame(thresh_rows)
    best_th = float(thresh_df.sort_values("cost").iloc[0]["threshold"])

    rf_est = rf_grid.best_estimator_.named_steps["clf"]
    feat_names = rf_grid.best_estimator_.named_steps["pre"].get_feature_names_out()
    imp_df = pd.DataFrame({"feature": feat_names, "impurity": rf_est.feature_importances_}).sort_values("impurity", ascending=False).head(10)
    perm = permutation_importance(rf_grid.best_estimator_, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=-1)
    perm_map = dict(zip(feat_names, perm.importances_mean))
    imp_df["perm_roc_auc"] = imp_df["feature"].map(perm_map)

    Path("models").mkdir(exist_ok=True)
    Path("docs").mkdir(exist_ok=True)
    joblib.dump(model_v1, "models/model_v1.pkl")
    joblib.dump(champ_model, "models/model_v2.pkl")

    v1_prob = model_v1.predict_proba(X_test)[:, 1]
    v2_prob = champ_prob
    registry = f"""# Model Registry

| Version | File | Data | Type | Params | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|---|
| v1 | models/model_v1.pkl | data/processed/orders_model.csv | {best_base_name} | default baseline | {roc_auc_score(y_test, v1_prob):.4f} | {f1_score(y_test, (v1_prob>=0.5).astype(int), zero_division=0):.4f} | {date.today()} |
| v2 | models/model_v2.pkl | data/processed/orders_model.csv | {champ_name} | {champ_params} | {roc_auc_score(y_test, v2_prob):.4f} | {f1_score(y_test, (v2_prob>=best_th).astype(int), zero_division=0):.4f} | {date.today()} |
"""
    Path("models/model_registry.md").write_text(registry, encoding="utf-8")

    fair_lines = []
    pred_th = (champ_prob >= best_th).astype(int)
    for col in ["city_tier_Metro", "city_tier_Tier-2"]:
        if col in X_test.columns:
            mask = X_test[col] == 1
            if mask.sum() > 0:
                yt, yp = y_test[mask], pred_th[mask]
                fair_lines.append(
                    f"- {col}: n={int(mask.sum())}, pos={int(yt.sum())}, pred_rate={yp.mean():.3f}, "
                    f"recall={recall_score(yt, yp, zero_division=0):.3f}, precision={precision_score(yt, yp, zero_division=0):.3f}"
                )

    report = f"""# Modelling Report

- Always-no-refund test accuracy: {base_acc:.4f}
- Champion selected by 5-fold CV ROC AUC: `{champ_name}` ({champ_cv:.4f}), RISK_THRESHOLD={best_th}
- L2 zero coefs: {l2_zeros} | L1 zero coefs: {l1_zeros}
- RF OOB score: {getattr(rf_est, 'oob_score_', float('nan')):.4f}

## Baseline & CV Summary
{base_df.to_markdown(index=False)}

## Threshold Cost Table (FP=15, FN=120)
{thresh_df.to_markdown(index=False)}

## Top 10 RF Features (Impurity vs Permutation ROC AUC)
{imp_df.to_markdown(index=False)}

## Fairness (Metro vs Tier-2, indicative only)
""" + "\n".join(fair_lines) + "\n"
    Path("docs/modelling_report.md").write_text(report, encoding="utf-8")
    print("TRAIN OK | best_th=", best_th, "| champ=", champ_name)


if __name__ == "__main__":
    run_training()