"""
Credit Risk & Loan Default Prediction — Model Training & Evaluation
=====================================================================
Compares:
  1. BASELINE  : Logistic Regression, raw features only, no imbalance handling
                 (median-imputed, no engineering, no scaling) — the naive
                 "first model you'd try" benchmark the resume line improves on.
  2. LOGISTIC (ENGINEERED) : Logistic Regression on the full engineered
                 feature set, scaled, class_weight='balanced'.
  3. RANDOM FOREST : on the same engineered feature set, class_weight='balanced'.
  4. RANDOM FOREST + SMOTE : oversampling comparison, for the class-imbalance
                 section of the report.

All models are evaluated on the same held-out test set (stratified 75/25 split)
so AUC/accuracy/recall are directly comparable.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import joblib
import os
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, roc_curve, accuracy_score, recall_score, precision_score,
    f1_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
ASSETS = BASE_DIR / "assets"
MODELS = BASE_DIR / "models"
os.makedirs(MODELS, exist_ok=True)

NAVY, TEAL, GOLD, RED, GREY = "#1F3864", "#2E8B8B", "#D4A017", "#B23A48", "#8C96A0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.edgecolor": "#D9D9D9", "axes.grid": True,
    "grid.color": "#E8E8E8", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})

RANDOM_STATE = 42

raw = pd.read_csv(f"{DATA_DIR}/credit_raw.csv")
clean = pd.read_csv(f"{DATA_DIR}/credit_cleaned.csv")

RAW_FEATURES = [
    "revolving_utilization", "age", "late_30_59", "debt_ratio", "monthly_income",
    "open_credit_lines", "late_90_plus", "real_estate_loans", "late_60_89", "dependents",
]
ENGINEERED_FEATURES = RAW_FEATURES + [
    "total_past_due", "has_delinquency", "has_serious_delinquency", "log_income",
    "log_debt_ratio", "credit_lines_per_dependent", "real_estate_ratio",
    "income_per_dependent", "monthly_income_missing",
]

y_raw = raw["default_flag"]
y_clean = clean["default_flag"]

# ----------------------------------------------------------------------
# 1. BASELINE — raw data, raw features, simple median imputation, no scaling,
#    no class-imbalance handling. This is deliberately the "quick first pass".
# ----------------------------------------------------------------------
X_raw = raw[RAW_FEATURES].copy()
imputer = SimpleImputer(strategy="median")
X_raw_imputed = pd.DataFrame(imputer.fit_transform(X_raw), columns=RAW_FEATURES)

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_raw_imputed, y_raw, test_size=0.25, stratify=y_raw, random_state=RANDOM_STATE
)
baseline_model = LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
baseline_model.fit(Xr_train, yr_train)
baseline_proba = baseline_model.predict_proba(Xr_test)[:, 1]
baseline_pred = baseline_model.predict(Xr_test)

baseline_metrics = {
    "AUC": roc_auc_score(yr_test, baseline_proba),
    "Accuracy": accuracy_score(yr_test, baseline_pred),
    "Precision": precision_score(yr_test, baseline_pred, zero_division=0),
    "Recall": recall_score(yr_test, baseline_pred, zero_division=0),
    "F1": f1_score(yr_test, baseline_pred, zero_division=0),
}
print("BASELINE (raw features, no imbalance handling):", baseline_metrics)

# ----------------------------------------------------------------------
# 2. ENGINEERED LOGISTIC REGRESSION — cleaned + engineered features, scaled,
#    class_weight='balanced' to address the 93/7 imbalance.
# ----------------------------------------------------------------------
X_eng = clean[ENGINEERED_FEATURES].copy()
X_train, X_test, y_train, y_test = train_test_split(
    X_eng, y_clean, test_size=0.25, stratify=y_clean, random_state=RANDOM_STATE
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg_model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)
logreg_model.fit(X_train_scaled, y_train)
logreg_proba = logreg_model.predict_proba(X_test_scaled)[:, 1]
logreg_pred = logreg_model.predict(X_test_scaled)

logreg_metrics = {
    "AUC": roc_auc_score(y_test, logreg_proba),
    "Accuracy": accuracy_score(y_test, logreg_pred),
    "Precision": precision_score(y_test, logreg_pred, zero_division=0),
    "Recall": recall_score(y_test, logreg_pred, zero_division=0),
    "F1": f1_score(y_test, logreg_pred, zero_division=0),
}
print("LOGISTIC (engineered + balanced):", logreg_metrics)

# ----------------------------------------------------------------------
# 3. RANDOM FOREST — same engineered features, class_weight='balanced'
# ----------------------------------------------------------------------
rf_model = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=25,
    class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
)
rf_model.fit(X_train, y_train)  # tree models don't need scaling
rf_proba = rf_model.predict_proba(X_test)[:, 1]
rf_pred = rf_model.predict(X_test)

rf_metrics = {
    "AUC": roc_auc_score(y_test, rf_proba),
    "Accuracy": accuracy_score(y_test, rf_pred),
    "Precision": precision_score(y_test, rf_pred, zero_division=0),
    "Recall": recall_score(y_test, rf_pred, zero_division=0),
    "F1": f1_score(y_test, rf_pred, zero_division=0),
}
print("RANDOM FOREST (engineered + balanced):", rf_metrics)

# ----------------------------------------------------------------------
# 4. RANDOM FOREST + SMOTE — oversampling comparison (class-imbalance section)
# ----------------------------------------------------------------------
smote = SMOTE(random_state=RANDOM_STATE)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

rf_smote_model = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=25,
    random_state=RANDOM_STATE, n_jobs=-1
)
rf_smote_model.fit(X_train_smote, y_train_smote)
rf_smote_proba = rf_smote_model.predict_proba(X_test)[:, 1]
rf_smote_pred = rf_smote_model.predict(X_test)

rf_smote_metrics = {
    "AUC": roc_auc_score(y_test, rf_smote_proba),
    "Accuracy": accuracy_score(y_test, rf_smote_pred),
    "Precision": precision_score(y_test, rf_smote_pred, zero_division=0),
    "Recall": recall_score(y_test, rf_smote_pred, zero_division=0),
    "F1": f1_score(y_test, rf_smote_pred, zero_division=0),
}
print("RANDOM FOREST + SMOTE (engineered):", rf_smote_metrics)

# ----------------------------------------------------------------------
# 5. LOGISTIC REGRESSION, ENGINEERED FEATURES, NO IMBALANCE HANDLING
#    (isolates how much of the improvement is feature engineering vs.
#    class-imbalance handling — important for an honest report)
# ----------------------------------------------------------------------
logreg_noweight = LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
logreg_noweight.fit(X_train_scaled, y_train)
logreg_nw_proba = logreg_noweight.predict_proba(X_test_scaled)[:, 1]
logreg_nw_pred = logreg_noweight.predict(X_test_scaled)
logreg_nw_metrics = {
    "AUC": roc_auc_score(y_test, logreg_nw_proba),
    "Accuracy": accuracy_score(y_test, logreg_nw_pred),
    "Precision": precision_score(y_test, logreg_nw_pred, zero_division=0),
    "Recall": recall_score(y_test, logreg_nw_pred, zero_division=0),
    "F1": f1_score(y_test, logreg_nw_pred, zero_division=0),
}
print("LOGISTIC (engineered, NO class-weighting):", logreg_nw_metrics)

# ----------------------------------------------------------------------
# 6. SAVE COMPARISON TABLE
# ----------------------------------------------------------------------
comparison = pd.DataFrame({
    "Baseline Logistic Regression": baseline_metrics,
    "Logistic Regression (engineered, no class-weight)": logreg_nw_metrics,
    "Logistic Regression (engineered + balanced)": logreg_metrics,
    "Random Forest (engineered + balanced)": rf_metrics,
    "Random Forest + SMOTE (engineered)": rf_smote_metrics,
}).T
comparison = comparison.round(4)
comparison["AUC Improvement vs Baseline"] = (
    (comparison["AUC"] - baseline_metrics["AUC"]) / baseline_metrics["AUC"] * 100
).round(1)
comparison.to_csv(f"{OUT_DIR}/model_comparison.csv")
print("\n", comparison.to_string())

best_model_name = comparison["AUC"].idxmax()
best_auc_improvement = comparison.loc[best_model_name, "AUC Improvement vs Baseline"]
with open(f"{OUT_DIR}/headline_numbers.json", "w") as f:
    json.dump({
        "baseline_auc": round(baseline_metrics["AUC"], 4),
        "best_model": best_model_name,
        "best_auc": round(comparison.loc[best_model_name, "AUC"], 4),
        "best_auc_improvement_pct": float(best_auc_improvement),
        "rf_auc": round(rf_metrics["AUC"], 4),
        "rf_auc_improvement_pct": float(comparison.loc["Random Forest (engineered + balanced)", "AUC Improvement vs Baseline"]),
        "logreg_auc": round(logreg_metrics["AUC"], 4),
        "logreg_auc_improvement_pct": float(comparison.loc["Logistic Regression (engineered + balanced)", "AUC Improvement vs Baseline"]),
    }, f, indent=2)

# ----------------------------------------------------------------------
# 7. CHARTS — ROC curves, confusion matrices, feature importance
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6.5))
for name, proba, color in [
    ("Baseline Logistic Regression", baseline_proba, GREY),
    ("Logistic Regression (engineered)", logreg_proba, TEAL),
    ("Random Forest (engineered)", rf_proba, NAVY),
]:
    y_true = yr_test if name.startswith("Baseline") else y_test
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc_val = roc_auc_score(y_true, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})",
            color=color, linewidth=2.2 if "Forest" in name else 1.8)
ax.plot([0, 1], [0, 1], linestyle="--", color="#CCCCCC", linewidth=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison", fontsize=13, fontweight="bold", color=NAVY, loc="left")
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(f"{ASSETS}/07_roc_curves.png", dpi=160)
plt.close(fig)

# Confusion matrix — Random Forest (final model)
cm = confusion_matrix(y_test, rf_pred)
fig, ax = plt.subplots(figsize=(5, 4.5))
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                fontsize=13, color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["No Default", "Default"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["No Default", "Default"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — Random Forest", fontsize=13, fontweight="bold", color=NAVY, loc="left")
fig.tight_layout()
fig.savefig(f"{ASSETS}/08_confusion_matrix_rf.png", dpi=160)
plt.close(fig)

# Feature importance — Random Forest
importances = pd.Series(rf_model.feature_importances_, index=ENGINEERED_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
colors = [RED if v in ["total_past_due", "has_serious_delinquency", "late_90_plus",
                        "revolving_utilization", "log_income"] else TEAL for v in importances.index]
ax.barh(importances.index, importances.values, color=colors)
ax.set_title("Feature Importance — Random Forest", fontsize=13, fontweight="bold", color=NAVY, loc="left")
ax.set_xlabel("Importance")
fig.tight_layout()
fig.savefig(f"{ASSETS}/09_feature_importance_rf.png", dpi=160)
plt.close(fig)
importances.sort_values(ascending=False).to_csv(f"{OUT_DIR}/feature_importance_rf.csv")

# Logistic regression coefficients (standardized, so directly comparable)
coefs = pd.Series(logreg_model.coef_[0], index=ENGINEERED_FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 6))
colors = [RED if v < 0 else TEAL for v in coefs.values]
ax.barh(coefs.index, coefs.values, color=colors)
ax.axvline(0, color="#444", linewidth=0.8)
ax.set_title("Logistic Regression Coefficients (standardized)", fontsize=13, fontweight="bold", color=NAVY, loc="left")
fig.tight_layout()
fig.savefig(f"{ASSETS}/10_logreg_coefficients.png", dpi=160)
plt.close(fig)
coefs.sort_values(ascending=False).to_csv(f"{OUT_DIR}/logreg_coefficients.csv")

# ----------------------------------------------------------------------
# 8. Save models + test set predictions (for the business simulation script)
# ----------------------------------------------------------------------
joblib.dump(baseline_model, f"{MODELS}/baseline_logreg.joblib")
joblib.dump(logreg_model, f"{MODELS}/logreg_engineered.joblib")
joblib.dump(rf_model, f"{MODELS}/random_forest_engineered.joblib")
joblib.dump(scaler, f"{MODELS}/scaler.joblib")
joblib.dump(imputer, f"{MODELS}/median_imputer.joblib")

test_predictions = X_test.copy()
test_predictions["actual_default"] = y_test.values
test_predictions["rf_predicted_proba"] = rf_proba
test_predictions["logreg_predicted_proba"] = logreg_proba
test_predictions.to_csv(f"{OUT_DIR}/test_set_predictions.csv", index=False)

print("\nModels, metrics, and charts saved.")
print(f"\nHeadline: best model = {best_model_name}, AUC improvement over baseline = {best_auc_improvement}%")
