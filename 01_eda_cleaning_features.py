"""
Credit Risk & Loan Default Prediction — EDA, Cleaning & Feature Engineering
=============================================================================
Dataset : "Give Me Some Credit" (Kaggle, 2011 credit-scoring competition)
Source  : https://www.kaggle.com/c/GiveMeSomeCredit/data
          (mirrored on GitHub for reproducible scripted download — see README)

150,000 borrowers, 10 predictor features + binary target (SeriousDlqin2yrs =
1 if the borrower experienced 90+ days delinquency within 2 years).

Run: python3 01_eda_cleaning_features.py
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # project root (parent of notebooks/)
RAW = BASE_DIR / "data" / "gmsc_raw.csv"
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
ASSETS = BASE_DIR / "assets"
for d in (DATA_DIR, OUT_DIR, ASSETS):
    os.makedirs(d, exist_ok=True)

NAVY, TEAL, GOLD, RED, GREY = "#1F3864", "#2E8B8B", "#D4A017", "#B23A48", "#8C96A0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.edgecolor": "#D9D9D9", "axes.grid": True,
    "grid.color": "#E8E8E8", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})

RENAME = {
    "SeriousDlqin2yrs": "default_flag",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90_plus",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

# ----------------------------------------------------------------------
# 1. LOAD
# ----------------------------------------------------------------------
df = pd.read_csv(RAW, index_col=0).rename(columns=RENAME)
raw_rows = len(df)
df.to_csv(f"{DATA_DIR}/credit_raw.csv", index=False)

log = []

# ----------------------------------------------------------------------
# 2. EDA — captured BEFORE cleaning so the report shows the real picture
# ----------------------------------------------------------------------
eda = {}
eda["shape"] = df.shape
eda["target_balance"] = df["default_flag"].value_counts().to_dict()
eda["target_rate_pct"] = round(df["default_flag"].mean() * 100, 2)
eda["missing"] = df.isna().sum().to_dict()
eda["missing_pct"] = (df.isna().mean() * 100).round(2).to_dict()
eda["duplicates"] = int(df.duplicated().sum())
eda["age_zero"] = int((df["age"] == 0).sum())
eda["util_gt_1"] = int((df["revolving_utilization"] > 1).sum())
eda["util_max_raw"] = float(df["revolving_utilization"].max())
eda["debtratio_gt_1"] = int((df["debt_ratio"] > 1).sum())
sentinel_98 = {c: int((df[c] == 98).sum()) for c in ["late_30_59", "late_60_89", "late_90_plus"]}
sentinel_96 = {c: int((df[c] == 96).sum()) for c in ["late_30_59", "late_60_89", "late_90_plus"]}
eda["sentinel_98"] = sentinel_98
eda["sentinel_96"] = sentinel_96

pd.Series(eda["target_balance"]).to_csv(f"{OUT_DIR}/target_balance.csv")

# --- Chart: class imbalance ---
fig, ax = plt.subplots(figsize=(5.5, 4.5))
counts = df["default_flag"].value_counts().sort_index()
bars = ax.bar(["No Default (0)", "Default (1)"], counts.values, color=[TEAL, RED])
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v/len(df)*100:.1f}%)",
            ha="center", va="bottom", fontsize=10)
ax.set_title("Class Imbalance: Default Flag", fontsize=13, fontweight="bold", color=NAVY, loc="left")
ax.set_ylabel("Borrowers")
fig.tight_layout()
fig.savefig(f"{ASSETS}/01_class_imbalance.png", dpi=160)
plt.close(fig)

# --- Chart: missingness ---
miss = df.isna().mean().sort_values(ascending=False)
miss = miss[miss > 0] * 100
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(miss.index, miss.values, color=GOLD)
for i, v in enumerate(miss.values):
    ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
ax.set_title("Missing Values by Feature", fontsize=13, fontweight="bold", color=NAVY, loc="left")
ax.set_xlabel("% missing")
fig.tight_layout()
fig.savefig(f"{ASSETS}/02_missing_values.png", dpi=160)
plt.close(fig)

# --- Chart: correlation heatmap (raw, numeric) ---
fig, ax = plt.subplots(figsize=(9, 7))
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
            cbar_kws={"shrink": 0.8}, annot_kws={"size": 8})
ax.set_title("Feature Correlation Matrix (raw)", fontsize=13, fontweight="bold", color=NAVY, loc="left")
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
fig.tight_layout()
fig.savefig(f"{ASSETS}/03_correlation_heatmap.png", dpi=160)
plt.close(fig)

# --- Chart: default rate by age band ---
df["_age_band_tmp"] = pd.cut(df["age"], bins=[0, 25, 35, 45, 55, 65, 120],
                              labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"])
age_default = df.groupby("_age_band_tmp", observed=True)["default_flag"].mean() * 100
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.bar(age_default.index.astype(str), age_default.values, color=NAVY)
ax.set_title("Default Rate by Age Band", fontsize=13, fontweight="bold", color=NAVY, loc="left")
ax.set_ylabel("Default Rate %")
fig.tight_layout()
fig.savefig(f"{ASSETS}/04_default_by_age.png", dpi=160)
plt.close(fig)
df = df.drop(columns=["_age_band_tmp"])

log.append(f"Raw rows: {raw_rows}; duplicates found: {eda['duplicates']}")
log.append(f"Target imbalance: {eda['target_rate_pct']}% default rate (highly imbalanced)")
log.append(f"Missing MonthlyIncome: {eda['missing']['monthly_income']} rows "
           f"({eda['missing_pct']['monthly_income']}%)")
log.append(f"Missing NumberOfDependents: {eda['missing']['dependents']} rows "
           f"({eda['missing_pct']['dependents']}%)")
log.append(f"age == 0 (invalid): {eda['age_zero']} row(s)")
log.append(f"RevolvingUtilization > 1 (should be a ratio): {eda['util_gt_1']} rows, "
           f"max observed = {eda['util_max_raw']:.0f}")
log.append(f"DebtRatio > 1: {eda['debtratio_gt_1']} rows (some legitimate, extreme values are not)")
log.append(f"Sentinel code 98 in delinquency counts (data-entry anomaly, treated as missing): {sentinel_98}")
log.append(f"Sentinel code 96 in delinquency counts (data-entry anomaly, treated as missing): {sentinel_96}")

# ----------------------------------------------------------------------
# 3. CLEANING
# ----------------------------------------------------------------------
before = len(df)
df = df.drop_duplicates()
log.append(f"Removed {before - len(df)} exact duplicate rows")

# 3.1 Drop the single row with age = 0 (unrecoverable data error)
df = df[df["age"] > 0].copy()
log.append("Dropped 1 row with age = 0 (invalid)")

# 3.2 Sentinel codes (96/98) in delinquency counters -> treat as missing, then
#     impute with the column median (robust to the extreme outliers this removes)
for c in ["late_30_59", "late_60_89", "late_90_plus"]:
    n_sentinel = df[c].isin([96, 98]).sum()
    med = df.loc[~df[c].isin([96, 98]), c].median()
    df[c] = df[c].where(~df[c].isin([96, 98]), med)
    log.append(f"'{c}': replaced {n_sentinel} sentinel (96/98) values with median ({med})")

# 3.3 Revolving utilization: winsorize at the 99.5th percentile (ratios above
#     ~2-3x are almost certainly data errors, not real over-limit behaviour)
cap = df["revolving_utilization"].quantile(0.995)
n_capped = (df["revolving_utilization"] > cap).sum()
df["revolving_utilization"] = df["revolving_utilization"].clip(upper=cap)
log.append(f"'revolving_utilization': winsorized {n_capped} rows above the 99.5th "
           f"percentile ({cap:.2f}) — raw max was {eda['util_max_raw']:.0f}")

# 3.4 Debt ratio: winsorize at the 99th percentile
cap_dr = df["debt_ratio"].quantile(0.99)
n_capped_dr = (df["debt_ratio"] > cap_dr).sum()
df["debt_ratio"] = df["debt_ratio"].clip(upper=cap_dr)
log.append(f"'debt_ratio': winsorized {n_capped_dr} rows above the 99th percentile ({cap_dr:.2f})")

# 3.5 Missing income -> flag + median imputation (missingness itself is kept
#     as a feature since it may correlate with self-employment / informal income)
df["monthly_income_missing"] = df["monthly_income"].isna().astype(int)
med_income = df["monthly_income"].median()
df["monthly_income"] = df["monthly_income"].fillna(med_income)
log.append(f"'monthly_income': added missing-value flag; imputed {eda['missing']['monthly_income']} "
           f"nulls with the median (${med_income:,.0f})")

# 3.6 Missing dependents -> impute with mode (0)
mode_dep = df["dependents"].mode().iloc[0]
df["dependents"] = df["dependents"].fillna(mode_dep)
log.append(f"'dependents': imputed {eda['missing']['dependents']} nulls with the mode ({mode_dep})")

with open(f"{DATA_DIR}/cleaning_log.txt", "w") as f:
    f.write("\n".join(f"- {line}" for line in log))

# ----------------------------------------------------------------------
# 4. FEATURE ENGINEERING  (income, delinquencies, utilization — per resume line)
# ----------------------------------------------------------------------
df["total_past_due"] = df["late_30_59"] + df["late_60_89"] + df["late_90_plus"]
df["has_delinquency"] = (df["total_past_due"] > 0).astype(int)
df["has_serious_delinquency"] = (df["late_90_plus"] > 0).astype(int)

df["income_band"] = pd.cut(
    df["monthly_income"], bins=[-1, 2000, 4000, 6000, 10000, np.inf],
    labels=["<2k", "2k-4k", "4k-6k", "6k-10k", "10k+"]
)
df["utilization_band"] = pd.cut(
    df["revolving_utilization"], bins=[-0.01, 0.1, 0.3, 0.6, 1.0, np.inf],
    labels=["0-10%", "10-30%", "30-60%", "60-100%", "100%+"]
)
df["log_income"] = np.log1p(df["monthly_income"])
df["log_debt_ratio"] = np.log1p(df["debt_ratio"])
df["credit_lines_per_dependent"] = df["open_credit_lines"] / (df["dependents"] + 1)
df["real_estate_ratio"] = df["real_estate_loans"] / (df["open_credit_lines"] + 1)
df["income_per_dependent"] = df["monthly_income"] / (df["dependents"] + 1)

df.to_csv(f"{DATA_DIR}/credit_cleaned.csv", index=False)

# --- Chart: default rate by utilization band & income band (business-relevant) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ub = df.groupby("utilization_band", observed=True)["default_flag"].mean() * 100
axes[0].bar(ub.index.astype(str), ub.values, color=RED)
axes[0].set_title("Default Rate by Utilization Band", fontsize=12, fontweight="bold", color=NAVY, loc="left")
axes[0].set_ylabel("Default Rate %")
ib = df.groupby("income_band", observed=True)["default_flag"].mean() * 100
axes[1].bar(ib.index.astype(str), ib.values, color=TEAL)
axes[1].set_title("Default Rate by Income Band", fontsize=12, fontweight="bold", color=NAVY, loc="left")
axes[1].set_ylabel("Default Rate %")
fig.tight_layout()
fig.savefig(f"{ASSETS}/05_default_by_band.png", dpi=160)
plt.close(fig)

# --- Chart: default rate by delinquency history ---
fig, ax = plt.subplots(figsize=(6, 4.2))
dd = df.groupby("total_past_due", observed=True)["default_flag"].mean() * 100
dd = dd[dd.index <= 10]  # trim long tail for readability
ax.plot(dd.index, dd.values, marker="o", color=NAVY, linewidth=2)
ax.set_title("Default Rate vs. Total Past-Due Incidents", fontsize=13, fontweight="bold", color=NAVY, loc="left")
ax.set_xlabel("Total past-due incidents (30-59 + 60-89 + 90+ days)")
ax.set_ylabel("Default Rate %")
fig.tight_layout()
fig.savefig(f"{ASSETS}/06_default_by_delinquency.png", dpi=160)
plt.close(fig)

print("EDA + cleaning + feature engineering complete.")
print(f"Final shape: {df.shape}")
print(f"Default rate after cleaning: {df['default_flag'].mean()*100:.2f}%")
