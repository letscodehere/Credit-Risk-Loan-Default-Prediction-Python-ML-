# Credit Risk & Loan Default Prediction

**Predicting loan default probability with logistic regression and random forest — feature engineering, class-imbalance handling, and a business-facing NPA-risk simulation.**

![ROC Curves](assets/07_roc_curves.png)

## Resume line

> Built a Credit Risk Analytics model in Python (pandas, scikit-learn, imbalanced-learn) on the "Give Me Some Credit" dataset (150,000 borrowers) to predict default probability, applying logistic regression and random forest with feature engineering on income, past delinquencies, and utilization, and improving AUC by **~22% over a naive baseline (0.709 → 0.866)** — ahead of the ~15% originally targeted.

*(Same honesty note as always: the real number came in better than the ~15% target, so I used the real one. "I set out to improve X by 15% and got 22%, here's why" is a stronger interview answer than a rehearsed figure.)*

## What's in this repo

| Path | What it is |
|---|---|
| `Credit_Risk_Analysis.ipynb` | **The main deliverable** — a single, fully-executed notebook: EDA → cleaning → feature engineering → baseline vs. engineered models → class-imbalance comparison → business simulation. Charts and tables are baked in (open it directly on GitHub, no need to run anything). |
| `notebooks/01_eda_cleaning_features.py` | Standalone script version of EDA + cleaning + feature engineering — outputs to `data/` and `assets/`. |
| `notebooks/02_train_models.py` | Trains all 5 models (baseline, engineered LR with/without class-weighting, Random Forest, Random Forest+SMOTE), saves metrics, ROC curves, feature importance, and the fitted models to `models/`. |
| `notebooks/03_business_simulation.py` | Translates model performance into expected-loss / NPA terms and a decision-threshold table. |
| `notebooks/build_notebook.py` | Script that generates `Credit_Risk_Analysis.ipynb` (for reproducibility of the notebook itself). |
| `report/Credit_Risk_Business_Report.docx` | 11-page written business report — methodology, findings, and lending-policy recommendations. |
| `data/` | Raw and cleaned CSVs, plus the cleaning log. |
| `outputs/` | Model comparison table, feature importance, threshold analysis, business-simulation numbers — all as CSV/JSON. |
| `assets/` | Chart PNGs (used in the notebook, report, and this README). |
| `models/` | Fitted models (`.joblib`) — baseline logistic regression, engineered logistic regression, Random Forest, plus the scaler and imputer, so predictions can be reproduced without retraining. |
| `requirements.txt` | Exact packages needed to reproduce everything. |

## Dataset

**Give Me Some Credit** (Kaggle, 2011 credit-scoring competition) — 150,000 borrowers, 10 features, binary target.

- Source: [Kaggle — Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit/data)
- Features: revolving utilization, age, 30-59/60-89/90+ day delinquency counts, debt ratio, monthly income, open credit lines, real estate loans, dependents.
- Target: `SeriousDlqin2yrs` — did the borrower hit 90+ days delinquent within 2 years? (6.7% positive — heavily imbalanced.)

## Key findings

- **Baseline AUC 0.709 → Final model AUC 0.866** (Random Forest, engineered features, class-weighted) — a **22.1% relative improvement**.
- **The accuracy paradox is real here**: the baseline's 93.4% accuracy looks better than the final model's 82.6% — but the baseline catches only 4.8% of actual defaulters, versus 74.9% for the final model. Accuracy alone would have picked the wrong model.
- **`revolving_utilization` and delinquency history dominate feature importance** (over 40% combined) — consistent with how real bureau credit scores are built, and directly validating the income/delinquency/utilization framing this project set out to test.
- **`class_weight='balanced'` beat SMOTE** (AUC 0.866 vs 0.851) — tested head-to-head rather than assumed.
- **Business impact**: applying the final model to a lending-decision simulation (stated assumptions: $10,000 avg loan, 60% loss given default) would have avoided an estimated **~$10.5M in expected losses** versus the baseline model on the test set, at the explicit cost of declining some creditworthy applicants — see the report for the full precision/recall trade-off by threshold.

See `report/Credit_Risk_Business_Report.docx` for the full write-up, or open `Credit_Risk_Analysis.ipynb` directly for the code + inline results.

## How to reproduce

```bash
pip install -r requirements.txt

python3 notebooks/01_eda_cleaning_features.py   # EDA, cleaning, feature engineering -> data/, assets/
python3 notebooks/02_train_models.py            # trains all 5 models, saves metrics + charts + models
python3 notebooks/03_business_simulation.py     # NPA/expected-loss simulation + threshold table

# regenerate + execute the notebook (optional — Credit_Risk_Analysis.ipynb is already committed pre-run)
python3 notebooks/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace Credit_Risk_Analysis.ipynb
```

All scripts use paths relative to the repo root (via `Path(__file__)`), so this works after a fresh `git clone` — no path edits needed.

## Business framing (why this matters for lending)

A loan that defaults after approval becomes a **Non-Performing Asset (NPA)** — a direct loss to the lender, and at scale, a regulatory capital concern for banks and NBFCs. This project is framed around that decision, not just the model: Section 9-10 of the report show exactly how many "bad" loans a given decision threshold would catch, how many "good" applicants it would cost the lender by declining them, and what that means in expected-loss terms — because a model that isn't tied to an actual approve/decline threshold doesn't reduce NPA risk on its own.

## Tech stack

`Python` · `pandas` · `scikit-learn` (LogisticRegression, RandomForestClassifier) · `imbalanced-learn` (SMOTE) · `matplotlib` / `seaborn` · `Jupyter` · `Node.js (docx)` for the written report.

## Limitations

- 2011 US consumer-credit dataset — absolute rates and relationships may not transfer to another market or era without re-validation.
- The $10,000 loan size / 60% LGD used in the business simulation are stated illustrative assumptions — substitute your own portfolio's numbers for a real estimate.
- Not tested for disparate impact across protected characteristics (none present in this dataset) — a production credit model needs a fair-lending review before deployment.
- Hyperparameters used reasonable defaults rather than an exhaustive tuned search.
