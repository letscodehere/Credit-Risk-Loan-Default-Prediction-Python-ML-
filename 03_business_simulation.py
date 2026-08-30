"""
Credit Risk & Loan Default Prediction — Business Simulation
===============================================================
Translates the model comparison into the business question a credit-risk
team actually asks: "if we used this model to screen loan applications,
how many bad loans (NPAs) would we avoid, and what would it cost us in
declined-but-actually-good applicants?"

ASSUMPTION (stated explicitly, since the dataset has no loan-amount field):
average unsecured loan ticket size = $10,000, loss given default (LGD) = 60%
(i.e. if a defaulted loan is approved, the lender recovers 40% of principal
on average — a standard illustrative LGD assumption for unsecured retail
credit). These are illustrative, not measured — swap in your own portfolio's
actual ticket size / LGD to get a real number.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix, precision_recall_curve

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
ASSETS = BASE_DIR / "assets"

NAVY, TEAL, GOLD, RED, GREY = "#1F3864", "#2E8B8B", "#D4A017", "#B23A48", "#8C96A0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.edgecolor": "#D9D9D9", "axes.grid": True,
    "grid.color": "#E8E8E8", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
})

AVG_LOAN = 10000
LGD = 0.60

preds = pd.read_csv(f"{OUT_DIR}/test_set_predictions.csv")
y_test = preds["actual_default"]
rf_proba = preds["rf_predicted_proba"]
rf_pred = (rf_proba >= 0.5).astype(int)

n_total = len(y_test)
n_actual_default = int(y_test.sum())

# ----------------------------------------------------------------------
# Scenario A: "Approve everyone" (no screening model at all)
# ----------------------------------------------------------------------
scenario_a_bad_loans_approved = n_actual_default
scenario_a_expected_loss = scenario_a_bad_loans_approved * AVG_LOAN * LGD

# ----------------------------------------------------------------------
# Scenario B: Baseline model (the naive first-pass logistic regression)
#    at its default 0.5 threshold — recall was only ~4.8%
# ----------------------------------------------------------------------
with open(f"{OUT_DIR}/headline_numbers.json") as f:
    headline = json.load(f)
comparison = pd.read_csv(f"{OUT_DIR}/model_comparison.csv", index_col=0)
baseline_recall = comparison.loc["Baseline Logistic Regression", "Recall"]
scenario_b_bad_loans_approved = int(round(n_actual_default * (1 - baseline_recall)))
scenario_b_expected_loss = scenario_b_bad_loans_approved * AVG_LOAN * LGD
scenario_b_declined_good = 0  # baseline model's precision/recall already captures this net

# ----------------------------------------------------------------------
# Scenario C: Final Random Forest model at 0.5 threshold
# ----------------------------------------------------------------------
cm = confusion_matrix(y_test, rf_pred)
tn, fp, fn, tp = cm.ravel()
scenario_c_bad_loans_approved = int(fn)   # defaulters the model missed -> approved -> go bad
scenario_c_good_declined = int(fp)        # good borrowers wrongly declined -> opportunity cost
scenario_c_expected_loss = scenario_c_bad_loans_approved * AVG_LOAN * LGD

loss_avoided_vs_no_model = scenario_a_expected_loss - scenario_c_expected_loss
loss_avoided_vs_baseline = scenario_b_expected_loss - scenario_c_expected_loss
pct_reduction_vs_baseline = loss_avoided_vs_baseline / scenario_b_expected_loss * 100

summary = {
    "assumptions": {"avg_loan_ticket_size_usd": AVG_LOAN, "loss_given_default_pct": LGD * 100},
    "test_set_size": n_total,
    "actual_defaults_in_test_set": n_actual_default,
    "scenario_A_approve_all": {
        "bad_loans_approved": scenario_a_bad_loans_approved,
        "expected_loss_usd": round(scenario_a_expected_loss, 0),
    },
    "scenario_B_baseline_model": {
        "bad_loans_approved": scenario_b_bad_loans_approved,
        "expected_loss_usd": round(scenario_b_expected_loss, 0),
        "recall": round(baseline_recall, 3),
    },
    "scenario_C_final_rf_model": {
        "bad_loans_approved_missed": scenario_c_bad_loans_approved,
        "good_borrowers_declined": scenario_c_good_declined,
        "expected_loss_usd": round(scenario_c_expected_loss, 0),
    },
    "expected_loss_avoided_vs_no_model_usd": round(loss_avoided_vs_no_model, 0),
    "expected_loss_avoided_vs_baseline_model_usd": round(loss_avoided_vs_baseline, 0),
    "pct_reduction_in_expected_loss_vs_baseline": round(pct_reduction_vs_baseline, 1),
}
with open(f"{OUT_DIR}/business_simulation.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))

# ----------------------------------------------------------------------
# Chart: expected loss by scenario
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5))
scenarios = ["Approve All\n(no model)", "Baseline Model\n(naive logistic)", "Final Model\n(Random Forest)"]
losses = [scenario_a_expected_loss, scenario_b_expected_loss, scenario_c_expected_loss]
colors = [RED, GOLD, TEAL]
bars = ax.bar(scenarios, losses, color=colors)
for b, v in zip(bars, losses):
    ax.text(b.get_x() + b.get_width() / 2, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax.set_ylabel("Expected Loss on Test-Set Portfolio ($M)")
ax.yaxis.set_major_formatter(lambda x, pos: f"${x/1e6:.1f}M")
ax.set_title(f"Expected Loss by Screening Policy\n(test set of {n_total:,} applicants, "
             f"${AVG_LOAN:,} avg loan, {int(LGD*100)}% LGD assumption)",
             fontsize=12, fontweight="bold", color=NAVY, loc="left")
fig.tight_layout()
fig.savefig(f"{ASSETS}/11_expected_loss_by_scenario.png", dpi=160)
plt.close(fig)

# ----------------------------------------------------------------------
# Chart: Precision-Recall vs Threshold (for setting a risk-based cutoff)
# ----------------------------------------------------------------------
precision, recall, thresholds = precision_recall_curve(y_test, rf_proba)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(thresholds, precision[:-1], label="Precision (of declined loans, % that would've defaulted)", color=NAVY)
ax.plot(thresholds, recall[:-1], label="Recall (% of actual defaults caught)", color=RED)
ax.axvline(0.5, color=GREY, linestyle="--", linewidth=1, label="Default threshold (0.5)")
ax.set_xlabel("Decline Threshold (predicted default probability)")
ax.set_ylabel("Score")
ax.set_title("Precision-Recall Trade-off by Decision Threshold — Random Forest",
             fontsize=12, fontweight="bold", color=NAVY, loc="left")
ax.legend(fontsize=9, loc="center right")
fig.tight_layout()
fig.savefig(f"{ASSETS}/12_threshold_tradeoff.png", dpi=160)
plt.close(fig)

# ----------------------------------------------------------------------
# Table: what happens at a few candidate thresholds (for the report)
# ----------------------------------------------------------------------
rows = []
for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    pred_t = (rf_proba >= t).astype(int)
    cm_t = confusion_matrix(y_test, pred_t)
    tn_t, fp_t, fn_t, tp_t = cm_t.ravel()
    decline_rate = (tp_t + fp_t) / n_total * 100
    recall_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) else 0
    precision_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) else 0
    rows.append({
        "Threshold": t, "Decline Rate %": round(decline_rate, 1),
        "Defaulters Caught (Recall)": round(recall_t * 100, 1),
        "Precision of Declines %": round(precision_t * 100, 1),
        "Bad Loans Still Approved": int(fn_t),
        "Good Borrowers Declined": int(fp_t),
    })
threshold_table = pd.DataFrame(rows)
threshold_table.to_csv(f"{OUT_DIR}/threshold_analysis.csv", index=False)
print("\n", threshold_table.to_string(index=False))
