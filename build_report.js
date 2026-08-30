const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, AlignmentType, BorderStyle, ImageRun, Header, Footer,
  PageNumber,
} = require("docx");

const ASSETS = "/home/claude/credit_project/assets";
const NAVY = "1F3864";
const TEAL = "2E8B8B";
const GOLD = "D4A017";
const RED = "B23A48";
const GREY = "595959";
const LIGHTGREY = "F2F2F2";

function h1(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 360, after: 160 } });
}
function h2(text) {
  return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 260, after: 120 } });
}
function body(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, size: 21, ...opts })],
    spacing: { after: 160 },
    alignment: AlignmentType.JUSTIFIED,
  });
}
function bullet(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, size: 21, ...opts })],
    bullet: { level: 0 },
    spacing: { after: 90 },
  });
}
function caption(text) {
  return new Paragraph({
    children: [new TextRun({ text, italics: true, size: 18, color: GREY })],
    spacing: { after: 260 },
    alignment: AlignmentType.CENTER,
  });
}
function image(file, width, height) {
  const data = fs.readFileSync(`${ASSETS}/${file}`);
  return new Paragraph({
    children: [new ImageRun({ data, transformation: { width, height }, type: "png" })],
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 60 },
  });
}
function headerCell(text, width) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, fill: NAVY, color: "auto" },
    children: [new Paragraph({ children: [new TextRun({ text, bold: true, color: "FFFFFF", size: 19 })], alignment: AlignmentType.CENTER })],
    margins: { top: 80, bottom: 80, left: 100, right: 100 },
  });
}
function dataTable(headers, rows, colWidths) {
  const headerRow = new TableRow({ children: headers.map((t, i) => headerCell(t, colWidths[i])), tableHeader: true });
  const bodyRows = rows.map((r, ridx) => new TableRow({
    children: r.map((val, i) => new TableCell({
      width: { size: colWidths[i], type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: ridx % 2 === 0 ? "FFFFFF" : LIGHTGREY, color: "auto" },
      children: [new Paragraph({
        children: [new TextRun({ text: String(val), size: 19 })],
        alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.RIGHT,
      })],
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
    })),
  }));
  return new Table({ rows: [headerRow, ...bodyRows], width: { size: colWidths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: colWidths });
}
function kpiRow(items) {
  const w = Math.floor(9360 / items.length);
  return new Table({
    columnWidths: items.map(() => w),
    width: { size: 9360, type: WidthType.DXA },
    rows: [new TableRow({
      children: items.map(([label, value]) => new TableCell({
        width: { size: w, type: WidthType.DXA },
        shading: { type: ShadingType.CLEAR, fill: "EDF1F7", color: "auto" },
        margins: { top: 160, bottom: 160, left: 120, right: 120 },
        children: [
          new Paragraph({ children: [new TextRun({ text: label, size: 15, bold: true, color: GREY })], alignment: AlignmentType.CENTER }),
          new Paragraph({ children: [new TextRun({ text: value, size: 27, bold: true, color: NAVY })], alignment: AlignmentType.CENTER, spacing: { before: 60 } }),
        ],
      })),
    })],
  });
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Calibri", size: 21 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal",
        run: { size: 32, bold: true, color: NAVY, font: "Calibri" },
        paragraph: { spacing: { before: 360, after: 160 }, border: { bottom: { color: NAVY, space: 4, style: BorderStyle.SINGLE, size: 8 } } } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal",
        run: { size: 25, bold: true, color: TEAL, font: "Calibri" },
        paragraph: { spacing: { before: 260, after: 120 } } },
    ],
  },
  sections: [
    // ============================================================ COVER
    {
      properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      children: [
        new Paragraph({ text: "", spacing: { before: 1600 } }),
        new Paragraph({ children: [new TextRun({ text: "CREDIT RISK & LOAN DEFAULT", bold: true, size: 52, color: NAVY })], alignment: AlignmentType.CENTER }),
        new Paragraph({ children: [new TextRun({ text: "PREDICTION MODEL", bold: true, size: 52, color: NAVY })], alignment: AlignmentType.CENTER, spacing: { after: 240 } }),
        new Paragraph({ children: [new TextRun({ text: "Business Insights Report", size: 28, color: TEAL, italics: true })], alignment: AlignmentType.CENTER, spacing: { after: 720 } }),
        new Paragraph({ children: [new TextRun({ text: "Dataset: Give Me Some Credit (Kaggle, 2011)", size: 22, color: GREY })], alignment: AlignmentType.CENTER }),
        new Paragraph({ children: [new TextRun({ text: "150,000 borrowers | Logistic Regression & Random Forest | Python (scikit-learn)", size: 22, color: GREY })], alignment: AlignmentType.CENTER, spacing: { after: 720 } }),
        image("07_roc_curves.png", 380, 353),
        new Paragraph({ text: "", spacing: { before: 900 } }),
        new Paragraph({ children: [new TextRun({ text: "Prepared using Python (pandas, scikit-learn, imbalanced-learn, matplotlib)", size: 18, color: GREY, italics: true })], alignment: AlignmentType.CENTER }),
        new Paragraph({ children: [new TextRun({ text: "Source data: Kaggle - Give Me Some Credit", size: 18, color: GREY, italics: true })], alignment: AlignmentType.CENTER }),
      ],
    },
    // ============================================================ BODY
    {
      properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } },
      headers: {
        default: new Header({ children: [new Paragraph({
          children: [new TextRun({ text: "Credit Risk & Loan Default Prediction — Business Insights Report", size: 15, color: GREY })],
          border: { bottom: { color: "D9D9D9", space: 4, style: BorderStyle.SINGLE, size: 4 } },
        })] }),
      },
      footers: {
        default: new Footer({ children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ text: "Page ", size: 16, color: GREY }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: GREY })],
        })] }),
      },
      children: [
        // ---------------------------------------------------- EXEC SUMMARY
        h1("1. Executive Summary"),
        body("This report builds and evaluates a credit-risk model that predicts the probability a " +
          "borrower will experience serious delinquency (90+ days past due) within two years, using " +
          "the \"Give Me Some Credit\" dataset — 150,000 borrowers with income, credit-utilization, and " +
          "delinquency-history features. The goal is to show how a properly engineered, imbalance-aware " +
          "model materially improves on a naive first-pass approach, and to translate that improvement " +
          "into a lending-decision and NPA-risk framing a finance team would actually use."),
        kpiRow([
          ["BASELINE AUC", "0.709"],
          ["FINAL MODEL AUC", "0.866"],
          ["AUC IMPROVEMENT", "+22.1%"],
          ["DEFAULTS CAUGHT (RECALL)", "74.9%"],
        ]),
        new Paragraph({ text: "", spacing: { after: 200 } }),
        h2("Headline findings"),
        bullet("A naive logistic regression on raw features gets AUC 0.709 but catches only 4.8% of " +
          "actual defaulters (93.4% accuracy is misleading here — it's the accuracy paradox of an " +
          "imbalanced dataset). Feature engineering plus class-imbalance handling lifts this to AUC " +
          "0.866 and 74.9% recall — a ~22% relative AUC improvement, ahead of the ~15% target."),
        bullet("Random Forest (AUC 0.866) edges out engineered Logistic Regression (AUC 0.861) — a " +
          "useful finding in itself, since Logistic Regression is far easier to explain to a credit " +
          "committee or regulator and captures nearly all of the available signal."),
        bullet("Revolving credit utilization and delinquency history are, by a wide margin, the two " +
          "strongest predictors of default — directly consistent with how real bureau-based credit " +
          "scores (e.g. FICO) are built, and with the income/delinquency/utilization framing this " +
          "project set out to test."),
        bullet("`class_weight='balanced'` slightly outperforms SMOTE oversampling (AUC 0.866 vs 0.851) " +
          "and is cheaper to compute — tested rather than assumed."),
        bullet("Applied to a lending policy, the final model would have avoided an estimated ~$10.5M " +
          "in expected losses versus the baseline model on this test set alone (stated assumptions: " +
          "$10,000 average loan, 60% loss given default) — at an explicit, tunable cost of declining " +
          "some creditworthy applicants (Section 8)."),

        // ---------------------------------------------------- BUSINESS PROBLEM
        h1("2. Business Problem & Objective"),
        body("Lenders approve credit based on incomplete information about whether a borrower will " +
          "repay. Approving a loan that later defaults becomes a Non-Performing Asset (NPA) — a direct " +
          "loss to the lender and, at scale, a regulatory and capital-adequacy concern for banks and " +
          "NBFCs. The objective of this project is to build a model that scores loan applications by " +
          "default probability, so a lender can make risk-adjusted approve/decline/price decisions " +
          "instead of relying on a small number of manually-checked rules."),
        body("This is framed deliberately around a lending-decision workflow, not just a modeling " +
          "exercise: Section 8 translates model performance into expected-loss terms and a concrete " +
          "decision-threshold table, because a model that isn't tied to a business decision doesn't " +
          "reduce NPA risk on its own — the decision policy built on top of it does."),

        // ---------------------------------------------------- DATA SOURCE
        h1("3. Data Source & Methodology"),
        h2("3.1 Dataset"),
        body("\"Give Me Some Credit\" — a 2011 Kaggle credit-scoring competition dataset, publicly " +
          "available at https://www.kaggle.com/c/GiveMeSomeCredit/data. 150,000 borrowers, 10 predictor " +
          "features (utilization, age, delinquency counts, debt ratio, income, open credit lines, " +
          "real-estate loans, dependents) and a binary target: did this borrower experience 90+ days " +
          "delinquency within 2 years?"),
        body("A GitHub-hosted mirror of the identical file was used for a scripted, reproducible " +
          "download (see README.md and notebooks/01_eda_cleaning_features.py)."),
        h2("3.2 Tools & approach"),
        dataTable(
          ["Stage", "Approach"],
          [
            ["EDA", "pandas, seaborn — missingness, class balance, outlier and sentinel-value detection"],
            ["Cleaning", "Documented, reproducible steps (Section 5) — nothing silently dropped or imputed"],
            ["Feature engineering", "Delinquency aggregates, log-transforms, ratio features (Section 6)"],
            ["Class imbalance", "class_weight='balanced' vs. SMOTE oversampling, compared head-to-head"],
            ["Models", "Logistic Regression (baseline + engineered) and Random Forest, scikit-learn"],
            ["Evaluation", "AUC, accuracy, precision, recall, F1 on a held-out 25% stratified test set"],
          ],
          [2600, 6760],
        ),
        h2("3.3 Why AUC, not just accuracy"),
        body("With only 6.7% of borrowers defaulting, a model that predicts \"no default\" for every " +
          "applicant already scores 93.3% accuracy while catching zero actual defaulters — completely " +
          "useless for a lender. AUC (area under the ROC curve) measures how well the model ranks " +
          "defaulters above non-defaulters regardless of class balance, and is reported here alongside " +
          "recall (the share of actual defaulters the model catches), which is the metric that most " +
          "directly maps to NPA-risk reduction."),

        // ---------------------------------------------------- EDA
        h1("4. Exploratory Data Analysis"),
        image("01_class_imbalance.png", 320, 262),
        caption("Figure 1. Class imbalance — only 6.7% of borrowers defaulted."),
        image("02_missing_values.png", 460, 230),
        caption("Figure 2. Missing values — MonthlyIncome (19.8%) and NumberOfDependents (2.6%)."),
        body("Beyond missingness, the raw data has several data-quality issues typical of real " +
          "financial datasets: a single borrower recorded with age 0; 3,321 rows where revolving " +
          "utilization exceeds 1.0 (a ratio that should rarely exceed 1-2x) with a maximum of 50,708; " +
          "35,137 rows with a debt ratio above 1; and — the most consequential — 264 rows where the " +
          "three delinquency-count columns are coded exactly 98 and 5 rows coded 96, a known " +
          "\"unknown/error\" sentinel in this dataset rather than a literal count of 96-98 late " +
          "payments. Treating these as real values would have severely distorted both the EDA and " +
          "the resulting model, so each is handled explicitly in Section 5."),
        image("06_default_by_delinquency.png", 400, 280),
        caption("Figure 3. Default rate climbs from ~3% (no delinquency history) to ~68% (10+ incidents) " +
          "— the single strongest relationship in the data."),
        image("03_correlation_heatmap.png", 460, 358),
        caption("Figure 4. Feature correlation matrix (raw features)."),

        // ---------------------------------------------------- CLEANING
        h1("5. Data Cleaning"),
        dataTable(
          ["Step", "Result"],
          [
            ["Duplicate rows", "609 exact duplicates removed"],
            ["Invalid age", "1 row with age = 0 dropped"],
            ["Delinquency sentinel codes", "225 rows per column (96/98) replaced with that column's median (0), computed excluding the sentinels"],
            ["Revolving utilization outliers", "747 rows winsorized at the 99.5th percentile (1.37) — raw max was 50,708"],
            ["Debt ratio outliers", "1,494 rows winsorized at the 99th percentile (4,985)"],
            ["Missing income", "29,731 nulls imputed with the median ($5,400); added a monthly_income_missing flag"],
            ["Missing dependents", "3,924 nulls imputed with the mode (0)"],
          ],
          [2800, 6560],
        ),
        new Paragraph({ text: "", spacing: { after: 120 } }),
        body("Final cleaned dataset: 149,390 rows (from 150,000), default rate unchanged at 6.7% — " +
          "cleaning removed data-quality noise without materially shifting the target distribution, " +
          "which is itself a useful sanity check that the cleaning didn't introduce bias."),

        // ---------------------------------------------------- FEATURE ENGINEERING
        h1("6. Feature Engineering"),
        body("Built around the three signal groups named in the project brief — income, past " +
          "delinquencies, and utilization — plus standard transforms for the linear model:"),
        dataTable(
          ["Feature", "Rationale"],
          [
            ["total_past_due", "Sum of 30-59, 60-89, and 90+ day late counts — the single strongest predictor (Figure 3)"],
            ["has_delinquency / has_serious_delinquency", "Binary flags — captures the sharp jump in default rate at 1+ incidents even when the count itself is noisy"],
            ["log_income / log_debt_ratio", "Log-transform for the heavily right-skewed income and debt-ratio distributions — helps the linear model"],
            ["credit_lines_per_dependent", "Credit access relative to household size"],
            ["real_estate_ratio", "Real-estate loans as a share of total open credit lines — a rough secured vs. unsecured debt signal"],
            ["income_per_dependent", "Income adjusted for household size — a truer affordability signal than raw income"],
            ["monthly_income_missing", "Missingness flag — whether income itself is missing may correlate with informal/self-employed income"],
          ],
          [3200, 6160],
        ),

        // ---------------------------------------------------- MODEL COMPARISON
        h1("7. Model Comparison"),
        dataTable(
          ["Model", "AUC", "Accuracy", "Precision", "Recall", "AUC vs. Baseline"],
          [
            ["Baseline Logistic Regression", "0.709", "93.4%", "60.0%", "4.8%", "—"],
            ["Logistic Regression (engineered, unweighted)", "0.860", "93.7%", "59.3%", "16.5%", "+21.3%"],
            ["Logistic Regression (engineered + balanced)", "0.861", "80.3%", "22.1%", "76.6%", "+21.5%"],
            ["Random Forest (engineered + balanced)", "0.866", "82.6%", "24.2%", "74.9%", "+22.1%"],
            ["Random Forest + SMOTE (engineered)", "0.851", "83.0%", "23.8%", "69.9%", "+20.0%"],
          ],
          [3400, 1200, 1400, 1400, 1200, 1760],
        ),
        new Paragraph({ text: "", spacing: { after: 160 } }),
        image("07_roc_curves.png", 380, 353),
        caption("Figure 5. ROC curves — Random Forest (AUC 0.866) and engineered Logistic Regression " +
          "(AUC 0.861) both clearly separate from the baseline (AUC 0.709)."),
        body("Three things are happening in this table, and separating them matters for an honest " +
          "report. First, feature engineering alone (unweighted engineered Logistic Regression) already " +
          "captures most of the AUC gain (+21.3%) — the engineered features carry real signal. Second, " +
          "class-weighting trades some accuracy for a large recall gain (16.5% \u2192 76.6%) at virtually " +
          "no AUC cost — critical, since AUC is threshold-independent but a lender must pick a threshold, " +
          "and the unweighted model's default threshold (0.5) is nearly useless for actually catching " +
          "defaulters. Third, Random Forest's edge over Logistic Regression is real but modest (0.866 vs " +
          "0.861) — for a use case that needs regulatory explainability, the engineered Logistic " +
          "Regression is a strong, simpler alternative."),
        image("08_confusion_matrix_rf.png", 320, 288),
        caption("Figure 6. Confusion matrix, Random Forest at the default 0.5 threshold."),

        // ---------------------------------------------------- FEATURE IMPORTANCE
        h1("8. Model Interpretation"),
        image("09_feature_importance_rf.png", 420, 360),
        caption("Figure 7. Random Forest feature importance."),
        body("Revolving utilization (25.1% of total importance) and delinquency-related features " +
          "(total_past_due, has_delinquency, late_90_plus — together over 40%) dominate. This is a " +
          "reassuring result: it means the model's predictions are driven by exactly the risk signals " +
          "a credit analyst would expect and can explain to a committee, not by a spurious correlation " +
          "in the data."),
        image("10_logreg_coefficients.png", 420, 360),
        caption("Figure 8. Standardized Logistic Regression coefficients — the direction and relative " +
          "size of each feature's effect on default-risk, directly readable for underwriting policy."),

        // ---------------------------------------------------- BUSINESS SIMULATION
        h1("9. Business Simulation: NPA Risk Reduction"),
        body("The dataset has no loan-amount field, so this section makes one explicit, stated " +
          "assumption to translate model performance into a business number: average unsecured loan " +
          "ticket size = $10,000, loss given default (LGD) = 60%. Substitute a real portfolio's actual " +
          "numbers for a production estimate — the method, not this specific dollar figure, is the " +
          "point."),
        dataTable(
          ["Screening Policy", "Bad Loans Approved", "Expected Loss"],
          [
            ["Approve All (no model)", "2,502", "$15,012,000"],
            ["Baseline Model (naive logistic)", "2,382", "$14,292,000"],
            ["Final Model (Random Forest)", "628", "$3,768,000"],
          ],
          [4000, 2600, 2760],
        ),
        new Paragraph({ text: "", spacing: { after: 160 } }),
        image("11_expected_loss_by_scenario.png", 420, 280),
        caption("Figure 9. Expected loss by screening policy, on the 37,348-applicant test set."),
        body("Moving from the naive baseline to the final Random Forest model reduces expected loss " +
          "by an estimated 73.6% ($10.52M) on this test set — at the cost of declining 5,882 applicants " +
          "who would not actually have defaulted. This trade-off is real and should be stated plainly " +
          "to any stakeholder: catching more bad loans always means turning away some good ones, and " +
          "the right balance is a risk-appetite decision, not a modeling one."),

        // ---------------------------------------------------- THRESHOLD
        h1("10. Setting the Decision Threshold"),
        image("12_threshold_tradeoff.png", 440, 275),
        caption("Figure 10. Precision-recall trade-off across candidate decision thresholds."),
        dataTable(
          ["Threshold", "Decline Rate", "Defaulters Caught", "Precision of Declines"],
          [
            ["0.2", "52.5%", "93.6%", "12.0%"],
            ["0.3", "39.3%", "88.2%", "15.0%"],
            ["0.4", "30.0%", "83.5%", "18.7%"],
            ["0.5 (default)", "20.8%", "74.9%", "24.2%"],
            ["0.6", "13.8%", "64.1%", "31.0%"],
            ["0.7", "9.9%", "54.6%", "36.9%"],
          ],
          [2400, 2400, 2600, 2360],
        ),
        new Paragraph({ text: "", spacing: { after: 160 } }),
        h2("Recommendation"),
        bullet("For a growth-focused lender prioritizing approval volume: use the 0.6-0.7 threshold " +
          "band — declines under 14% of applicants while still catching over half of defaulters."),
        bullet("For a risk-averse lender or a portfolio already under NPA pressure: use the 0.2-0.3 " +
          "band — catches 88-94% of defaulters, at the cost of a much higher decline rate."),
        bullet("The 0.5 default threshold is a reasonable middle ground and the one used for the " +
          "headline comparison in this report, but it is a business choice to revisit periodically " +
          "against actual portfolio performance, not a fixed modeling output."),

        // ---------------------------------------------------- RECOMMENDATIONS
        h1("11. Recommendations Summary"),
        bullet("Adopt the engineered Random Forest (or, for a use case needing regulatory " +
          "explainability, the engineered Logistic Regression, which captures nearly the same AUC) " +
          "in place of a rules-based or unweighted-model screening process."),
        bullet("Set the decline threshold as an explicit, monitored business decision — Section 10's " +
          "table gives the concrete trade-off, not a single \"correct\" answer."),
        bullet("Prioritize collecting/verifying revolving utilization and delinquency history " +
          "accurately at application time — these two feature groups drive the large majority of the " +
          "model's predictive power."),
        bullet("Investigate the ~20% of applicants with missing income at intake — the " +
          "monthly_income_missing flag itself carries a small amount of signal and may reflect an " +
          "underwriting-process gap worth closing rather than just imputing around."),
        bullet("Re-validate the model periodically against realized outcomes (actual defaults on " +
          "approved loans) — a credit model's performance drifts as the applicant population and " +
          "macroeconomic conditions change."),

        // ---------------------------------------------------- LIMITATIONS
        h1("12. Limitations"),
        bullet("This is a 2011 US consumer-credit competition dataset; absolute default rates and " +
          "feature relationships may not transfer directly to another market, time period, or loan " +
          "product without re-validation."),
        bullet("The $10,000 loan size and 60% LGD used in Section 9 are stated illustrative " +
          "assumptions, not measured figures — a real deployment should substitute the lender's " +
          "actual portfolio numbers."),
        bullet("The 264 rows with sentinel delinquency codes (96/98) were treated as \"unknown\" and " +
          "imputed with the median; an alternative treatment (e.g. a separate \"unknown\" category) " +
          "was not tested and could change results at the margin."),
        bullet("This model was not tested for disparate impact across protected characteristics (not " +
          "present in this dataset) — a production credit model requires a fair-lending review before " +
          "deployment."),
        bullet("Hyperparameters (Random Forest depth, leaf size, tree count) were set to reasonable " +
          "defaults rather than exhaustively tuned; a production model would warrant a proper " +
          "cross-validated grid or Bayesian search."),

        // ---------------------------------------------------- APPENDIX
        h1("13. Appendix: Data Dictionary"),
        dataTable(
          ["Field", "Description"],
          [
            ["default_flag (target)", "1 if the borrower hit 90+ days delinquent within 2 years, else 0"],
            ["revolving_utilization", "Total balance on credit cards / personal lines, divided by credit limits"],
            ["age", "Borrower age in years"],
            ["late_30_59 / late_60_89 / late_90_plus", "Count of times late by 30-59 / 60-89 / 90+ days in the last 2 years"],
            ["debt_ratio", "Monthly debt payments, alimony, and living costs / monthly gross income"],
            ["monthly_income", "Monthly income"],
            ["open_credit_lines", "Number of open loans and credit lines"],
            ["real_estate_loans", "Number of mortgage and real-estate loans"],
            ["dependents", "Number of dependents excluding the borrower"],
          ],
          [3600, 5760],
        ),
      ],
    },
  ],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync("/home/claude/credit_project/report/Credit_Risk_Business_Report.docx", buffer);
  console.log("Report written.");
});
