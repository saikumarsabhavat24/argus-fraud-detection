# Argus – Real-Time Transaction Fraud Detection

Argus scores one transaction at a time. It estimates the probability of fraud, compares the cost of three actions and shows which features moved the model score. The Streamlit app replays historical payments. It has no connection to a live payment processor.

[Open the Streamlit dashboard](https://553b2757955c8191926196cee007ac13--3000--preview.chatgpt.site/) (private preview for the workspace owner) · [Run Argus locally](#run-locally)

![Training counts and amount distributions](reports/distribution.png)

## Run locally

Use Python 3.12. From the repository root, create an environment and install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The repository includes the [full dataset](data/creditcard.zip). Run this command once from the project root to extract `data/creditcard.csv`.

```bash
python -m zipfile -e data/creditcard.zip data
```

See the [dataset source and licenses](data/README.md). Git ignores the extracted CSV and local model.

```bash
python -m notebook notebooks/01_explore.ipynb
```

Run all cells for the charts. Close the notebook server or use a second activated terminal for the remaining commands. The training script works independently of the notebook.

```bash
python -m src.train
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Training creates `models/argus.joblib` and overwrites `reports/results.json`. Load only trusted Joblib files because loading can execute Python code. With the model present and the full dataset absent, the app accepts a single CSV row with V1 through V28 and Amount. Use only anonymized inputs.

## Experiment

The ULB and Worldline dataset covers two days of European card payments in September 2013. There are 492 frauds among 284,807 payments. Time measures seconds since the first payment. The split uses its 60th and 80th percentiles and keeps tied seconds together. It assumes labels for earlier periods are available by the next stage. Actual disputes can take longer.

XGBoost learns from V1–V28 and log(1 + Amount). The log reduces skew and preserves zeros. Trees can already split raw amounts, so this choice may have little effect. The supplied PCA components are anonymous and their original preprocessing cannot be audited here. There are no customer or merchant IDs or GPS coordinates, so we cannot derive personal spending histories, merchant risk or travel speed.

Logistic regression fits a sigmoid to validation margins. No resampling or test-based tuning is used. A separate Gaussian score flags payments above the 99th percentile of legitimate training scores. Correlations and heavy tails can make this approximation unreliable. SHAP explains the raw tree margin, before calibration. A large contribution has no causal interpretation.

## Held-out results

| Period | Payments | Fraud |
|---|---:|---:|
| Training | 170,882 | 360 |
| Calibration | 56,963 | 57 |
| Test | 56,962 | 75 |

ROC-AUC was **0.9786**. PR-AUC was **0.7676** using average precision (precision weighted by recall increments). Both fell below the experimental targets of 0.9961 and 0.9720. The Gaussian score alone achieved average precision of 0.0533. Calibration slightly reduced mean squared probability error (Brier score) from 0.000464 to 0.000460.

At a fixed 0.50 threshold, precision was **84.13%**, recall **70.67%** and F1 **0.7681**.

| Actual ↓ / predicted → | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 56,877 | 10 |
| Fraud | 22 | 53 |

The separate cost policy allowed 56,674 payments, reviewed 227 and blocked 61. Estimated losses fell from €7,729.26 to €2,160.05, a simulated saving of **€97.77 per 1,000 payments**. Only 75 test frauds and two days of history limit how far we can generalize.

## What does a decision cost?

For probability p and payment A in euros, choose the smallest expected cost.

| Action | Expected cost | Assumption |
|---|---:|---|
| ALLOW | p × A | Fraud loses the entire amount |
| REVIEW | €1 + 0.10 × p × A | Review catches 90% of fraud and clears legitimate payments |
| BLOCK | €5 × (1 − p) | Blocking fraud prevents all loss. A false block costs €5 |

For example, at 10% risk on €100, the costs are €10, €2 and €4.50. REVIEW wins. Choose the action with predicted risk first. Then use the observed label in the same formulas to estimate the cost of that action. Savings per 1,000 equal 1,000 times the difference between allowing everything and following the policy, divided by test size. Review effectiveness, staffing capacity and customer impact are unverified. The dollar benchmark requires a currency conversion and comparable business assumptions.

See the [annotated code guide](GUIDE.md), [interview practice](INTERVIEW.md) and [full metrics](reports/results.json).
