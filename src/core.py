"""Shared calculations for training and single-transaction scoring."""
import numpy as np

COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def features(rows):
    # Select explicitly so Class and elapsed Time cannot enter the model.
    result = rows[COLUMNS].copy()
    if not np.isfinite(result.values).all() or (result.Amount < 0).any():
        raise ValueError("Use finite values and a nonnegative amount.")
    result["LogAmount"] = np.log1p(result.pop("Amount"))
    return result


def split(rows):
    # Keep all transactions in the same second together.
    early, late = rows.Time.quantile([0.6, 0.8])
    return (rows[rows.Time < early],
            rows[(rows.Time >= early) & (rows.Time < late)],
            rows[rows.Time >= late])


def anomaly(x, mean, spread):
    # Gaussian negative log likelihood, ignoring constants shared by all rows.
    z = (np.asarray(x) - mean) / spread
    return 0.5 * np.sum(z ** 2, axis=1)


def probability(bundle, x):
    margin = bundle["model"].predict(x, output_margin=True)
    return bundle["calibrator"].predict_proba(margin.reshape(-1, 1))[:, 1]


def costs(p, amount):
    # Assumptions in euros. Review catches 90% and clears legitimate payments.
    loss = p * amount
    return np.column_stack([loss, 1 + 0.1 * loss, 5 * (1 - p)])


ACTIONS = np.array(["ALLOW", "REVIEW", "BLOCK"])


def explain(model, x):
    import shap
    # Explain the raw model margin before sigmoid calibration.
    values = shap.TreeExplainer(model)(x)
    return values
