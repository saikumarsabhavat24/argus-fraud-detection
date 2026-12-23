"""Run from the project root with python -m src.train."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.core import ACTIONS, anomaly, costs, features, probability, split


def train():
    rows = pd.read_csv("data/creditcard.csv").sort_values("Time")
    train_rows, validation, test = split(rows)
    x = features(train_rows)
    model = XGBClassifier(n_estimators=160, max_depth=4, learning_rate=0.08,
                          tree_method="hist", random_state=42, n_jobs=3)
    model.fit(x, train_rows.Class)

    # Fit a sigmoid using a separate period with the original fraud prevalence.
    margins = model.predict(features(validation), output_margin=True)
    calibrator = LogisticRegression().fit(margins.reshape(-1, 1), validation.Class)

    normal = x[train_rows.Class == 0].to_numpy()
    mean = normal.mean(axis=0)
    spread = normal.std(axis=0).clip(min=1e-8)
    cutoff = np.quantile(anomaly(normal, mean, spread), 0.99)
    bundle = dict(model=model, calibrator=calibrator, mean=mean,
                  spread=spread, cutoff=cutoff)
    joblib.dump(bundle, "models/argus.joblib")

    xt = features(test)
    y = test.Class.to_numpy()
    p = probability(bundle, xt)
    predicted = p >= 0.5
    amount = test.Amount.to_numpy()
    decisions = costs(p, amount).argmin(axis=1)
    # Use true labels only AFTER choosing actions to estimate their costs.
    actual = costs(y, amount)
    baseline = actual[:, 0].sum()
    policy = actual[np.arange(len(y)), decisions].sum()
    scores = anomaly(xt, mean, spread)
    results = {
        "split_counts": [[len(part), int(part.Class.sum())]
                         for part in (train_rows, validation, test)],
        "roc_auc": metrics.roc_auc_score(y, p),
        "pr_auc_average_precision": metrics.average_precision_score(y, p),
        "precision": metrics.precision_score(y, predicted, zero_division=0),
        "recall": metrics.recall_score(y, predicted),
        "f1": metrics.f1_score(y, predicted),
        "confusion_matrix": metrics.confusion_matrix(y, predicted).tolist(),
        "brier_raw": metrics.brier_score_loss(y, model.predict_proba(xt)[:, 1]),
        "brier_calibrated": metrics.brier_score_loss(y, p),
        "anomaly_average_precision": metrics.average_precision_score(y, scores),
        "actions": {name: int((decisions == i).sum())
                    for i, name in enumerate(ACTIONS)},
        "allow_all_eur": baseline,
        "policy_eur": policy,
        "savings_eur_per_1000": (baseline - policy) * 1000 / len(y),
    }
    with open("reports/results.json", "w") as report:
        json.dump(results, report, indent=2)
    print(results)


if __name__ == "__main__":
    train()
