import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.core import ACTIONS, anomaly, costs, explain, features, probability, split


class Calculations(unittest.TestCase):
    def test_policy(self):
        # Check cost arithmetic at the endpoints and in between.
        choices = costs(np.array([0, .1, 1]), 100).argmin(axis=1)
        self.assertEqual(list(ACTIONS[choices]), ["ALLOW", "REVIEW", "BLOCK"])

    def test_gaussian(self):
        self.assertAlmostEqual(anomaly([[2, 0]], 0, 1)[0], 2)


@unittest.skipUnless(Path("models/argus.joblib").exists() and
                     Path("data/creditcard.csv").exists(), "Run training first")
class Integration(unittest.TestCase):
    def test_pipeline(self):
        rows = pd.read_csv("data/creditcard.csv")
        train, val, test = split(rows)
        self.assertLess(train.Time.max(), val.Time.min())
        self.assertLess(val.Time.max(), test.Time.min())
        self.assertEqual(len(train) + len(val) + len(test), len(rows))
        sample = test.head(3)
        x = features(sample)
        pd.testing.assert_frame_equal(x, features(sample.drop(columns=["Time", "Class"])))
        bundle = joblib.load("models/argus.joblib")
        p = probability(bundle, x)
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        model = bundle["model"]
        values = explain(model, x)
        np.testing.assert_allclose(values.base_values + values.values.sum(axis=1),
                                   model.predict(x, output_margin=True), atol=0.0001)

    def test_dashboard(self):
        app = AppTest.from_file("app.py", default_timeout=90).run()
        self.assertFalse(app.exception)
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 3)
