import unittest

import pandas as pd

from src.model import DATA, evaluate, split_data, train


class FraudTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.test, y, cls.actual = split_data(pd.read_csv(DATA))
        model = train(cls.x, y)
        cls.results = evaluate(cls.actual, model.predict_proba(cls.test)[:, 1])

    def test_split(self):
        self.assertEqual(len(self.x.index.intersection(self.test.index)), 0)
        self.assertTrue({"transaction_id", "is_fraud"}.isdisjoint(self.x.columns))
        self.assertEqual((len(self.actual), self.actual.sum()), (4000, 68))

    def test_counts(self):
        for row in self.results.itertuples():
            self.assertEqual(row.detected + row.missed, 68)
            self.assertEqual(row.genuine_cleared + row.false_alerts, 3932)
            self.assertEqual(row.alerts, row.detected + row.false_alerts)

    def test_reported_results(self):
        for threshold, detected, false_alerts in [(0.5, 55, 457), (0.2, 64, 1021)]:
            row = self.results.loc[threshold]
            self.assertEqual((row.detected, row.false_alerts), (detected, false_alerts))
            self.assertAlmostEqual(row.roc_auc, 0.9344, places=4)
