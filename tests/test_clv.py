import unittest
from itertools import combinations
import numpy as np
import pandas as pd
from src.clv_validation import (
    BASELINES,
    PROFILES,
    concordance,
    relative_score,
    composites,
    evaluate,
    training_means,
)


class Backtest(unittest.TestCase):
    def test_pairs(self):
        y = [0, 0, -1, 4, 2, 2]
        p = [1, 1, 2, 4, 2, 3]
        pairs = [
            np.sign((y[i] - y[j]) * (p[i] - p[j]))
            for i, j in combinations(range(len(p)), 2)
            if y[i] != y[j]
        ]
        self.assertAlmostEqual(concordance(y, p), 0.5 + 0.5 * np.mean(pairs))
        self.assertEqual(concordance(y, [2] * 6), 0.5)
        self.assertTrue(np.isnan(concordance([1, 1], [0, 1])))

    def test_scales(self):
        a = np.array([0.0, 2.0, 1.0, 0.0])
        b = np.array([0.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(relative_score(a, b), [50, 100 / 3, 50, 100])
        np.testing.assert_allclose(
            relative_score(a, b), relative_score(a * 100, b * 100)
        )
        for w in PROFILES.values():
            self.assertEqual(sum(w), 100)

    def test_training(self):
        train = (
            pd.read_parquet("data/cohort.parquet")
            .dropna(subset=["persist"])
            .query("year==2022 and id%5!=0")
        )
        m = training_means(train)
        pd.testing.assert_frame_equal(m, pd.read_csv("artifacts/clv_benchmarks.csv"))
        with self.assertRaises(ValueError):
            training_means(train.assign(year=2023))

    def test_reconciliation(self):
        h = pd.read_parquet("artifacts/holdout.parquet")
        means = pd.read_csv("artifacts/clv_benchmarks.csv")
        for b in BASELINES:
            m, c, g, cal, d, y = evaluate(h, means, b)
            self.assertAlmostEqual(
                y, ((h.earned * 0.77 - h.actual_loss) * h.actual).sum() / 1.05
            )
            self.assertAlmostEqual(
                d.Total.iloc[0], (h.prob * (0.77 * h.annual - h.cost)).sum() / 1.05
            )
            self.assertAlmostEqual(c.Gap.sum(), g.Gap.sum())
            self.assertEqual(c.Policies.sum(), 105355)
            self.assertEqual(cal.Policies.sum(), len(h))
            self.assertTrue(composites(m).between(0, 100).all())
            self.assertAlmostEqual(m.Model.iloc[4], np.mean((h.prob - h.actual) ** 2))
            self.assertAlmostEqual(
                m.Model.iloc[0], c.Gap.abs().sum() / c.target.abs().sum()
            )
