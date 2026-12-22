import unittest
import numpy as np
import pandas as pd
from src.ltv_study import annual_outcomes
from src.monthly import generate, early_features, ipcw
from src.ltv_metrics import PROFILES
from src.ltv_page import leaderboard


class EarlyStudy(unittest.TestCase):
    def test_no_future_features(self):
        for k in [1, 3, 6]:
            d = generate(100)
            before = early_features(d, k)
            for col in ["loss", "contacts", "claims", "cash", "alive"]:
                d[col][:, k:] = 999
            d["cutoff"][:] = 0
            np.testing.assert_array_equal(before, early_features(d, k))

    def test_partition_support(self):
        obs = np.array([[True, True], [True, False]])
        cash = np.array([[2.0, -4.0], [3.0, np.nan]])
        groups = np.array(["A", "A"])
        y, diag = ipcw(cash, obs, groups)
        np.testing.assert_allclose(y, [-6, 3])
        self.assertEqual(diag[0]["Effective"], 1)
        with self.assertRaises(ValueError):
            ipcw(cash, obs, np.array(["A", "B"]))

    def test_exit_and_censoring(self):
        h = pd.DataFrame(
            dict(
                id=[1, 2, 2],
                year=[2022, 2022, 2023],
                premium_next=[100, 100, 50],
                loss_next=[5, 5, 0],
                persist=[0, 1, 0],
            )
        )
        _, y, s, _ = annual_outcomes(h, 2)
        np.testing.assert_allclose(y, [72 / 1.05, 72 / 1.05 + 38.5 / 1.05**2])
        np.testing.assert_array_equal(s, [[0, 0], [1, 0]])
        with self.assertRaises(ValueError):
            annual_outcomes(h.iloc[:2], 2)

    def test_evaluation(self):
        d = pd.read_csv("artifacts/ltv_metrics.csv")
        self.assertFalse(d.isna().any().any())
        for goal, w in PROFILES.items():
            self.assertEqual(sum(w), 100)
            for _, data in d.groupby(["Study", "Window"]):
                np.testing.assert_allclose(
                    data[data.Model.str.endswith("benchmark")][goal], 50
                )
                winner, _ = leaderboard(data, goal)
                edited = data.copy()
                edited.loc[edited.Split == "Test", goal] = np.arange(
                    (edited.Split == "Test").sum()
                )
                self.assertEqual(winner, leaderboard(edited, goal)[0])
                self.assertNotIn(winner, ["XGBoost truncated", "XGBoost complete"])

    def test_survival_and_totals(self):
        t = pd.read_csv("artifacts/ltv_lifetime.csv")
        np.testing.assert_allclose(t.Known + t.Remaining, t.Forecast)
        self.assertEqual(t.Matched.nunique(), 1)
        c = pd.read_csv("artifacts/ltv_curves.csv")
        for col in ["Forecast", "Observed"]:
            self.assertTrue(c[col].between(0, 1).all())
            self.assertTrue(
                (
                    c.groupby(["Study", "Model", "Window"])[col].diff().dropna() <= 1e-9
                ).all()
            )
        f = pd.read_csv("artifacts/ltv_followup.csv")
        self.assertTrue(f.loc[f.Year == 3, "Survival"].isna().all())
        self.assertTrue((f.Starting == f.Observed + f.Censored).all())
