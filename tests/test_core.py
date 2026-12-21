import unittest, joblib
import numpy as np
import pandas as pd
from src.model import score, explain, features
from src.batch_score import batch
from src.economics import *
from src.monitor import psi
from src.trial import sample_size


class Checks(unittest.TestCase):
    def setUp(self):
        self.d = pd.DataFrame(
            dict(prob=[0.8, 0.6], annual=[100.0, 100.0], cost=[50.0, 200.0])
        )
        self.t = Terms(
            horizon=3,
            growth=0,
            trend=0,
            expense=0,
            commission=0,
            discount=0,
            uplift=0.1,
            fee=1,
        )

    def test_survival(self):
        x, p = value(self.d, self.t)
        self.assertAlmostEqual(x.conditional[0], 50 * (1 + 0.8 + 0.64))
        self.assertAlmostEqual(x.ltv[0], 0.8 * 122)
        self.assertAlmostEqual(x.ltv.sum(), p["Expected PV"].sum())
        self.assertEqual(p.Survival[0], 1)

    def test_stress(self):
        for horizon in (1, 3, 5):
            t = replace(self.t, horizon=horizon)
            base = value(self.d, t)[0]
            stress = value(self.d, replace(t, trend=0.1))[0]
            self.assertTrue((stress.ltv <= base.ltv).all())
            self.assertAlmostEqual(
                base.ltv.sum(),
                scenarios(self.d, t)
                .query("Scenario=='Selected'")["Cumulative PV"]
                .iloc[-1],
            )

    def test_constraints(self):
        for budget in [0, 1, 100000]:
            for cap in [0, 1, 10]:
                for delta in [-0.1, 0, 0.1, 0.95]:
                    t = replace(self.t, capacity=cap, budget=budget, uplift=delta)
                    x, _ = value(self.d, t)
                    s, z = optimize(x, t)
                    self.assertTrue(
                        (s.Spend <= budget).all() and (s.Contacts <= cap).all()
                    )
                    self.assertEqual(len(z), int(budget > 0 and cap > 0 and delta > 0))
                    self.assertTrue((z.conditional > 0).all())
                    self.assertTrue((x.prob + x.delta <= 1).all())
                    np.testing.assert_allclose(s.Profit, s.Contribution - s.Spend)

    def test_batch(self):
        b = joblib.load("artifacts/v1.joblib")
        d = pd.read_csv("data/sample.csv")
        x = batch(d, b)
        np.testing.assert_allclose(
            pd.read_csv("artifacts/sample_scores.csv").cost, x.cost
        )
        for k in ["frequency", "severity", "renewal"]:
            z, base = explain(d, b, k)
            p = np.exp(base + z.sum(axis=1))
            if k == "renewal":
                np.testing.assert_allclose(p / (1 + p), x.prob)
            else:
                np.testing.assert_allclose(
                    p * (b["paid"] if k == "severity" else 1), x[k]
                )
        np.testing.assert_allclose(
            score(d.assign(persist=0, loss_next=999), b).prob, x.prob
        )
        with self.assertRaises(ValueError):
            batch(d.assign(exposure=0), b)

    def test_cohort(self):
        h = pd.read_parquet("data/cohort.parquet")
        self.assertFalse(h.duplicated(["year", "id"]).any())
        self.assertTrue(h[h.year == 2024].persist.isna().all())
        raw = pd.read_csv("data/raw/motor.csv", sep=";")
        a = h.query("year==2023").set_index("id")
        y = raw.query("year==2024").set_index("insured_id").loc[a.index]
        np.testing.assert_array_equal(a.persist, y.policy_status == "A")
        for k, v in [
            ("loss_next", "total_incurred"),
            ("count_next", "total_claims"),
            ("years_next", "total_exposure"),
            ("premium_next", "total_premium"),
        ]:
            np.testing.assert_allclose(a[k], y[v])

    def test_market(self):
        y = pd.read_csv("artifacts/ontario.csv")
        self.assertEqual(len(y), 60)
        self.assertAlmostEqual(y[y.Coverage == "Total"].iloc[-1]["Loss cost"], 1451.53)
        self.assertGreater(sample_size(0.8, 0.01, 0.8), sample_size(0.8, 0.03, 0.8))
        self.assertEqual(psi(y.Premium, y.Premium), 0)
