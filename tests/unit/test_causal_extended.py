import unittest
import numpy as np
import pandas as pd
from observatorio_5x2.models.causal_and_stats import (
    CausalAndStatisticalEngine,
    TargetTrialProtocol,
)


class TestMannWhitneyU(unittest.TestCase):
    def test_mann_whitney_returns_effect_and_p(self):
        a = pd.Series([7.0, 7.2, 6.9, 7.1, 7.3])
        b = pd.Series([5.0, 5.2, 4.9, 5.1, 5.3])
        res = CausalAndStatisticalEngine.mann_whitney_u(a, b, "A", "B")
        self.assertIn("u_statistic", res)
        self.assertIn("p_value", res)
        self.assertIn("rank_biserial_correlation", res)
        self.assertIn("evidence_status", res)
        self.assertEqual(res["evidence_status"], "descriptive_comparison")
        self.assertEqual(res["n_A"], 5)
        self.assertEqual(res["n_B"], 5)
        # A claramente maior que B -> rank_biserial próximo de +1
        self.assertGreater(res["rank_biserial_correlation"], 0.5)

    def test_insufficient_data_raises(self):
        with self.assertRaises(ValueError):
            CausalAndStatisticalEngine.mann_whitney_u(pd.Series([1.0]), pd.Series([1.0, 2.0]))


class TestOlshc3Robust(unittest.TestCase):
    def test_hc3_returns_coefficients_and_se(self):
        rng = np.random.default_rng(0)
        n = 60
        x = rng.normal(0, 1, size=n)
        y = 2.0 + 1.5 * x + rng.normal(0, 0.5, size=n)
        X = np.column_stack([np.ones(n), x])
        res = CausalAndStatisticalEngine.ols_hc3_robust(y, X, feature_names=["intercept", "x"])
        self.assertEqual(len(res["coefficients"]), 2)
        x_row = res["coefficients"][1]
        self.assertAlmostEqual(x_row["coef"], 1.5, delta=0.3)
        self.assertGreater(x_row["se_hc3"], 0.0)
        self.assertIn("p_value", x_row)
        self.assertIn("ci95_low", x_row)
        self.assertIn("ci95_high", x_row)
        self.assertEqual(res["evidence_status"], "associational_estimate")

    def test_insufficient_obs_raises(self):
        y = np.array([1.0])
        X = np.ones((1, 1))
        with self.assertRaises(ValueError):
            CausalAndStatisticalEngine.ols_hc3_robust(y, X)


class TestMultipleComparisons(unittest.TestCase):
    def test_bonferroni_and_holm(self):
        p_values = [0.001, 0.02, 0.08, 0.5]
        out = CausalAndStatisticalEngine.multiple_comparisons_correction(
            p_values, alpha=0.05, methods=("bonferroni", "holm")
        )
        self.assertEqual(out["n_hypotheses"], 4)
        self.assertIn("bonferroni", out["methods"])
        self.assertIn("holm", out["methods"])
        bf = out["methods"]["bonferroni"]
        self.assertEqual(len(bf["adjusted_p_values"]), 4)
        self.assertEqual(len(bf["rejected"]), 4)
        self.assertAlmostEqual(bf["threshold"], 0.05 / 4)
        # p=0.001 deve ser rejeitada por Bonferroni (0.001 < 0.0125)
        self.assertTrue(bf["rejected"][0])
        holm = out["methods"]["holm"]
        self.assertEqual(len(holm["rejected"]), 4)

    def test_empty_input(self):
        out = CausalAndStatisticalEngine.multiple_comparisons_correction([])
        self.assertEqual(out["n_hypotheses"], 0)
        self.assertEqual(out["methods"], {})


class TestEventStudy(unittest.TestCase):
    def _panel(self, n_units=20, periods=12):
        rng = np.random.default_rng(11)
        rows = []
        for u in range(n_units):
            treated = u < n_units // 2
            event_time = 6 if treated else None
            base = 5.0 + rng.normal(0, 0.2)
            for t in range(periods):
                post = 1.0 if (treated and t >= event_time) else 0.0
                effect = 1.0 if post else 0.0
                y = base + 0.1 * t + effect + rng.normal(0, 0.1)
                rows.append({
                    "unit": f"U{u}", "time": t, "outcome": y,
                    "event": 1 if (treated and t == event_time) else 0,
                })
        return pd.DataFrame(rows)

    def test_event_study_returns_leads_and_lags(self):
        df = self._panel()
        res = CausalAndStatisticalEngine.event_study(
            df, outcome_col="outcome", unit_col="unit", time_col="time",
            event_col="event", pre_periods=4, post_periods=6, reference_period=-1,
        )
        self.assertEqual(res["n_treated_units"], 10)
        self.assertGreater(res["n_observations"], 0)
        self.assertIn("effects_by_period", res)
        effects = res["effects_by_period"]
        # Deve haver leads (k<0) e lags (k>0)
        lead_periods = [k for k in effects if k < 0]
        lag_periods = [k for k in effects if k > 0]
        self.assertGreater(len(lead_periods), 0)
        self.assertGreater(len(lag_periods), 0)
        for k, eff in effects.items():
            self.assertIn("effect", eff)
            self.assertIn("se_hc3", eff)
            self.assertIn("period_type", eff)
            self.assertEqual(eff["period_type"], "lead" if k < 0 else "lag")
        self.assertEqual(res["evidence_status"], "exploratory_estimate")

    def test_no_treated_units_raises(self):
        df = pd.DataFrame({
            "unit": ["A", "B"], "time": [1, 2], "outcome": [1.0, 2.0], "event": [0, 0],
        })
        with self.assertRaises(ValueError):
            CausalAndStatisticalEngine.event_study(
                df, "outcome", "unit", "time", "event",
            )


class TestTargetTrialProtocol(unittest.TestCase):
    def test_to_dict_and_summary(self):
        proto = TargetTrialProtocol(
            eligibility_criteria=["trabalhador varejista", ">= 18 anos"],
            treatment_strategies=["6x1", "5x2"],
            time_zero_definition="Data de adesão à escala",
            follow_up_period="12 meses",
            outcomes=["sono", "bem-estar"],
            analysis_plan="Comparação de médias ajustadas por covariáveis.",
        )
        d = proto.to_dict()
        self.assertEqual(d["eligibility_criteria"], ["trabalhador varejista", ">= 18 anos"])
        self.assertEqual(d["treatment_strategies"], ["6x1", "5x2"])
        s = proto.summary()
        self.assertIn("Target Trial", s)
        self.assertIn("6x1", s)


if __name__ == "__main__":
    unittest.main()
