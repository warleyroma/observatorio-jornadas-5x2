import unittest
import numpy as np
import pandas as pd
from observatorio_5x2.models.causal_and_stats import CausalAndStatisticalEngine
from observatorio_5x2.models.predictive_engine import FutureImpactEngine


class TestPhase4Models(unittest.TestCase):
    def test_welch_t_test_and_did(self):
        s1 = pd.Series([6.5, 7.0, 6.8, 7.2, 6.9])
        s2 = pd.Series([5.5, 5.8, 5.2, 6.0, 5.7])
        res = CausalAndStatisticalEngine.welch_t_test(s1, s2, "5x2", "6x1")
        self.assertGreater(res["mean_diff_A_minus_B"], 1.0)
        self.assertLess(res["p_value"], 0.01)

        # Painel sintético para teste numérico do estimador DiD 2x2
        rng = np.random.default_rng(123)
        rows = []
        for i in range(40):
            treated = 1 if i < 20 else 0
            base_y = 5.0 + (0.5 if treated == 1 else 0.0) + rng.normal(0, 0.1)
            # Pré-intervenção (post = 0)
            rows.append({"id": i, "treated": treated, "post": 0, "wellbeing": base_y})
            # Pós-intervenção (post = 1): tendência temporal +0.2; tratados ganham +1.2 adicional
            post_y = base_y + 0.2 + (1.2 if treated == 1 else 0.0) + rng.normal(0, 0.1)
            rows.append({"id": i, "treated": treated, "post": 1, "wellbeing": post_y})

        df_panel = pd.DataFrame(rows)
        did_report = CausalAndStatisticalEngine.difference_in_differences(
            df_panel, outcome_col="wellbeing", treated_col="treated", post_col="post"
        )
        self.assertAlmostEqual(did_report.estimates["att_estimate"], 1.2, delta=0.2)
        self.assertLess(did_report.estimates["p_value"], 0.01)

    def test_ipw_ate_and_subgroup_heterogeneity(self):
        rng = np.random.default_rng(7)
        n = 300
        commute = rng.normal(1.2, 0.4, size=n)
        logit = 0.6 * (commute - 1.2)
        prob_t = 1 / (1 + np.exp(-logit))
        treated = rng.binomial(1, prob_t)
        outcome = 6.0 + 1.5 * treated - 0.5 * commute + rng.normal(0, 0.3, size=n)

        df = pd.DataFrame({"outcome": outcome, "treated": treated, "commute": commute})
        ipw_rep = CausalAndStatisticalEngine.propensity_score_ipw_ate(
            df, outcome_col="outcome", treatment_col="treated", covariate_cols=["commute"]
        )
        self.assertAlmostEqual(ipw_rep.estimates["ate_ipw"], 1.5, delta=0.35)

        df["long_commute"] = np.where(df["commute"] > 1.3, "Longo", "Curto")
        het_df = CausalAndStatisticalEngine.subgroup_heterogeneity(
            df, group_col="long_commute", outcome_col="outcome", treatment_col="treated"
        )
        self.assertEqual(len(het_df), 2)

    def test_future_impact_engine_monte_carlo(self):
        engine = FutureImpactEngine(seed=42)
        w_res = engine.project_worker_outcomes(
            baseline_free_time_hours=3.0,
            baseline_sleep_hours=6.5,
            baseline_wellbeing_0_10=5.5,
            weekly_hours_delta=-4.0,
            daily_commute_hours=1.2,
            consecutive_days_off=True,
            worker_choice_autonomy=True,
            horizon="medium_3_12m",
            n_simulations=1000,
        )
        self.assertFalse(w_res["is_observed_data"])
        self.assertLess(w_res["wellbeing_0_10"]["p05"], w_res["wellbeing_0_10"]["p95"])

        f_res = engine.project_firm_outcomes(
            headcount=80,
            weekly_hours_delta=0.0,
            continuous_operation=True,
            baseline_turnover_rate=0.35,
            baseline_absenteeism_rate=0.04,
            horizon="short_0_3m",
            n_simulations=1000,
        )
        self.assertFalse(f_res["is_observed_data"])
        self.assertLess(f_res["projected_annual_turnover"]["p05"], f_res["projected_annual_turnover"]["p95"])


if __name__ == "__main__":
    unittest.main()
