import unittest
from observatorio_5x2.models.predictive_engine import (
    compute_time_budget,
    compare_6x1_to_5x2_time_impact,
    sensitivity_analysis,
    fmt_hours_minutes,
    parse_hhmm,
    WorkerScheduleDistribution,
    DailySchedule,
    TimeBudgetResult,
)


def _six_by_one_44h() -> WorkerScheduleDistribution:
    return WorkerScheduleDistribution(
        regime_id="reg_6x1_44",
        regime_name="6x1 44h",
        regime_classification="6x1",
        workdays_per_week=6,
        rest_days_per_week=1,
        daily_work_hours=44.0 / 6.0,
        weekly_work_hours=44.0,
        daily_commute_minutes=90,
    )


def _five_by_two_40h() -> WorkerScheduleDistribution:
    return WorkerScheduleDistribution(
        regime_id="reg_5x2_40",
        regime_name="5x2 40h",
        regime_classification="5x2",
        workdays_per_week=5,
        rest_days_per_week=2,
        daily_work_hours=8.0,
        weekly_work_hours=40.0,
        daily_commute_minutes=60,
    )


class TestTimeBudgetFormatting(unittest.TestCase):
    def test_fmt_hours_minutes(self):
        self.assertEqual(fmt_hours_minutes(8.5), "08h30min")
        self.assertEqual(fmt_hours_minutes(7.333333), "07h20min")
        self.assertEqual(fmt_hours_minutes(0.0), "00h00min")
        self.assertEqual(fmt_hours_minutes(-1.25), "-01h15min")

    def test_parse_hhmm(self):
        self.assertEqual(parse_hhmm("08:30"), 510)
        self.assertEqual(parse_hhmm("00:00"), 0)
        self.assertEqual(parse_hhmm("23:59"), 23 * 60 + 59)
        self.assertIsNone(parse_hhmm(None))
        with self.assertRaises(ValueError):
            parse_hhmm("25:00")
        with self.assertRaises(ValueError):
            parse_hhmm("abc")


class TestTimeBudgetDailyAndWeekly(unittest.TestCase):
    def test_workday_budget_feasible_and_unallocated(self):
        res = compute_time_budget(
            _six_by_one_44h(), horizon="daily", day_type="workday",
            sleep_hours_workday=6.5, sleep_hours_rest_day=8.0,
        )
        self.assertIsInstance(res, TimeBudgetResult)
        self.assertEqual(res.day_type, "workday")
        self.assertTrue(res.feasible)
        # 24h - (trabalho 7.333 + deslocamento 1.5 + sono 6.5 + fixos) >= 0
        self.assertGreaterEqual(res.unallocated_h, -1e-6)
        self.assertAlmostEqual(res.total_committed_h + res.unallocated_h, 24.0, places=4)

    def test_rest_day_budget(self):
        res = compute_time_budget(
            _six_by_one_44h(), horizon="daily", day_type="rest_day",
            sleep_hours_workday=6.5, sleep_hours_rest_day=8.0,
        )
        self.assertEqual(res.day_type, "rest_day")
        self.assertTrue(res.feasible)
        self.assertEqual(res.components.trabalho_h, 0.0)

    def test_weekly_budget_preserves_168h(self):
        res = compute_time_budget(
            _six_by_one_44h(), horizon="weekly", day_type="both",
            sleep_hours_workday=6.5, sleep_hours_rest_day=8.0,
        )
        self.assertEqual(res.day_type, "weekly")
        self.assertTrue(res.feasible)
        self.assertAlmostEqual(res.total_committed_h + res.unallocated_h, 168.0, places=4)

    def test_monthly_budget_uses_weeks_per_month(self):
        res = compute_time_budget(
            _six_by_one_44h(), horizon="monthly", day_type="both",
            sleep_hours_workday=6.5, sleep_hours_rest_day=8.0,
        )
        self.assertEqual(res.day_type, "monthly")
        self.assertTrue(res.feasible)
        # unallocated mensal ≈ semanal * WEEKS_PER_MONTH
        weekly = compute_time_budget(
            _six_by_one_44h(), horizon="weekly", day_type="both",
            sleep_hours_workday=6.5, sleep_hours_rest_day=8.0,
        )
        from observatorio_5x2.models.predictive_engine import WEEKS_PER_MONTH
        self.assertAlmostEqual(res.unallocated_h, weekly.unallocated_h * WEEKS_PER_MONTH, places=4)

    def test_infeasible_when_sleep_excessive(self):
        res = compute_time_budget(
            _six_by_one_44h(), horizon="daily", day_type="workday",
            sleep_hours_workday=20.0, sleep_hours_rest_day=8.0,
        )
        self.assertFalse(res.feasible)


class TestCompareRegimes(unittest.TestCase):
    def test_compare_6x1_to_5x2_structure(self):
        result = compare_6x1_to_5x2_time_impact(
            _six_by_one_44h(), _five_by_two_40h(),
            sleep_hours_workday=6.5, sleep_hours_rest_day=8.0,
        )
        self.assertFalse(result["is_observed_data"])
        self.assertEqual(result["evidence_type"], "time_budget_simulation_hypothetical")
        self.assertIn("epistemic_note", result)
        self.assertIn("budget_a_weekly", result)
        self.assertIn("budget_b_weekly", result)
        self.assertIsInstance(result["parameters_used"], dict)
        self.assertEqual(result["regime_a"]["regime_classification"], "6x1")
        self.assertEqual(result["regime_b"]["regime_classification"], "5x2")

    def test_compare_invalid_regime_raises(self):
        bad = WorkerScheduleDistribution(
            regime_id="bad", regime_name="bad", regime_classification="inexistente",
            workdays_per_week=5, rest_days_per_week=2,
            daily_work_hours=8.0, weekly_work_hours=40.0,
        )
        with self.assertRaises(ValueError):
            compare_6x1_to_5x2_time_impact(bad, _five_by_two_40h())


class TestSensitivityAnalysis(unittest.TestCase):
    def test_sensitivity_analysis_returns_dataframe(self):
        def model(a=1.0, b=2.0):
            return {"mean": a * 3.0 + b, "p95": a * 5.0}

        df = sensitivity_analysis(
            base_callable=model,
            param_variations={"a": [0.5, 1.0, 1.5], "b": [1.0, 2.0]},
            output_key="mean",
            fixed_kwargs={},
        )
        self.assertIn("parameter", df.columns)
        self.assertIn("output_value", df.columns)
        self.assertEqual(len(df), 5)
        # output_value for a=1.0, b=2.0 -> 1.0*3+2 = 5.0
        row = df[(df["parameter"] == "a") & (df["value"] == 1.0)].iloc[0]
        self.assertAlmostEqual(row["output_value"], 5.0)

    def test_sensitivity_analysis_unknown_param_raises(self):
        def model(x=1.0):
            return x

        with self.assertRaises(ValueError):
            sensitivity_analysis(model, {"inexistente": [1.0]})


if __name__ == "__main__":
    unittest.main()
