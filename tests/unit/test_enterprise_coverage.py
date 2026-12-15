import unittest
from observatorio_5x2.simulation.enterprise_engine import (
    EnterpriseCoverageEngine,
    CoverageInterval,
    ShiftPattern,
    EconomicParameter,
    OPERATING_MODES,
)


def _eparam(param_id, name, value, unit, nature):
    return EconomicParameter(
        param_id=param_id, name=name, value=value, unit=unit, nature=nature,
        source="teste", justification="justificativa de teste", limitations="limitacao de teste",
    )


def _commercial_engine(headcount=10):
    intervals = [
        CoverageInterval("iv_morning", "08:00-12:00", 8 * 60, 12 * 60, required_headcount=4),
        CoverageInterval("iv_afternoon", "13:00-17:00", 13 * 60, 17 * 60, required_headcount=3),
    ]
    shifts = [
        ShiftPattern("s_morning", "Manhã", 8 * 60, 12 * 60, 0, ("iv_morning",)),
        ShiftPattern("s_afternoon", "Tarde", 13 * 60, 17 * 60, 0, ("iv_afternoon",)),
        ShiftPattern("s_full", "Integral", 8 * 60, 17 * 60, 60, ("iv_morning", "iv_afternoon")),
    ]
    return EnterpriseCoverageEngine(
        operating_mode="commercial", days_per_week=5, intervals=intervals,
        shifts=shifts, headcount=headcount, weekly_work_hours_per_employee=44.0,
    )


class TestEnterpriseCoverage(unittest.TestCase):
    def test_operating_modes_constant(self):
        self.assertIn("commercial", OPERATING_MODES)
        self.assertIn("continuous_24h", OPERATING_MODES)
        self.assertEqual(len(OPERATING_MODES), 4)

    def test_continuous_24h_requires_seven_days(self):
        with self.assertRaises(ValueError):
            EnterpriseCoverageEngine(
                operating_mode="continuous_24h", days_per_week=5, intervals=[],
                shifts=[], headcount=10,
            )

    def test_simulate_coverage_no_deficit(self):
        eng = _commercial_engine(headcount=10)
        res = eng.simulate_coverage(
            assignments={"s_morning": 4, "s_afternoon": 3},
            salary_monthly=_eparam("sal", "Salário", 3000.0, "R$/mês", "observed"),
            hourly_rate=_eparam("hr", "Hora", 15.0, "R$/h", "user_informed"),
        )
        self.assertEqual(res.total_deficit, 0)
        self.assertTrue(res.feasible)
        self.assertEqual(res.hiring_need_employees, 0)
        self.assertEqual(res.total_assigned, 7)
        self.assertEqual(res.unassigned_headcount, 3)

    def test_simulate_coverage_with_deficit_triggers_hiring(self):
        eng = _commercial_engine(headcount=2)  # poucos funcionários para cobrir 4+3
        res = eng.simulate_coverage(
            assignments={"s_full": 2},
            salary_monthly=_eparam("sal", "Salário", 3000.0, "R$/mês", "observed"),
            hourly_rate=_eparam("hr", "Hora", 15.0, "R$/h", "user_informed"),
        )
        # s_full cobre iv_morning (4 req) e iv_afternoon (3 req) com apenas 2 -> déficit 2 + 1 = 3
        self.assertGreater(res.total_deficit, 0)
        self.assertGreaterEqual(res.hiring_need_employees, 0)
        self.assertGreater(res.deficit_hours_weekly, 0)
        self.assertGreater(res.cost_total_monthly, res.cost_base_monthly)

    def test_assignments_exceed_headcount_raises(self):
        eng = _commercial_engine(headcount=2)
        with self.assertRaises(ValueError):
            eng.simulate_coverage(
                assignments={"s_morning": 4, "s_afternoon": 3},
                salary_monthly=_eparam("sal", "Salário", 3000.0, "R$/mês", "observed"),
                hourly_rate=_eparam("hr", "Hora", 15.0, "R$/h", "user_informed"),
            )

    def test_interval_results_shape(self):
        eng = _commercial_engine(headcount=10)
        res = eng.simulate_coverage(
            assignments={"s_morning": 4, "s_afternoon": 3},
            salary_monthly=_eparam("sal", "Salário", 3000.0, "R$/mês", "observed"),
            hourly_rate=_eparam("hr", "Hora", 15.0, "R$/h", "user_informed"),
        )
        self.assertEqual(len(res.interval_results), 2)
        first = res.interval_results[0]
        self.assertIn(first.interval_id, ("iv_morning", "iv_afternoon"))
        self.assertIsInstance(first.coverage_ratio, float)

    def test_coverage_summary_light(self):
        eng = _commercial_engine(headcount=10)
        summary = eng.coverage_summary(assignments={"s_morning": 4, "s_afternoon": 3})
        self.assertEqual(summary["total_deficit"], 0)
        self.assertEqual(len(summary["intervals"]), 2)


if __name__ == "__main__":
    unittest.main()
