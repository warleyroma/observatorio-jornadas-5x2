import unittest
from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, REGIMES


def _base(**overrides):
    data = dict(
        scenario_name="Base",
        schedule_regime="5x2",
        weekly_contracted_hours=40.0,
        consecutive_days_off=True,
        worker_choice_autonomy=True,
        daily_commute_hours=1.0,
        sector="Comércio varejista",
        firm_size="Média",
        continuous_operation=False,
        horizon="medium_3_12m",
    )
    data.update(overrides)
    return ScenarioConfig(**data)


class TestScenarioValidation(unittest.TestCase):
    def test_all_regimes_accepted(self):
        for regime in REGIMES:
            cfg = _base(schedule_regime=regime)
            self.assertEqual(cfg.schedule_regime, regime)

    def test_valid_scenario_no_errors(self):
        cfg = _base()
        self.assertEqual(cfg.validate(), [])
        self.assertTrue(cfg.is_valid())

    def test_workdays_plus_rest_must_be_seven(self):
        cfg = _base(workdays_per_week=5, rest_days_per_week=3)  # 8 != 7
        errors = cfg.validate()
        self.assertTrue(any("deve ser 7" in e for e in errors))

    def test_daily_times_workdays_must_equal_weekly(self):
        cfg = _base(weekly_contracted_hours=40.0, workdays_per_week=5, rest_days_per_week=2)
        # daily_work_hours auto = 40/5 = 8.0 -> 8*5 = 40 OK. Now break consistency:
        cfg = _base(weekly_contracted_hours=44.0, workdays_per_week=5, rest_days_per_week=2)
        # daily_work_hours = 44/5 = 8.8 -> 8.8*5 = 44 OK (consistent by construction).
        # To force inconsistency, set explicit daily_work_hours mismatched:
        cfg = _base(weekly_contracted_hours=40.0, workdays_per_week=5, rest_days_per_week=2,
                    daily_work_hours=10.0)
        errors = cfg.validate()
        self.assertTrue(any("Inconsistência de carga" in e for e in errors))

    def test_end_before_start_raises_error(self):
        cfg = _base(start_time="17:00", end_time="08:00")
        errors = cfg.validate()
        self.assertTrue(any("end_time deve ser posterior" in e for e in errors))

    def test_turno_mismatch_daily_hours(self):
        # 8:00-12:00 com 30min break = 3.5h, mas daily_work_hours = 8.0 -> mismatch
        cfg = _base(start_time="08:00", end_time="12:00", break_minutes=30,
                    daily_work_hours=8.0, workdays_per_week=5, rest_days_per_week=2)
        errors = cfg.validate()
        self.assertTrue(any("Turno:" in e for e in errors))

    def test_negative_commute_rejected(self):
        with self.assertRaises(ValueError):
            _base(daily_commute_hours=-1.0)

    def test_invalid_regime_raises_in_post_init(self):
        with self.assertRaises(ValueError):
            _base(schedule_regime="4x3")

    def test_formatted_fields(self):
        cfg = _base(weekly_contracted_hours=40.0, workdays_per_week=5, rest_days_per_week=2)
        self.assertEqual(cfg.weekly_work_hours_formatted, "40h00min")
        self.assertEqual(cfg.daily_work_hours_formatted, "08h00min")


if __name__ == "__main__":
    unittest.main()
