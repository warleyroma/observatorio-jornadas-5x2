import unittest
from observatorio_5x2.processing.local_data_pipeline import classify_schedule_regime, REGIME_CLASSIFICATIONS


class TestScheduleClassification(unittest.TestCase):
    def test_declared_regime_used_directly(self):
        res = classify_schedule_regime(
            workdays_per_week=5, rest_days_per_week=2, declared_regime="5x2"
        )
        self.assertEqual(res["regime_classification"], "5x2")
        self.assertEqual(res["declared_basis"], "declared")
        self.assertTrue(res["is_explicit_declaration"])
        self.assertEqual(res["workdays_per_week"], 5)
        self.assertEqual(res["rest_days_per_week"], 2)

    def test_declared_6x1(self):
        res = classify_schedule_regime(
            workdays_per_week=6, rest_days_per_week=1, declared_regime="6x1"
        )
        self.assertEqual(res["regime_classification"], "6x1")
        self.assertEqual(res["declared_basis"], "declared")

    def test_structural_6x1_without_declaration(self):
        # 6 trabalhados + 1 descanso é estruturalmente 6x1 mesmo sem declaração.
        res = classify_schedule_regime(workdays_per_week=6, rest_days_per_week=1)
        self.assertEqual(res["regime_classification"], "6x1")
        self.assertEqual(res["declared_basis"], "structural")
        self.assertFalse(res["is_explicit_declaration"])

    def test_undeclared_non_6x1_is_unknown_not_5x2(self):
        # Nunca se infere 5x2 a partir de "não é 6x1".
        res = classify_schedule_regime(workdays_per_week=5, rest_days_per_week=2)
        self.assertEqual(res["regime_classification"], "unknown")
        self.assertEqual(res["declared_basis"], "none")
        self.assertFalse(res["is_explicit_declaration"])

    def test_undeclared_12x36_is_unknown(self):
        res = classify_schedule_regime(workdays_per_week=4, rest_days_per_week=3)
        self.assertEqual(res["regime_classification"], "unknown")

    def test_invalid_declared_regime_raises(self):
        with self.assertRaises(ValueError):
            classify_schedule_regime(workdays_per_week=5, rest_days_per_week=2, declared_regime="4x3")

    def test_workdays_plus_rest_must_be_seven(self):
        with self.assertRaises(ValueError):
            classify_schedule_regime(workdays_per_week=5, rest_days_per_week=3)
        with self.assertRaises(ValueError):
            classify_schedule_regime(workdays_per_week=8, rest_days_per_week=1)

    def test_all_regime_classifications_valid(self):
        for regime in REGIME_CLASSIFICATIONS:
            res = classify_schedule_regime(
                workdays_per_week=5, rest_days_per_week=2, declared_regime=regime
            )
            self.assertEqual(res["regime_classification"], regime)


if __name__ == "__main__":
    unittest.main()
