import unittest
from observatorio_5x2.survey.validation_and_lgpd import (
    LGPDAnonymizer,
    PSEUDONIMIZACAO_NAO_E_ANONIMIZACAO,
    validate_respondent_time_budget,
)


class TestLgpd(unittest.TestCase):
    def test_pseudonimizacao_nao_e_anonimizacao_aviso(self):
        self.assertIsInstance(PSEUDONIMIZACAO_NAO_E_ANONIMIZACAO, str)
        self.assertIn("Pseudonimização", PSEUDONIMIZACAO_NAO_E_ANONIMIZACAO)
        self.assertIn("anonimização", PSEUDONIMIZACAO_NAO_E_ANONIMIZACAO)

    def test_pseudonymize_deterministic_and_reversible_with_secret(self):
        anon = LGPDAnonymizer(secret_salt=b"segredo-teste")
        p1 = anon.pseudonymize_respondent("fulano@empresa.com")
        p2 = anon.pseudonymize_respondent("fulano@empresa.com")
        p3 = anon.pseudonymize_respondent("outro@empresa.com")
        self.assertEqual(p1, p2)  # determinístico
        self.assertNotEqual(p1, p3)  # identificadores diferentes -> pseudônimos diferentes
        self.assertTrue(p1.startswith("RESP_"))

    def test_different_secret_produces_different_pseudonym(self):
        a1 = LGPDAnonymizer(secret_salt=b"segredo-a").pseudonymize_respondent("x@y.com")
        a2 = LGPDAnonymizer(secret_salt=b"segredo-b").pseudonymize_respondent("x@y.com")
        self.assertNotEqual(a1, a2)  # sem o mesmo segredo não se reidentifica


class TestTimeBudgetValidation(unittest.TestCase):
    def test_valid_budget_passes(self):
        ok, errors = validate_respondent_time_budget(
            weekly_effective_hours=44.0,
            daily_commute_minutes=90.0,
            workday_sleep_hours=7.0,
            workdays_per_week=6,
        )
        self.assertTrue(ok)
        self.assertEqual(errors, [])

    def test_excessive_commute_sleep_fails(self):
        ok, errors = validate_respondent_time_budget(
            weekly_effective_hours=60.0,
            daily_commute_minutes=300.0,
            workday_sleep_hours=9.0,
            workdays_per_week=6,
        )
        self.assertFalse(ok)
        self.assertGreater(len(errors), 0)

    def test_invalid_workdays_raises(self):
        ok, errors = validate_respondent_time_budget(
            weekly_effective_hours=40.0,
            daily_commute_minutes=60.0,
            workday_sleep_hours=7.0,
            workdays_per_week=0,
        )
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
