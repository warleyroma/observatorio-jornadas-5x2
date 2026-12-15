import unittest
import pandas as pd
from observatorio_5x2.survey.instrument import SURVEY_INSTRUMENT, get_questionnaire_by_wave
from observatorio_5x2.survey.sampling import StratifiedSurveySampler
from observatorio_5x2.survey.validation_and_lgpd import LGPDAnonymizer, validate_respondent_time_budget


class TestPhase3OriginalSurvey(unittest.TestCase):
    def test_instrument_covers_all_required_waves_and_domains(self):
        q_t0 = get_questionnaire_by_wave("T0")
        q_t3 = get_questionnaire_by_wave("T3")
        q_t12 = get_questionnaire_by_wave("T12")

        self.assertGreaterEqual(len(q_t0), 25)
        self.assertGreater(len(q_t0), len(q_t3))
        self.assertIn("B09", [q.question_id for q in q_t12])
        self.assertIn("B10", [q.question_id for q in q_t12])

        ids = [q.question_id for q in SURVEY_INSTRUMENT]
        self.assertEqual(len(ids), len(set(ids)), "IDs de perguntas devem ser únicos.")

    def test_sample_size_and_raking_calibration(self):
        sizes = StratifiedSurveySampler.compute_sample_size(
            margin_of_error=0.015,
            confidence_z=1.96,
            expected_proportion=0.5,
            design_effect=1.5,
            expected_attrition_t12=0.35,
        )
        self.assertEqual(sizes["n_required_valid_t12"], 6403)
        self.assertEqual(sizes["n_target_recruitment_t0"], 9851)

        sample = pd.DataFrame(
            {
                "regiao": ["Nordeste", "Nordeste", "Sudeste", "Sudeste"],
                "sexo": ["Feminino", "Masculino", "Feminino", "Masculino"],
                "base_weight": [1.0, 1.0, 1.0, 1.0],
            }
        )
        margins = {
            "regiao": {"Nordeste": 27000.0, "Sudeste": 43000.0},
            "sexo": {"Feminino": 32000.0, "Masculino": 38000.0},
        }
        cal_weights = StratifiedSurveySampler.rake_post_stratification(sample, margins)
        sample["w"] = cal_weights

        self.assertAlmostEqual(sample.loc[sample["regiao"] == "Nordeste", "w"].sum(), 27000.0, places=2)
        self.assertAlmostEqual(sample.loc[sample["regiao"] == "Sudeste", "w"].sum(), 43000.0, places=2)
        self.assertAlmostEqual(sample.loc[sample["sexo"] == "Feminino", "w"].sum(), 32000.0, places=2)
        self.assertAlmostEqual(sample.loc[sample["sexo"] == "Masculino", "w"].sum(), 38000.0, places=2)

    def test_lgpd_pseudonymization_and_time_budget_validation(self):
        anon = LGPDAnonymizer(secret_salt=b"chave_secreta_observatorio_5x2")
        p1 = anon.pseudonymize_respondent(" trabalhador@exemplo.com ")
        p2 = anon.pseudonymize_respondent("TRABALHADOR@EXEMPLO.COM")
        self.assertEqual(p1, p2)
        self.assertTrue(p1.startswith("RESP_"))
        self.assertNotIn("exemplo.com", p1)

        valid_ok, errs_ok = validate_respondent_time_budget(
            weekly_effective_hours=44.0,
            daily_commute_minutes=90.0,
            workday_sleep_hours=7.0,
            workdays_per_week=5,
        )
        self.assertTrue(valid_ok)
        self.assertEqual(errs_ok, [])

        valid_bad, errs_bad = validate_respondent_time_budget(
            weekly_effective_hours=60.0,
            daily_commute_minutes=240.0,
            workday_sleep_hours=9.0,
            workdays_per_week=5,
        )
        self.assertFalse(valid_bad)
        self.assertGreater(len(errs_bad), 0)


if __name__ == "__main__":
    unittest.main()
