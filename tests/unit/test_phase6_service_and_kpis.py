import unittest
import tempfile
from pathlib import Path
from observatorio_5x2.api.service import ObservatoryService
from observatorio_5x2.indicators.kpis import ObservatoryIndicatorBuilder


class TestPhase6ServiceAndKPIs(unittest.TestCase):
    def test_indicators_preserve_observed_flag(self):
        recs = ObservatoryIndicatorBuilder.build_worker_kpis(
            avg_daily_work_hours=7.2,
            avg_commute_hours=1.5,
            avg_sleep_hours=6.8,
            avg_free_time_hours=3.5,
            wellbeing_score_0_10=6.6,
            evidence_origin="simulated",
        )
        df = ObservatoryIndicatorBuilder.to_dataframe(recs)
        self.assertEqual(len(df), 5)
        self.assertTrue((df["is_observed_data"] == False).all())
        self.assertTrue((df["evidence_origin"] == "simulated").all())
        self.assertTrue((df["is_user_input"] == False).all())

    def test_executive_report_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = ObservatoryService(seed=42)
            rep = svc.run_executive_report(output_dir=Path(tmpdir))
            self.assertFalse(rep["is_observed_data"])
            self.assertFalse(rep["any_official_source_identifies_5x2_directly"])
            self.assertTrue(Path(rep["artifacts"]["scenarios_comparison_csv"]).exists())
            self.assertTrue(Path(rep["artifacts"]["worker_kpis_csv"]).exists())
            self.assertTrue(Path(rep["artifacts"]["executive_summary_json"]).exists())


if __name__ == "__main__":
    unittest.main()
