import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from observatorio_5x2.models.historical_forecaster import HistoricalTimeSeriesForecaster
from observatorio_5x2.processing.local_data_pipeline import LocalEmpiricalDataPipeline


class TestPhase8ForecastLocalAndUI(unittest.TestCase):
    def test_historical_forecaster_backtest_and_epistemic_flags(self):
        rng = np.random.default_rng(42)
        periods = [f"20200{q}" for q in range(1, 5)] + [f"20210{q}" for q in range(1, 5)] + [
            f"20220{q}" for q in range(1, 5)
        ] + [f"20230{q}" for q in range(1, 5)]
        values = 40.0 + 0.05 * np.arange(len(periods)) + rng.normal(0, 0.1, len(periods))
        df = pd.DataFrame({"period_code": periods, "period_label": periods, "value": values})

        fc = HistoricalTimeSeriesForecaster(seed=42)
        res = fc.forecast_dataframe(df, dataset_id="test_horas", horizon_steps=4, period_season=4)
        self.assertFalse(res.is_observed_data)
        self.assertFalse(res.directly_identifies_5x2)
        self.assertEqual(len(res.forecast_table), 4)
        self.assertGreaterEqual(res.backtest_mae, 0.0)
        for row in res.forecast_table:
            self.assertLessEqual(row["p05"], row["p95"])

    def test_local_rais_and_survey_ingestion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            raw_dir = base / "raw"
            clean_dir = base / "clean"
            analytical_dir = base / "analytical"
            meta_dir = base / "metadata"
            raw_dir.mkdir()

            rais_f = raw_dir / "rais_2025.csv"
            rais_f.write_text(
                "Município;CNAE 2.0 Classe;CBO Ocupação 2002;Qtd Hora Contr;Vl Remun Média Nom;Tamanho Estabelecimento;Vínculo Ativo 31/12\n"
                "210530;47113;521110;44;2100,00;5;1\n",
                encoding="latin1",
            )
            res_r = LocalEmpiricalDataPipeline.ingest_rais_directory(raw_dir, clean_dir, analytical_dir, meta_dir)
            self.assertEqual(res_r["status"], "ingested")
            self.assertTrue(res_r["audit_passed"])

            surv_f = raw_dir / "pesquisa_t0.csv"
            pd.DataFrame(
                [
                    {
                        "respondent_id": "RESP_1",
                        "wave": "T0",
                        "escala_atual": "6x1",
                        "horas_semanais": 44.0,
                        "deslocamento_min": 90.0,
                        "sono_dias_uteis": 6.5,
                    },
                    {
                        "respondent_id": "RESP_2",
                        "wave": "T0",
                        "escala_atual": "5x2",
                        "horas_semanais": 70.0,
                        "deslocamento_min": 300.0,
                        "sono_dias_uteis": 9.0,
                    },
                ]
            ).to_csv(surv_f, index=False)
            res_s = LocalEmpiricalDataPipeline.validate_and_ingest_survey_csv(surv_f, clean_dir, meta_dir)
            self.assertEqual(res_s["valid_rows"], 1)
            self.assertEqual(res_s["rejected_rows"], 1)

    def test_all_python_files_compile_cleanly(self):
        repo_root = Path(__file__).resolve().parents[2]
        for py_file in repo_root.rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            compile(source, str(py_file), "exec")


if __name__ == "__main__":
    unittest.main()
