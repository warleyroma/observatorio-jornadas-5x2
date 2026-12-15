import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.ingestion.historical_pipeline import (
    HistoricalIngestionOrchestrator,
    RECOMMENDED_WINDOW,
    DEFAULT_SERIES_SPECS,
)
from observatorio_5x2.models.historical_forecaster import HistoricalTimeSeriesForecaster
from observatorio_5x2.api.service import ObservatoryService


def main():
    print("=== PIPELINE COMPLETO: INGESTÃO + PREVISÃO EMPÍRICA + SUMÁRIO EXECUTIVO ===")
    if "--skip-live" not in sys.argv:
        orch = HistoricalIngestionOrchestrator()
        manifest = orch.ingest_series_list(DEFAULT_SERIES_SPECS, RECOMMENDED_WINDOW)
        for item in manifest["series_results"]:
            print(f"[INGESTÃO] {item['dataset_id']} -> status={item['status']} | linhas={item.get('rows', 0)}")

        forecaster = HistoricalTimeSeriesForecaster(seed=42)
        fc = forecaster.run_on_ingested_clean_dir(horizon_steps=8)
        print(f"[PREVISÃO EMPÍRICA] Séries projetadas={fc['series_forecasted']} | JSON={fc['forecast_json']}")

    svc = ObservatoryService(seed=42)
    rep = svc.run_executive_report()
    print(f"[EXECUTIVO] Artefatos={list(rep['artifacts'].keys())}")

    print("\n=== EXECUTANDO TODOS OS TESTES UNITÁRIOS ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
