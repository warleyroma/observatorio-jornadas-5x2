import unittest
import pandas as pd
from observatorio_5x2.ingestion.historical_pipeline import (
    HistoricalIngestionOrchestrator,
    SeriesIngestSpec,
    ResearchWindowSpec,
    RECOMMENDED_WINDOW,
)


def _spec(connector_type="sidra"):
    return SeriesIngestSpec(
        dataset_id="test_ds",
        connector_type=connector_type,
        description="desc",
        series_or_table="1234",
        variable="5678",
    )


class TestAssessSourceStatus(unittest.TestCase):
    def test_empty_dataframe_returns_empty(self):
        spec = _spec("sidra")
        df = pd.DataFrame(columns=["period_code", "value"])
        status, note = HistoricalIngestionOrchestrator._assess_source_status(
            df, {"passed": True}, spec, RECOMMENDED_WINDOW
        )
        self.assertEqual(status, "empty")
        self.assertIsInstance(note, str)

    def test_failed_audit_returns_not_validated(self):
        spec = _spec("sidra")
        df = pd.DataFrame({"period_code": ["202001", "202002"], "value": [1.0, 2.0]})
        status, note = HistoricalIngestionOrchestrator._assess_source_status(
            df, {"passed": False}, spec, RECOMMENDED_WINDOW
        )
        self.assertEqual(status, "not_validated")

    def test_success_with_recent_periods(self):
        spec = _spec("sidra")
        # Períodos recentes dentro da janela -> success
        df = pd.DataFrame(
            {"period_code": ["2026-10", "2026-11", "2026-12"], "value": [1.0, 2.0, 3.0]}
        )
        status, note = HistoricalIngestionOrchestrator._assess_source_status(
            df, {"passed": True}, spec, RECOMMENDED_WINDOW
        )
        self.assertEqual(status, "success")

    def test_outdated_when_last_period_before_window(self):
        spec = _spec("sidra")
        # Períodos antigos (2016), bem antes do fim da janela (2026-12) -> outdated
        df = pd.DataFrame(
            {"period_code": ["2016-01", "2016-02", "2016-03", "2016-04"], "value": [1.0, 2.0, 3.0, 4.0]}
        )
        status, note = HistoricalIngestionOrchestrator._assess_source_status(
            df, {"passed": True}, spec, RECOMMENDED_WINDOW
        )
        self.assertEqual(status, "outdated")

    def test_partial_when_single_period(self):
        spec = _spec("sidra")
        df = pd.DataFrame({"period_code": ["202501"], "value": [1.0]})
        status, note = HistoricalIngestionOrchestrator._assess_source_status(
            df, {"passed": True}, spec, RECOMMENDED_WINDOW
        )
        self.assertEqual(status, "partial")


if __name__ == "__main__":
    unittest.main()
