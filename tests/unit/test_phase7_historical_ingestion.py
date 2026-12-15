import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd

from observatorio_5x2.ingestion.historical_pipeline import (
    HistoricalIngestionOrchestrator,
    SeriesIngestSpec,
    RECOMMENDED_WINDOW,
)


class TestHistoricalIngestion(unittest.TestCase):
    def test_manifest_and_audit_with_mocked_connectors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            orch = HistoricalIngestionOrchestrator(
                clean_dir=base / "clean",
                analytical_dir=base / "analytical",
                metadata_dir=base / "metadata",
            )
            mock_df = pd.DataFrame(
                {
                    "series_code": ["PNADC12_TDESOC12", "PNADC12_TDESOC12"],
                    "reference_date": ["2024-01-01", "2024-04-01"],
                    "territory_code": ["BR", "BR"],
                    "value": [7.9, 7.5],
                    "is_observed": [True, True],
                }
            )
            specs = [
                SeriesIngestSpec(
                    dataset_id="mock_desocupacao",
                    connector_type="ipeadata",
                    description="Série mockada de teste",
                    series_or_table="PNADC12_TDESOC12",
                    is_observed_data=True,
                    directly_identifies_5x2=False,
                )
            ]
            with patch.object(orch, "_fetch_one", return_value=mock_df):
                manifest = orch.ingest_series_list(specs, RECOMMENDED_WINDOW)

            self.assertFalse(manifest["any_official_source_identifies_5x2_directly"])
            self.assertTrue(Path(manifest["manifest_path"]).exists())
            file_info = manifest["files"]["mock_desocupacao"]
            self.assertTrue(file_info["audit_passed"])
            self.assertTrue(file_info["is_observed_data"])
            self.assertEqual(len(file_info["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
