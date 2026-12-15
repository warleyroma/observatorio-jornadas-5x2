import json
from urllib.request import urlopen, Request
from datetime import datetime, timezone
import pandas as pd
from observatorio_5x2.config.settings import CLEAN_DIR, METADATA_DIR
from observatorio_5x2.validation.schemas import LineageMetadata
from observatorio_5x2.validation.quality import DataQualityAuditor


class IpeadataConnector:
    """Conector oficial para a API OData v4 do Ipeadata (IPEA)."""

    BASE_URL = "http://www.ipeadata.gov.br/api/odata4"

    def fetch_series(self, series_code: str, timeout: float = 30.0) -> pd.DataFrame:
        url = f"{self.BASE_URL}/ValoresSerie(SERCODIGO='{series_code}')"
        req = Request(url, headers={"User-Agent": "Observatorio5x2/0.2"})
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        values = payload.get("value", [])
        if not values:
            raise ValueError(f"Série Ipeadata '{series_code}' retornou vazia.")

        rows = [
            {
                "source_system": "IPEADATA",
                "series_code": str(item.get("SERCODIGO", series_code)),
                "reference_date": str(item.get("VALDATA", ""))[:10],
                "territory_code": str(item.get("TERCODIGO", "BR")),
                "level_name": str(item.get("NIVNOME", "Brasil")),
                "value": float(item["VALVALOR"]) if item.get("VALVALOR") is not None else None,
                "is_observed": True,
            }
            for item in values
        ]
        return pd.DataFrame(rows)

    def run_pipeline(self, series_code: str, dataset_id: str) -> tuple[pd.DataFrame, dict]:
        df = self.fetch_series(series_code)
        audit = DataQualityAuditor.audit_dataframe(
            df,
            key_columns=["series_code", "reference_date", "territory_code"],
        )
        lineage = LineageMetadata(
            dataset_id=dataset_id,
            layer="clean",
            source_system=f"IPEADATA OData ({series_code})",
            extraction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            record_count=len(df),
            is_observed_data=True,
            notes="Série histórica macroeconômica oficial Ipeadata.",
        )
        out_path = CLEAN_DIR / f"{dataset_id}.csv"
        DataQualityAuditor.save_with_lineage(df, out_path, METADATA_DIR, lineage)
        return df, audit
