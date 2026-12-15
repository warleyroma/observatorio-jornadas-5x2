import json
from urllib.request import urlopen, Request
from datetime import datetime, timezone
import pandas as pd
from observatorio_5x2.config.settings import CLEAN_DIR, METADATA_DIR
from observatorio_5x2.validation.schemas import LineageMetadata
from observatorio_5x2.validation.quality import DataQualityAuditor


class IBGESidraConnector:
    """Conector oficial para a API REST do SIDRA / IBGE."""

    BASE_URL = "https://apisidra.ibge.gov.br/values"

    def build_url(
        self,
        table: str = "4093",
        territorial_level: str = "1",
        territories: str = "all",
        variable: str = "4090",
        periods: str = "last%208",
    ) -> str:
        return (
            f"{self.BASE_URL}/t/{table}/n{territorial_level}/{territories}"
            f"/v/{variable}/p/{periods}?formato=json"
        )

    def fetch_raw(self, url: str, timeout: float = 30.0) -> list[dict]:
        req = Request(url, headers={"User-Agent": "Observatorio5x2/0.2"})
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, list) or len(data) < 2:
            raise ValueError("Resposta inesperada ou vazia da API SIDRA/IBGE.")
        return data

    def parse_sidra_response(self, raw_records: list[dict], source_tag: str) -> pd.DataFrame:
        rows = raw_records[1:]
        parsed = []
        for r in rows:
            val_str = str(r.get("V", "")).strip()
            try:
                val = float(val_str) if val_str not in ("", "-", "...", "X", "None") else None
            except ValueError:
                val = None

            parsed.append(
                {
                    "source_system": "IBGE_SIDRA",
                    "source_tag": source_tag,
                    "territory_code": str(r.get("D1C", "")),
                    "territory_name": str(r.get("D1N", "")),
                    "variable_code": str(r.get("D2C", "")),
                    "variable_name": str(r.get("D2N", "")),
                    "period_code": str(r.get("D3C", "")),
                    "period_label": str(r.get("D3N", "")),
                    "unit": str(r.get("MN", "")),
                    "value": val,
                    "is_observed": True,
                }
            )
        return pd.DataFrame(parsed)

    def run_pipeline(
        self,
        dataset_id: str = "pnadc_ocupados_brasil",
        table: str = "4093",
        territorial_level: str = "1",
        territories: str = "all",
        variable: str = "4090",
        periods: str = "last%208",
    ) -> tuple[pd.DataFrame, dict]:
        url = self.build_url(table, territorial_level, territories, variable, periods)
        raw_data = self.fetch_raw(url)
        df_clean = self.parse_sidra_response(raw_data, source_tag=f"SIDRA_T{table}")

        audit = DataQualityAuditor.audit_dataframe(
            df_clean,
            key_columns=["territory_code", "variable_code", "period_code"],
        )

        lineage = LineageMetadata(
            dataset_id=dataset_id,
            layer="clean",
            source_system=f"IBGE SIDRA API ({url})",
            extraction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            record_count=len(df_clean),
            is_observed_data=True,
            notes="Dados oficiais observados da PNAD Contínua via API SIDRA. Não contém identificação de escala 5x2/6x1.",
        )
        out_path = CLEAN_DIR / f"{dataset_id}.csv"
        DataQualityAuditor.save_with_lineage(df_clean, out_path, METADATA_DIR, lineage)
        return df_clean, audit
