import json
import time
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from datetime import datetime, timezone
import pandas as pd
from observatorio_5x2.config.settings import CLEAN_DIR, METADATA_DIR
from observatorio_5x2.validation.schemas import LineageMetadata
from observatorio_5x2.validation.quality import DataQualityAuditor


# Chaves que o cabeçalho da resposta JSON do SIDRA deve conter para que a
# resposta seja considerada semanticamente válida.
SIDRA_HEADER_REQUIRED_KEYS = {"D1C", "D1N", "D2C", "D2N", "D3C", "D3N", "MN", "V"}


class IBGESidraConnector:
    """Conector oficial para a API REST do SIDRA / IBGE.

    Possui retry com backoff em falhas transitórias de rede e validação
    semântica do payload (estrutura de cabeçalho e presença de dados), sem
    mascarar erros permanentes.
    """

    BASE_URL = "https://apisidra.ibge.gov.br/values"

    def __init__(self, max_retries: int = 3, backoff_seconds: float = 1.0):
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.last_failure: dict | None = None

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

    def _get_json(self, url: str, timeout: float = 30.0) -> list[dict]:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                req = Request(url, headers={"User-Agent": "Observatorio5x2/0.2"})
                with urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data
            except (URLError, HTTPError, OSError) as exc:
                last_exc = exc
                self.last_failure = {
                    "url": url,
                    "attempt": attempt,
                    "max_retries": self.max_retries,
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "recoverable": isinstance(exc, (URLError, OSError)),
                }
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * attempt)
        self.last_failure["fatal"] = True
        raise RuntimeError(
            f"Falha ao acessar SIDRA/IBGE após {self.max_retries} tentativa(s): {last_exc}"
        ) from last_exc

    def fetch_raw(self, url: str, timeout: float = 30.0) -> list[dict]:
        data = self._get_json(url, timeout=timeout)
        if not isinstance(data, list) or len(data) < 2:
            self.last_failure = {
                "url": url,
                "error": "InvalidPayload",
                "message": "Resposta inesperada ou vazia da API SIDRA/IBGE.",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "fatal": True,
            }
            raise ValueError("Resposta inesperada ou vazia da API SIDRA/IBGE.")
        self.last_failure = None
        return data

    def validate_sidra_payload(self, raw_records: list[dict]) -> list[str]:
        """Validação semântica do payload SIDRA. Retorna lista de problemas (vazia = válido)."""
        problems: list[str] = []
        if not isinstance(raw_records, list) or len(raw_records) < 2:
            problems.append("Payload SIDRA deve ser lista com cabeçalho e ao menos um dado.")
            return problems
        header = raw_records[0]
        if not isinstance(header, dict):
            problems.append("Cabeçalho do SIDRA não é um objeto.")
            return problems
        missing = SIDRA_HEADER_REQUIRED_KEYS - set(header.keys())
        if missing:
            problems.append(f"Chaves de cabeçalho ausentes no SIDRA: {sorted(missing)}")
        data_rows = raw_records[1:]
        if len(data_rows) == 0:
            problems.append("SIDRA não contém linhas de dados além do cabeçalho.")
        return problems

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
