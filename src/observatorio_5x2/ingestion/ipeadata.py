import json
import time
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError
from datetime import datetime, timezone
import pandas as pd
from observatorio_5x2.config.settings import CLEAN_DIR, METADATA_DIR
from observatorio_5x2.validation.schemas import LineageMetadata
from observatorio_5x2.validation.quality import DataQualityAuditor


class IpeadataConnector:
    """Conector oficial para a API OData v4 do Ipeadata (IPEA).

    Usa exclusivamente HTTPS. Possui retry com backoff em falhas transitórias de
    rede e mantém um log de falhas (`last_failure`) para auditoria, sem mascarar
    erros permanentes.
    """

    BASE_URL = "https://www.ipeadata.gov.br/api/odata4"

    def __init__(self, max_retries: int = 3, backoff_seconds: float = 1.0):
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.last_failure: dict | None = None  # log da última falha de rede/série

    def _get_json(self, url: str, timeout: float = 30.0) -> dict:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                req = Request(url, headers={"User-Agent": "Observatorio5x2/0.2"})
                with urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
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
        # Esgotou as tentativas: registra e propaga o erro (não silencia).
        self.last_failure["fatal"] = True
        raise RuntimeError(
            f"Falha ao acessar Ipeadata após {self.max_retries} tentativa(s): {last_exc}"
        ) from last_exc

    def fetch_series(self, series_code: str, timeout: float = 30.0) -> pd.DataFrame:
        url = f"{self.BASE_URL}/ValoresSerie(SERCODIGO='{series_code}')"
        payload = self._get_json(url, timeout=timeout)

        values = payload.get("value", [])
        if not values:
            self.last_failure = {
                "url": url,
                "error": "EmptySeries",
                "message": f"Série Ipeadata '{series_code}' retornou vazio.",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "fatal": False,
            }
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
