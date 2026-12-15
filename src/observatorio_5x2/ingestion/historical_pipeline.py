from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pandas as pd

from observatorio_5x2.config.settings import CLEAN_DIR, ANALYTICAL_DIR, METADATA_DIR, OFFICIAL_DATA_CATALOG
from observatorio_5x2.ingestion.ibge_sidra import IBGESidraConnector
from observatorio_5x2.ingestion.ipeadata import IpeadataConnector
from observatorio_5x2.validation.quality import DataQualityAuditor
from observatorio_5x2.validation.schemas import LineageMetadata


@dataclass(frozen=True)
class ResearchWindowSpec:
    window_id: str
    label: str
    start_period: str
    end_period: str
    rationale: str
    epistemic_role: str


@dataclass(frozen=True)
class SeriesIngestSpec:
    dataset_id: str
    connector_type: str  # "sidra" | "ipeadata"
    description: str
    series_or_table: str
    variable: str = ""
    territorial_level: str = "1"
    territories: str = "all"
    periods: str = "all"
    is_observed_data: bool = True
    directly_identifies_5x2: bool = False


RECOMMENDED_WINDOW = ResearchWindowSpec(
    window_id="win_2016_2026_focus_2023_2026",
    label="Série histórica completa disponível (com recorte analítico 2016–2026 e foco conjuntural 2023–2026)",
    start_period="2016-01",
    end_period="2026-12",
    rationale=(
        "Cobre a consolidação da PNAD Contínua e reformas trabalhistas recentes (2016–2026), "
        "o período pós-choque pandêmico e a janela contemporânea de debate sobre escalas/jornadas "
        "(2023–2026), preservando toda a série histórica bruta disponível nas APIs para auditoria."
    ),
    epistemic_role=(
        "Contexto macroeconômico e de mercado de trabalho observado (is_observed_data=True). "
        "Não identifica diretamente a escala 5x2 vs 6x1."
    ),
)

DEFAULT_SERIES_SPECS: list[SeriesIngestSpec] = [
    SeriesIngestSpec(
        dataset_id="pnadc_t4093_ocupados_br",
        connector_type="sidra",
        description="PNAD Contínua Trimestral — Pessoas ocupadas (Tabela 4093, var 4090)",
        series_or_table="4093",
        variable="4090",
        territorial_level="1",
        territories="1",
        periods="last%2040",
        is_observed_data=True,
        directly_identifies_5x2=False,
    ),
    SeriesIngestSpec(
        dataset_id="pnadc_t5436_rendimento_real_br",
        connector_type="sidra",
        description="PNAD Contínua Trimestral — Rendimento médio real habitualmente recebido (Tabela 5436, var 5932)",
        series_or_table="5436",
        variable="5932",
        territorial_level="1",
        territories="1",
        periods="last%2040",
        is_observed_data=True,
        directly_identifies_5x2=False,
    ),
    SeriesIngestSpec(
        dataset_id="pnadc_t6371_horas_habituais_br",
        connector_type="sidra",
        description="PNAD Contínua Trimestral — Média de horas habitualmente trabalhadas por semana (Tabela 6371, var 8186)",
        series_or_table="6371",
        variable="8186",
        territorial_level="1",
        territories="1",
        periods="last%2040",
        is_observed_data=True,
        directly_identifies_5x2=False,
    ),
    SeriesIngestSpec(
        dataset_id="ipeadata_desocupacao",
        connector_type="ipeadata",
        description="Ipeadata — Taxa de desocupação (PNAD Contínua)",
        series_or_table="PNADC12_TDESOC12",
        is_observed_data=True,
        directly_identifies_5x2=False,
    ),
]


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class HistoricalIngestionOrchestrator:
    """
    Orquestra a ingestão reprodutível de séries históricas oficiais,
    auditoria de qualidade, hashes de integridade, linhagem e resumo analítico.
    """

    def __init__(
        self,
        clean_dir: Path = CLEAN_DIR,
        analytical_dir: Path = ANALYTICAL_DIR,
        metadata_dir: Path = METADATA_DIR,
    ):
        self.clean_dir = Path(clean_dir)
        self.analytical_dir = Path(analytical_dir)
        self.metadata_dir = Path(metadata_dir)
        self.sidra = IBGESidraConnector()
        self.ipea = IpeadataConnector()

    def _fetch_one(self, spec: SeriesIngestSpec) -> pd.DataFrame:
        if spec.connector_type == "sidra":
            url = self.sidra.build_url(
                table=spec.series_or_table,
                territorial_level=spec.territorial_level,
                territories=spec.territories,
                variable=spec.variable,
                periods=spec.periods,
            )
            raw = self.sidra.fetch_raw(url)
            df = self.sidra.parse_sidra_response(raw, source_tag=f"SIDRA_T{spec.series_or_table}")
            df["directly_identifies_5x2"] = spec.directly_identifies_5x2
            return df
        if spec.connector_type == "ipeadata":
            df = self.ipea.fetch_series(spec.series_or_table)
            df["directly_identifies_5x2"] = spec.directly_identifies_5x2
            return df
        raise ValueError(f"Tipo de conector não suportado: {spec.connector_type}")

    @staticmethod
    def _assess_source_status(
        df: pd.DataFrame,
        audit: dict,
        spec: SeriesIngestSpec,
        window: ResearchWindowSpec,
    ) -> tuple[str, str]:
        """Avalia status de cobertura por fonte/ano/mês/região.

        Retorna (status, nota) onde status ∈ {
        success, partial, empty, outdated, not_validated, unavailable, error}.
        """
        if len(df) == 0:
            return "empty", "Sem linhas retornadas pela fonte."
        if not audit.get("passed", False):
            return "not_validated", "Falha na auditoria de qualidade dos dados."

        # Coluna de período por conector.
        period_col = (
            "period_code" if spec.connector_type == "sidra" else "reference_date"
        )
        if period_col not in df.columns:
            return "success", f"{len(df)} linha(s) sem coluna de período para avaliar cobertura."

        periods = pd.to_datetime(df[period_col], format="mixed", errors="coerce").dropna()
        if len(periods) == 0:
            return "partial", "Períodos retornados não puderam ser parseados."

        latest = periods.max()
        window_end = pd.to_datetime(window.end_period)
        # Dados considerados defasados quando o último período está bem antes
        # do fim da janela recomendada (mais de um trimestre).
        if latest < window_end - pd.Timedelta(days=90):
            status = "outdated"
        elif len(periods) < 2:
            status = "partial"
        else:
            status = "success"
        note = (
            f"{len(periods)} período distinto(s); último "
            f"{latest.date() if hasattr(latest, 'date') else latest}; "
            f"janela até {window.end_period}."
        )
        return status, note

    def ingest_series_list(
        self,
        specs: list[SeriesIngestSpec] = DEFAULT_SERIES_SPECS,
        window: ResearchWindowSpec = RECOMMENDED_WINDOW,
    ) -> dict:
        self.clean_dir.mkdir(parents=True, exist_ok=True)
        self.analytical_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

        results = []
        manifest_files = {}

        for spec in specs:
            entry = {
                "dataset_id": spec.dataset_id,
                "connector_type": spec.connector_type,
                "description": spec.description,
                "is_observed_data": spec.is_observed_data,
                "directly_identifies_5x2": spec.directly_identifies_5x2,
                "status": "pending",
            }
            try:
                df = self._fetch_one(spec)
                key_cols = (
                    ["territory_code", "variable_code", "period_code"]
                    if spec.connector_type == "sidra"
                    else ["series_code", "reference_date", "territory_code"]
                )
                audit = DataQualityAuditor.audit_dataframe(df, key_columns=key_cols)
                status, coverage_note = self._assess_source_status(df, audit, spec, window)
                out_csv = self.clean_dir / f"{spec.dataset_id}.csv"
                lineage = LineageMetadata(
                    dataset_id=spec.dataset_id,
                    layer="clean",
                    source_system=f"{spec.connector_type.upper()} ({spec.series_or_table})",
                    extraction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    record_count=len(df),
                    is_observed_data=spec.is_observed_data,
                    notes=(
                        f"{spec.description} | Janela de referência: {window.label} | "
                        f"Identifica escala 5x2 diretamente: {spec.directly_identifies_5x2} | "
                        f"{coverage_note}"
                    ),
                )
                DataQualityAuditor.save_with_lineage(df, out_csv, self.metadata_dir, lineage)
                sha = compute_sha256(out_csv)
                manifest_files[spec.dataset_id] = {
                    "csv_path": str(out_csv),
                    "lineage_json": str(self.metadata_dir / f"{spec.dataset_id}_clean_lineage.json"),
                    "sha256": sha,
                    "rows": int(len(df)),
                    "audit_passed": bool(audit["passed"]),
                    "is_observed_data": spec.is_observed_data,
                }
                entry.update(
                    {
                        "status": status,
                        "rows": int(len(df)),
                        "audit_passed": bool(audit["passed"]),
                        "duplicate_key_rows": int(audit["duplicate_key_rows"]),
                        "sha256": sha,
                        "coverage_note": coverage_note,
                    }
                )
            except Exception as exc:
                entry.update({"status": "error", "error": str(exc)})

            results.append(entry)

        any_catalog_identifies_5x2 = any(
            s.has_direct_shift_schedule for s in OFFICIAL_DATA_CATALOG.values()
        )
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "recommended_window": asdict(window),
            "official_catalog_count": len(OFFICIAL_DATA_CATALOG),
            "any_official_source_identifies_5x2_directly": any_catalog_identifies_5x2,
            "series_results": results,
            "files": manifest_files,
        }
        manifest_path = self.analytical_dir / "historical_ingestion_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        manifest["manifest_path"] = str(manifest_path)
        return manifest
