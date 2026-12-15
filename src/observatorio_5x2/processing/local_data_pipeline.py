from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

from observatorio_5x2.config.settings import RAW_DIR, CLEAN_DIR, ANALYTICAL_DIR, METADATA_DIR
from observatorio_5x2.processing.rais_caged import RaisCagedMicrodataProcessor
from observatorio_5x2.validation.quality import DataQualityAuditor
from observatorio_5x2.validation.schemas import LineageMetadata
from observatorio_5x2.survey.validation_and_lgpd import validate_respondent_time_budget


class LocalEmpiricalDataPipeline:
    """
    Ingere, audita e consolida bases locais colocadas em data/raw/:
    1. Microdados RAIS (arquivos rais*.csv / rais*.txt separados por ';');
    2. Dados da pesquisa longitudinal (pesquisa*.csv) com validação de orçamento de 24h.
    """

    @staticmethod
    def ingest_rais_directory(
        raw_dir: Path = RAW_DIR,
        clean_dir: Path = CLEAN_DIR,
        analytical_dir: Path = ANALYTICAL_DIR,
        metadata_dir: Path = METADATA_DIR,
    ) -> dict:
        raw_dir = Path(raw_dir)
        files = sorted(list(raw_dir.glob("rais*.csv")) + list(raw_dir.glob("rais*.txt")))
        if not files:
            return {"status": "no_rais_files_found", "files_processed": 0}

        frames = [RaisCagedMicrodataProcessor.normalize_rais_vinculos(f) for f in files]
        df_all = pd.concat(frames, ignore_index=True)
        audit = DataQualityAuditor.audit_dataframe(df_all, key_columns=[])

        out_clean = Path(clean_dir) / "rais_vinculos_clean.csv"
        lineage = LineageMetadata(
            dataset_id="rais_vinculos_clean",
            layer="clean",
            source_system=f"MTE RAIS Local ({len(files)} arquivos)",
            extraction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            record_count=len(df_all),
            is_observed_data=True,
            notes="Microdados formais RAIS normalizados. Não identifica escala 5x2 vs 6x1 diretamente.",
        )
        DataQualityAuditor.save_with_lineage(df_all, out_clean, Path(metadata_dir), lineage)

        # Agregação analítica por CNAE e carga horária contratual
        df_agg = (
            df_all.groupby(["cnae_classe", "horas_contratuais_semanais"], dropna=False)
            .agg(
                qtd_vinculos=("vinculo_ativo_dez", "count"),
                remuneracao_media=("remuneracao_media_nominal", "mean"),
            )
            .reset_index()
        )
        df_agg["is_observed_data"] = True
        df_agg["directly_identifies_5x2"] = False
        out_agg = Path(analytical_dir) / "rais_cnae_jornada_summary.csv"
        out_agg.parent.mkdir(parents=True, exist_ok=True)
        df_agg.to_csv(out_agg, index=False, encoding="utf-8")

        return {
            "status": "ingested",
            "files_processed": len(files),
            "rows": int(len(df_all)),
            "audit_passed": bool(audit["passed"]),
            "clean_csv": str(out_clean),
            "analytical_csv": str(out_agg),
        }

    @staticmethod
    def validate_and_ingest_survey_csv(
        survey_csv_path: Path,
        clean_dir: Path = CLEAN_DIR,
        metadata_dir: Path = METADATA_DIR,
    ) -> dict:
        df = pd.read_csv(survey_csv_path)
        required = {"respondent_id", "wave", "escala_atual", "horas_semanais", "deslocamento_min", "sono_dias_uteis"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Colunas obrigatórias ausentes na pesquisa: {sorted(missing)}")

        valid_flags = []
        for _, row in df.iterrows():
            days = 6 if "6x1" in str(row["escala_atual"]) else 5
            ok, _ = validate_respondent_time_budget(
                weekly_effective_hours=float(row["horas_semanais"]),
                daily_commute_minutes=float(row["deslocamento_min"]),
                workday_sleep_hours=float(row["sono_dias_uteis"]),
                workdays_per_week=days,
            )
            valid_flags.append(ok)

        df["time_budget_valid"] = valid_flags
        df_valid = df[df["time_budget_valid"]].copy()
        df_valid["is_observed_data"] = True

        out_clean = Path(clean_dir) / "pesquisa_longitudinal_clean.csv"
        lineage = LineageMetadata(
            dataset_id="pesquisa_longitudinal_clean",
            layer="clean",
            source_system=f"Pesquisa Original Observatório 5x2 ({Path(survey_csv_path).name})",
            extraction_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            record_count=len(df_valid),
            is_observed_data=True,
            notes="Base longitudinal validada pelo orçamento físico de 24h (T0-T12).",
        )
        DataQualityAuditor.save_with_lineage(df_valid, out_clean, Path(metadata_dir), lineage)
        return {
            "status": "ingested",
            "total_rows": int(len(df)),
            "valid_rows": int(len(df_valid)),
            "rejected_rows": int(len(df) - len(df_valid)),
            "clean_csv": str(out_clean),
        }
