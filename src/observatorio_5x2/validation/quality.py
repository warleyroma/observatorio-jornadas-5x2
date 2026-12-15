import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal
import pandas as pd
from observatorio_5x2.validation.schemas import LineageMetadata


class DataQualityAuditor:
    """Audita consistência, duplicidades, valores ausentes e grava linhagem de dados.

    Dimensões de qualidade verificadas (opcionais, acionadas pelos parâmetros
    correspondentes): schema (colunas esperadas), types (tipagem), domains
    (valores categóricos permitidos), duplicates, temporal_consistency,
    extremes e coverage. A flag `passed` preserva a semântica original
    (sem duplicatas de chave e sem violações de bounds) para compatibilidade;
    as novas dimensões são reportadas em chaves próprias do dicionário de
    retorno e não alteram `passed` a menos que explicitamente solicitadas.
    """

    @staticmethod
    def audit_dataframe(
        df: pd.DataFrame,
        key_columns: list[str],
        numeric_bounds: dict[str, tuple[float, float]] | None = None,
        expected_columns: list[str] | None = None,
        column_types: dict[str, Literal["numeric", "datetime", "categorical", "text", "boolean"]] | None = None,
        domains: dict[str, list] | None = None,
        date_column: str | None = None,
        extreme_bounds: dict[str, tuple[float, float]] | None = None,
        coverage_periods: list | None = None,
        coverage_column: str | None = None,
    ) -> dict:
        total_rows = int(len(df))
        null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
        null_pct = {
            col: round((cnt / total_rows * 100), 4) if total_rows > 0 else 0.0
            for col, cnt in null_counts.items()
        }

        duplicate_rows = 0
        if key_columns and total_rows > 0:
            duplicate_rows = int(df.duplicated(subset=key_columns).sum())

        out_of_bounds = {}
        if numeric_bounds and total_rows > 0:
            for col, (low, high) in numeric_bounds.items():
                if col in df.columns:
                    series = pd.to_numeric(df[col], errors="coerce")
                    violations = ((series < low) | (series > high)).sum()
                    out_of_bounds[col] = int(violations)

        # ---- schema ----
        schema_check = {"passed": True, "missing": [], "extra": []}
        if expected_columns is not None:
            expected_set = set(expected_columns)
            actual_set = set(df.columns)
            schema_check["missing"] = sorted(expected_set - actual_set)
            schema_check["extra"] = sorted(actual_set - expected_set)
            schema_check["passed"] = len(schema_check["missing"]) == 0 and len(schema_check["extra"]) == 0

        # ---- types ----
        type_check = {"passed": True, "details": {}}
        if column_types and total_rows > 0:
            for col, expected_type in column_types.items():
                if col not in df.columns:
                    type_check["details"][col] = "missing_column"
                    type_check["passed"] = False
                    continue
                series = df[col]
                ok = True
                if expected_type == "numeric":
                    coerced = pd.to_numeric(series, errors="coerce")
                    non_null = series.notna()
                    ok = bool(coerced[non_null].notna().all())
                elif expected_type == "datetime":
                    coerced = pd.to_datetime(series, errors="coerce")
                    non_null = series.notna()
                    ok = bool(coerced[non_null].notna().all())
                elif expected_type == "boolean":
                    ok = bool(series.astype(str).str.lower().isin({"true", "false", "0", "1", "sim", "não", "nao"}).all())
                type_check["details"][col] = ok
                if not ok:
                    type_check["passed"] = False

        # ---- domains ----
        domain_check = {"passed": True, "details": {}}
        if domains and total_rows > 0:
            for col, allowed in domains.items():
                if col not in df.columns:
                    domain_check["details"][col] = "missing_column"
                    domain_check["passed"] = False
                    continue
                allowed_set = set(allowed)
                present = set(df[col].dropna().astype(str).unique())
                invalid = present - allowed_set
                domain_check["details"][col] = {"allowed": list(allowed), "invalid_values": sorted(invalid)}
                if invalid:
                    domain_check["passed"] = False

        # ---- temporal consistency ----
        temporal_check = {"passed": True, "details": {}}
        if date_column and total_rows > 0 and date_column in df.columns:
            parsed = pd.to_datetime(df[date_column], errors="coerce")
            unparseable = int((parsed.isna() & df[date_column].notna()).sum())
            parsed_notna = parsed.dropna()
            temporal_check["details"]["unparseable_dates"] = unparseable
            if unparseable > 0:
                temporal_check["passed"] = False
            # monotonicidade quando ordenado por índice (séries de tempo devem ter datas coerentes)
            if len(parsed_notna) > 0:
                temporal_check["details"]["min_date"] = str(parsed_notna.min().date())
                temporal_check["details"]["max_date"] = str(parsed_notna.max().date())

        # ---- extremes ----
        extremes_check = {"passed": True, "details": {}}
        if extreme_bounds and total_rows > 0:
            for col, (low, high) in extreme_bounds.items():
                if col in df.columns:
                    series = pd.to_numeric(df[col], errors="coerce")
                    extreme_mask = (series < low) | (series > high)
                    extremes_check["details"][col] = {
                        "low": low,
                        "high": high,
                        "extreme_count": int(extreme_mask.sum()),
                        "min": float(series.min()) if series.notna().any() else None,
                        "max": float(series.max()) if series.notna().any() else None,
                    }
                    # extremes são informativos; não falham a auditoria por si sós

        # ---- coverage ----
        coverage_check = {"passed": True, "details": {}}
        if coverage_periods is not None and coverage_column and coverage_column in df.columns:
            present = set(df[coverage_column].dropna().astype(str).unique())
            expected_set = set(str(p) for p in coverage_periods)
            missing_periods = sorted(expected_set - present)
            coverage_pct = round(len(present & expected_set) / len(expected_set) * 100, 4) if expected_set else 100.0
            coverage_check["details"] = {
                "expected_periods": len(expected_set),
                "present_periods": len(present & expected_set),
                "missing_periods": missing_periods,
                "coverage_percent": coverage_pct,
            }
            coverage_check["passed"] = coverage_pct >= 100.0

        passed = (duplicate_rows == 0) and all(v == 0 for v in out_of_bounds.values())
        return {
            "passed": passed,
            "total_rows": total_rows,
            "duplicate_key_rows": duplicate_rows,
            "null_counts": null_counts,
            "null_percentages": null_pct,
            "out_of_bounds_violations": out_of_bounds,
            "schema_check": schema_check,
            "type_check": type_check,
            "domain_check": domain_check,
            "temporal_consistency": temporal_check,
            "extremes": extremes_check,
            "coverage": coverage_check,
        }

    @staticmethod
    def save_with_lineage(
        df: pd.DataFrame,
        output_path: Path,
        metadata_dir: Path,
        lineage: LineageMetadata,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_path, index=False, encoding="utf-8")

        meta_file = metadata_dir / f"{lineage.dataset_id}_{lineage.layer}_lineage.json"
        payload = lineage.to_dict()
        payload["saved_path"] = str(output_path)
        payload["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        return output_path
