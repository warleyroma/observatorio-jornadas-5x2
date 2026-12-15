import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from observatorio_5x2.validation.schemas import LineageMetadata


class DataQualityAuditor:
    """Audita consistência, duplicidades, valores ausentes e grava linhagem de dados."""

    @staticmethod
    def audit_dataframe(
        df: pd.DataFrame,
        key_columns: list[str],
        numeric_bounds: dict[str, tuple[float, float]] | None = None,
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

        passed = (duplicate_rows == 0) and all(v == 0 for v in out_of_bounds.values())
        return {
            "passed": passed,
            "total_rows": total_rows,
            "duplicate_key_rows": duplicate_rows,
            "null_counts": null_counts,
            "null_percentages": null_pct,
            "out_of_bounds_violations": out_of_bounds,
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
