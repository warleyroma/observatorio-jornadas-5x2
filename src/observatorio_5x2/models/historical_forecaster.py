from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from observatorio_5x2.config.settings import CLEAN_DIR, ANALYTICAL_DIR


@dataclass
class HistoricalSeriesForecastResult:
    dataset_id: str
    series_description: str
    observations_used: int
    last_observed_period: str
    last_observed_value: float
    horizon_steps: int
    backtest_mae: float
    backtest_rmse: float
    backtest_mape_pct: float
    is_observed_data: bool
    evidence_type: str
    directly_identifies_5x2: bool
    forecast_table: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


class HistoricalTimeSeriesForecaster:
    """
    Motor preditivo empírico para séries históricas oficiais ingeridas (IBGE SIDRA / Ipeadata).
    Executa validação temporal out-of-sample (backtest rolling) e gera projeções com intervalos
    de incerteza (P05-P95) via bootstrap dos resíduos, mantendo separação epistêmica estrita:
    - Os dados históricos de entrada são observados (is_observed_data=True);
    - As projeções geradas são estimativas estatísticas futuras (is_observed_data=False);
    - Nenhuma série oficial identifica diretamente a escala 5x2 vs 6x1.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed

    @staticmethod
    def _prepare_series(df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        if "period_code" in work.columns:
            work["sort_key"] = work["period_code"].astype(str)
            work["period_label_clean"] = work.get("period_label", work["sort_key"]).astype(str)
        elif "reference_date" in work.columns:
            work["sort_key"] = work["reference_date"].astype(str)
            work["period_label_clean"] = work["reference_date"].astype(str)
        else:
            raise ValueError("DataFrame deve conter 'period_code' ou 'reference_date'.")

        work["value"] = pd.to_numeric(work["value"], errors="coerce")
        work = work.dropna(subset=["value"]).sort_values("sort_key").reset_index(drop=True)
        if len(work) < 8:
            raise ValueError("Série histórica precisa de pelo menos 8 observações válidas para treino e backtest.")
        return work

    @staticmethod
    def _fit_trend_seasonal_ols(y: np.ndarray, period_season: int = 4) -> tuple[np.ndarray, np.ndarray]:
        n = len(y)
        t = np.arange(n, dtype=float)
        # Tendência linear + dummies sazonais (trimestral=4 ou mensal=12)
        cols = [np.ones(n), t]
        for s in range(1, period_season):
            cols.append((np.arange(n) % period_season == s).astype(float))
        X = np.column_stack(cols)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ beta
        residuals = y - fitted
        return beta, residuals

    @staticmethod
    def _predict_steps(beta: np.ndarray, start_idx: int, steps: int, period_season: int = 4) -> np.ndarray:
        t_fut = np.arange(start_idx, start_idx + steps, dtype=float)
        cols = [np.ones(steps), t_fut]
        for s in range(1, period_season):
            cols.append((np.arange(start_idx, start_idx + steps) % period_season == s).astype(float))
        X_fut = np.column_stack(cols)
        return X_fut @ beta

    def forecast_dataframe(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        series_description: str = "",
        horizon_steps: int = 8,
        period_season: int = 4,
        n_bootstrap: int = 1000,
    ) -> HistoricalSeriesForecastResult:
        work = self._prepare_series(df)
        y = work["value"].to_numpy(dtype=float)
        n = len(y)

        # Validação temporal rolling 1-passo-à-frente nos últimos min(8, n//3) pontos
        n_bt = min(8, max(3, n // 3))
        bt_errors = []
        bt_pct_errors = []
        for split_idx in range(n - n_bt, n):
            beta_bt, _ = self._fit_trend_seasonal_ols(y[:split_idx], period_season=period_season)
            pred_1 = float(self._predict_steps(beta_bt, split_idx, 1, period_season=period_season)[0])
            actual_1 = float(y[split_idx])
            err = actual_1 - pred_1
            bt_errors.append(err)
            if abs(actual_1) > 1e-9:
                bt_pct_errors.append(abs(err / actual_1) * 100.0)

        bt_arr = np.array(bt_errors, dtype=float)
        mae = float(np.mean(np.abs(bt_arr)))
        rmse = float(np.sqrt(np.mean(bt_arr ** 2)))
        mape = float(np.mean(bt_pct_errors)) if bt_pct_errors else 0.0

        # Ajuste final com toda a série observada + bootstrap de resíduos com crescimento de incerteza no horizonte
        beta_full, residuals = self._fit_trend_seasonal_ols(y, period_season=period_season)
        point_preds = self._predict_steps(beta_full, n, horizon_steps, period_season=period_season)

        rng = np.random.default_rng(self.seed)
        res_pool = residuals if len(residuals) >= 4 else bt_arr
        sim_paths = np.zeros((n_bootstrap, horizon_steps), dtype=float)
        for h in range(horizon_steps):
            scale_h = np.sqrt(1.0 + 0.15 * h)
            sampled_noise = rng.choice(res_pool, size=n_bootstrap, replace=True) * scale_h
            sim_paths[:, h] = point_preds[h] + sampled_noise

        forecast_rows = []
        for h in range(horizon_steps):
            forecast_rows.append(
                {
                    "step_ahead": h + 1,
                    "point_forecast": round(float(point_preds[h]), 4),
                    "p05": round(float(np.percentile(sim_paths[:, h], 5)), 4),
                    "p50": round(float(np.percentile(sim_paths[:, h], 50)), 4),
                    "p95": round(float(np.percentile(sim_paths[:, h], 95)), 4),
                    "is_observed_data": False,
                    "evidence_type": "empirical_time_series_forecast",
                }
            )

        return HistoricalSeriesForecastResult(
            dataset_id=dataset_id,
            series_description=series_description or dataset_id,
            observations_used=int(n),
            last_observed_period=str(work["period_label_clean"].iloc[-1]),
            last_observed_value=round(float(y[-1]), 4),
            horizon_steps=int(horizon_steps),
            backtest_mae=round(mae, 4),
            backtest_rmse=round(rmse, 4),
            backtest_mape_pct=round(mape, 4),
            is_observed_data=False,
            evidence_type="empirical_time_series_forecast",
            directly_identifies_5x2=False,
            forecast_table=forecast_rows,
        )

    def run_on_ingested_clean_dir(
        self,
        clean_dir: Path = CLEAN_DIR,
        output_dir: Path = ANALYTICAL_DIR,
        horizon_steps: int = 8,
    ) -> dict:
        clean_dir = Path(clean_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        series_meta = {
            "pnadc_t4093_ocupados_br": ("PNAD Contínua — Pessoas ocupadas (mil pessoas)", 4),
            "pnadc_t5436_rendimento_real_br": ("PNAD Contínua — Rendimento médio real (R$)", 4),
            "pnadc_t6371_horas_habituais_br": ("PNAD Contínua — Horas habitualmente trabalhadas/semana", 4),
            "ipeadata_desocupacao": ("Ipeadata — Taxa de desocupação (%)", 12),
        }

        summaries = {}
        all_rows = []
        for ds_id, (desc, season_p) in series_meta.items():
            csv_path = clean_dir / f"{ds_id}.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            res = self.forecast_dataframe(
                df,
                dataset_id=ds_id,
                series_description=desc,
                horizon_steps=horizon_steps,
                period_season=season_p,
            )
            summaries[ds_id] = res.to_dict()
            for r in res.forecast_table:
                row = {"dataset_id": ds_id, "series_description": desc, **r}
                all_rows.append(row)

        out_csv = output_dir / "historical_series_forecasts.csv"
        out_json = output_dir / "historical_series_forecasts.json"
        if all_rows:
            pd.DataFrame(all_rows).to_csv(out_csv, index=False, encoding="utf-8")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "is_observed_data": False,
                    "any_official_source_identifies_5x2_directly": False,
                    "series_count": len(summaries),
                    "forecasts": summaries,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        return {
            "series_forecasted": len(summaries),
            "forecast_csv": str(out_csv),
            "forecast_json": str(out_json),
            "summaries": summaries,
        }
