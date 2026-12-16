from dataclasses import dataclass, asdict
from pathlib import Path
import json
from typing import Literal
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
    detected_period_season: int
    frequency_note: str
    backtest_mae: float
    backtest_rmse: float
    backtest_mape_pct: float | None
    backtest_mape_meaningful: bool
    backtest_smape_pct: float
    backtest_mase: float | None
    n_backtest_points: int
    is_observed_data: bool
    evidence_type: str
    directly_identifies_5x2: bool
    forecast_table: list[dict]
    limitations: str

    def to_dict(self) -> dict:
        return asdict(self)


class HistoricalTimeSeriesForecaster:
    """
    Motor preditivo empírico para séries históricas oficiais ingeridas (IBGE SIDRA / Ipeadata).
    Executa validação temporal out-of-sample (backtest rolling) e gera projeções com intervalos
    de incerteza (P05-P95) via moving-block bootstrap sobre resíduos, mantendo separação
    epistêmica estrita:

    - Os dados históricos de entrada são observados (is_observed_data=True);
    - As projeções geradas são estimativas estatísticas futuras (is_observed_data=False);
    - Não é um modelo causal: não identifica efeitos de escala 5x2 vs 6x1;
    - Nenhuma série oficial identifica diretamente a escala 5x2 vs 6x1.

    A sazonalidade é detectada a partir dos dados (trimestral=4, mensal=12, anual=1) quando
    `period_season` não é informado; caso contrário, o valor informado é usado.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed

    # ------------------------------------------------------------------ #
    # Preparação da série e detecção de frequência
    # ------------------------------------------------------------------ #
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
    def _detect_period_season(work: pd.DataFrame) -> tuple[int, str]:
        """
        Infere a sazonalidade da série a partir dos períodos observados.

        Retorna (period_season, frequency_note):
        - period_season: 4 (trimestral), 12 (mensal) ou 1 (anual);
        - frequency_note: descrição da detecção ou da suposição de fallback.

        A detecção usa o espaçamento mediano entre períodos quando essas datas
        são parseáveis (coluna reference_date, ou period_code no formato YYYYMM).
        Quando não é possível inferir com confiança, assume 4 (trimestral) e
        registra a suposição na nota.
        """
        dates: list[pd.Timestamp] = []
        if "reference_date" in work.columns:
            parsed = pd.to_datetime(work["reference_date"], errors="coerce")
            dates = [d for d in parsed if pd.notna(d)]
        if not dates and "period_code" in work.columns:
            parsed = pd.to_datetime(work["period_code"], format="%Y%m", errors="coerce")
            dates = [d for d in parsed if pd.notna(d)]

        if len(dates) >= 2:
            diffs = np.diff(np.array([d.value for d in dates], dtype="datetime64[ns]").astype("float64"))
            diff_days = np.median(diffs) / (1e9 * 3600 * 24)
            if diff_days <= 45:
                return 12, f"Frequência detectada: mensal (espaçamento mediano ~{diff_days:.0f} dias) -> sazonalidade 12."
            if diff_days <= 150:
                return 4, f"Frequência detectada: trimestral (espaçamento mediano ~{diff_days:.0f} dias) -> sazonalidade 4."
            return 1, f"Frequência detectada: anual (espaçamento mediano ~{diff_days:.0f} dias) -> sazonalidade 1."

        return 4, (
            "Não foi possível inferir a frequência a partir dos períodos; "
            "assumindo sazonalidade trimestral (4). Informe period_season explicitamente se souber a frequência."
        )

    @staticmethod
    def _seasonal_dummy_for_index(idx: int, period_season: int, work: pd.DataFrame | None = None, s: int = 0) -> float:
        """
        Dummy sazonal alinhada ao calendário quando possível.

        Se a série dispuser de `reference_date` parseável, usa o mês do ano
        (period_season=12) ou trimestre (period_season=4) real da data, em vez de
        alinhar pela posição do índice. Caso contrário, usa a posição do índice
        como fallback (comportamento anterior).
        """
        if work is not None and "reference_date" in work.columns and idx < len(work):
            try:
                dt = pd.to_datetime(work["reference_date"].iloc[idx], errors="coerce")
                if pd.notna(dt):
                    if period_season == 12:
                        return 1.0 if (dt.month == s + 1) else 0.0
                    if period_season == 4:
                        return 1.0 if (dt.quarter == s + 1) else 0.0
            except Exception:
                pass
        return 1.0 if (idx % period_season == s) else 0.0

    # ------------------------------------------------------------------ #
    # Modelo de tendência + sazonalidade (OLS)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _fit_trend_seasonal_ols(y: np.ndarray, period_season: int, work: pd.DataFrame | None = None) -> tuple[np.ndarray, np.ndarray]:
        n = len(y)
        t = np.arange(n, dtype=float)
        cols = [np.ones(n), t]
        for s in range(1, max(1, period_season)):
            cols.append(np.array([HistoricalTimeSeriesForecaster._seasonal_dummy_for_index(i, period_season, work, s) for i in range(n)], dtype=float))
        X = np.column_stack(cols)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        fitted = X @ beta
        residuals = y - fitted
        return beta, residuals

    @staticmethod
    def _predict_steps(beta: np.ndarray, start_idx: int, steps: int, period_season: int, work: pd.DataFrame | None = None) -> np.ndarray:
        t_fut = np.arange(start_idx, start_idx + steps, dtype=float)
        cols = [np.ones(steps), t_fut]
        for s in range(1, max(1, period_season)):
            cols.append(np.array([HistoricalTimeSeriesForecaster._seasonal_dummy_for_index(start_idx + h, period_season, work, s) for h in range(steps)], dtype=float))
        X_fut = np.column_stack(cols)
        return X_fut @ beta

    # ------------------------------------------------------------------ #
    # Métricas de acurácia do backtest
    # ------------------------------------------------------------------ #
    @staticmethod
    def _smape(actual: np.ndarray, pred: np.ndarray) -> float:
        denom = (np.abs(actual) + np.abs(pred)) / 2.0
        mask = denom > 0
        if not mask.any():
            return 0.0
        return float(100.0 * np.mean(np.abs(actual[mask] - pred[mask]) / denom[mask]))

    @staticmethod
    def _mase_denominator(y: np.ndarray, period_season: int, backtest_idx: list[int]) -> float | None:
        if period_season <= 1 or len(y) <= period_season:
            return None
        naive_errs = []
        for idx in backtest_idx:
            if idx - period_season >= 0:
                naive_errs.append(abs(float(y[idx]) - float(y[idx - period_season])))
        if not naive_errs:
            return None
        denom = float(np.mean(naive_errs))
        return denom if denom > 0 else None

    # ------------------------------------------------------------------ #
    # Moving-block bootstrap correto
    # ------------------------------------------------------------------ #
    @staticmethod
    def _moving_block_bootstrap(
        residuals: np.ndarray,
        block_length: int,
        n_bootstrap: int,
        horizon_steps: int,
        point_preds: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Moving-block bootstrap padrão: amostra blocos contíguos de tamanho
        `block_length` com reposição até completar o horizonte, preservando a
        autocorrelação local dentro de cada bloco.

        Retorna sim_paths de shape (n_bootstrap, horizon_steps).
        """
        n_res = len(residuals)
        if n_res == 0:
            return np.tile(point_preds, (n_bootstrap, 1))

        # Número de blocos possíveis (início de bloco)
        n_blocks = max(1, n_res - block_length + 1)
        sim_paths = np.zeros((n_bootstrap, horizon_steps), dtype=float)
        for b in range(n_bootstrap):
            # Concatena blocos sorteados com reposição até completar o horizonte
            noise_parts = []
            while len(noise_parts) < horizon_steps:
                start = int(rng.integers(0, n_blocks))
                blk = residuals[start:start + block_length]
                noise_parts.extend(blk.tolist())
            noise = np.array(noise_parts[:horizon_steps], dtype=float)
            sim_paths[b, :] = point_preds + noise
        return sim_paths

    # ------------------------------------------------------------------ #
    # Previsão
    # ------------------------------------------------------------------ #
    def forecast_dataframe(
        self,
        df: pd.DataFrame,
        dataset_id: str,
        series_description: str = "",
        horizon_steps: int = 8,
        period_season: int | None = None,
        n_bootstrap: int = 1000,
    ) -> HistoricalSeriesForecastResult:
        work = self._prepare_series(df)
        y = work["value"].to_numpy(dtype=float)
        n = len(y)

        # Detecção de frequência (sazonalidade) quando não informada explicitamente.
        if period_season is None:
            period_season, frequency_note = self._detect_period_season(work)
        else:
            period_season = int(period_season)
            frequency_note = f"Sazonalidade informada explicitamente: {period_season}."

        # Backtest rolling 1-passo-à-frente nos últimos pontos.
        # Usa no mínimo 3 pontos e no máximo 12 (ou n//2), para séries curtas
        # ainda ter pelo menos 3 pontos de validação sem comprometer o treino.
        n_bt = min(12, max(3, n // 2))
        # Garante que haja ao menos 1 ponto de treino antes do primeiro split
        n_bt = min(n_bt, n - 1)
        backtest_idx = list(range(n - n_bt, n))
        bt_errors = []
        bt_pct_errors = []
        bt_naive_errs = []
        for split_idx in backtest_idx:
            beta_bt, _ = self._fit_trend_seasonal_ols(y[:split_idx], period_season=period_season, work=work.iloc[:split_idx])
            pred_1 = float(self._predict_steps(beta_bt, split_idx, 1, period_season=period_season, work=work.iloc[:split_idx])[0])
            actual_1 = float(y[split_idx])
            err = actual_1 - pred_1
            bt_errors.append(err)
            naive_err = abs(actual_1 - float(y[split_idx - period_season])) if split_idx - period_season >= 0 else None
            if naive_err is not None:
                bt_naive_errs.append(naive_err)
            if abs(actual_1) > 1e-9:
                bt_pct_errors.append(abs(err / actual_1) * 100.0)

        bt_arr = np.array(bt_errors, dtype=float)
        mae = float(np.mean(np.abs(bt_arr)))
        rmse = float(np.sqrt(np.mean(bt_arr ** 2)))
        mape_meaningful = bool(bt_pct_errors) and float(np.mean(np.abs(y[backtest_idx]))) > 1e-6
        mape = float(np.mean(bt_pct_errors)) if mape_meaningful else None
        smape = self._smape(y[backtest_idx], y[backtest_idx] - bt_arr)
        mase_denom = self._mase_denominator(y, period_season, backtest_idx)
        mase = (mae / mase_denom) if (mase_denom is not None and mase_denom > 0) else None

        # Ajuste final com toda a série observada.
        beta_full, residuals = self._fit_trend_seasonal_ols(y, period_season=period_season, work=work)
        point_preds = self._predict_steps(beta_full, n, horizon_steps, period_season=period_season, work=work)

        # Moving-block bootstrap correto (sem inflação ad-hoc de variância).
        rng = np.random.default_rng(self.seed)
        res_pool = residuals if len(residuals) >= 4 else bt_arr
        block_length = max(2, int(round(np.sqrt(len(res_pool)))))
        sim_paths = self._moving_block_bootstrap(
            res_pool, block_length, n_bootstrap, horizon_steps, point_preds, rng
        )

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

        limitations = (
            "Projeção estatística extrapolativa (não causal): não identifica efeitos de escala 5x2 vs 6x1. "
            "Modelo de tendência linear + sazonalidade fixa por OLS; moving-block bootstrap aproxima "
            "a autocorrelação dos resíduos, mas pressupõe resíduos estacionários e não captura mudanças de "
            "regime nem choques externos. Intervalos de incerteza são aproximados (moving-block bootstrap). "
            "MAPE é reportado apenas quando significativo (média dos observados distante de zero). "
            f"{frequency_note}"
        )

        return HistoricalSeriesForecastResult(
            dataset_id=dataset_id,
            series_description=series_description or dataset_id,
            observations_used=int(n),
            last_observed_period=str(work["period_label_clean"].iloc[-1]),
            last_observed_value=round(float(y[-1]), 4),
            horizon_steps=int(horizon_steps),
            detected_period_season=int(period_season),
            frequency_note=frequency_note,
            backtest_mae=round(mae, 4),
            backtest_rmse=round(rmse, 4),
            backtest_mape_pct=round(mape, 4) if mape is not None else None,
            backtest_mape_meaningful=mape_meaningful,
            backtest_smape_pct=round(smape, 4),
            backtest_mase=round(mase, 4) if mase is not None else None,
            n_backtest_points=int(n_bt),
            is_observed_data=False,
            evidence_type="empirical_time_series_forecast",
            directly_identifies_5x2=False,
            forecast_table=forecast_rows,
            limitations=limitations,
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
            "pnadc_t4093_ocupados_br": "PNAD Contínua — Pessoas ocupadas (mil pessoas)",
            "pnadc_t5436_rendimento_real_br": "PNAD Contínua — Rendimento médio real (R$)",
            "pnadc_t6371_horas_habituais_br": "PNAD Contínua — Horas habitualmente trabalhadas/semana",
            "ipeadata_desocupacao": "Ipeadata — Taxa de desocupação (%)",
        }

        summaries = {}
        all_rows = []
        for ds_id, desc in series_meta.items():
            csv_path = clean_dir / f"{ds_id}.csv"
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            res = self.forecast_dataframe(
                df,
                dataset_id=ds_id,
                series_description=desc,
                horizon_steps=horizon_steps,
                # period_season=None -> detecção automática de frequência.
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
