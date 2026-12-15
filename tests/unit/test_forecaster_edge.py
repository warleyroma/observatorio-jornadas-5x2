import unittest
import numpy as np
import pandas as pd
from observatorio_5x2.models.historical_forecaster import HistoricalTimeSeriesForecaster


def _quarterly_df(n=16, start_year=2020):
    periods = [f"{y}0{q}" for y in range(start_year, start_year + n // 4) for q in range(1, 5)]
    periods = periods[:n]
    rng = np.random.default_rng(7)
    values = 40.0 + 0.05 * np.arange(n) + rng.normal(0, 0.1, n)
    return pd.DataFrame({"period_code": periods, "period_label": periods, "value": values})


class TestForecasterEdgeCases(unittest.TestCase):
    def test_annual_frequency_period_season_1(self):
        periods = [str(y) for y in range(2010, 2025)]
        rng = np.random.default_rng(3)
        values = 100.0 + 2.0 * np.arange(len(periods)) + rng.normal(0, 0.5, len(periods))
        df = pd.DataFrame({"period_code": periods, "period_label": periods, "value": values})
        fc = HistoricalTimeSeriesForecaster(seed=42)
        res = fc.forecast_dataframe(df, dataset_id="annual", horizon_steps=3, period_season=1)
        self.assertEqual(len(res.forecast_table), 3)
        self.assertEqual(res.detected_period_season, 1)
        self.assertFalse(res.is_observed_data)
        for row in res.forecast_table:
            self.assertLessEqual(row["p05"], row["p95"])

    def test_mape_none_when_actuals_near_zero(self):
        # Valores próximos de zero tornam MAPE não significativo
        periods = [f"20200{q}" for q in range(1, 5)] + [f"20210{q}" for q in range(1, 5)]
        values = np.full(len(periods), 1e-8)  # média |actual| << 1e-6 -> MAPE não significativo
        df = pd.DataFrame({"period_code": periods, "period_label": periods, "value": values})
        fc = HistoricalTimeSeriesForecaster(seed=42)
        res = fc.forecast_dataframe(df, dataset_id="near_zero", horizon_steps=2, period_season=4)
        self.assertFalse(res.backtest_mape_meaningful)
        self.assertIsNone(res.backtest_mape_pct)

    def test_forecast_table_p05_le_p95(self):
        df = _quarterly_df()
        fc = HistoricalTimeSeriesForecaster(seed=42)
        res = fc.forecast_dataframe(df, dataset_id="trimestral", horizon_steps=6, period_season=4)
        self.assertEqual(len(res.forecast_table), 6)
        for row in res.forecast_table:
            self.assertLessEqual(row["p05"], row["p95"])
            self.assertFalse(row["is_observed_data"])
            self.assertEqual(row["evidence_type"], "empirical_time_series_forecast")

    def test_smape_and_mase_computed(self):
        df = _quarterly_df()
        fc = HistoricalTimeSeriesForecaster(seed=42)
        res = fc.forecast_dataframe(df, dataset_id="m", horizon_steps=4, period_season=4)
        self.assertIsInstance(res.backtest_smape_pct, float)
        self.assertGreaterEqual(res.backtest_smape_pct, 0.0)
        self.assertGreaterEqual(res.backtest_mae, 0.0)
        self.assertGreaterEqual(res.backtest_rmse, 0.0)

    def test_limitations_documented_and_not_causal(self):
        df = _quarterly_df()
        fc = HistoricalTimeSeriesForecaster(seed=42)
        res = fc.forecast_dataframe(df, dataset_id="x", horizon_steps=4, period_season=4)
        self.assertFalse(res.directly_identifies_5x2)
        self.assertIsInstance(res.limitations, str)
        self.assertIn("não causal", res.limitations.lower())
        self.assertIn("não identifica", res.limitations.lower())

    def test_backtest_mase_when_seasonal_naive_available(self):
        df = _quarterly_df(n=20)
        fc = HistoricalTimeSeriesForecaster(seed=42)
        res = fc.forecast_dataframe(df, dataset_id="m2", horizon_steps=4, period_season=4)
        # Com n>=2*period_season existe naive sazonal nos pontos de backtest
        self.assertIsNotNone(res.backtest_mase)
        self.assertGreaterEqual(res.backtest_mase, 0.0)


if __name__ == "__main__":
    unittest.main()
