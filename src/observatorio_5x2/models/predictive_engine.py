from dataclasses import dataclass
from typing import Literal
import numpy as np
import pandas as pd


@dataclass
class FutureImpactEngine:
    """
    5x2 Future Impact Engine: motor de projeção probabilística (Monte Carlo)
    para horizontes de curto (<=3m), médio (3-12m) e longo prazo (>12m).
    Separa explicitamente projeções hipotéticas de dados observados.
    """

    seed: int = 42

    @staticmethod
    def _horizon_factor(horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"]) -> float:
        factors = {
            "short_0_3m": 0.65,   # Adaptação inicial e choque de rotina
            "medium_3_12m": 1.00, # Estabilização operacional e de sono/família
            "long_gt_12m": 1.20,  # Efeito acumulado em rotatividade/bem-estar
        }
        if horizon not in factors:
            raise ValueError(f"Horizonte inválido: {horizon}")
        return factors[horizon]

    def project_worker_outcomes(
        self,
        baseline_free_time_hours: float,
        baseline_sleep_hours: float,
        baseline_wellbeing_0_10: float,
        weekly_hours_delta: float,
        daily_commute_hours: float,
        consecutive_days_off: bool,
        worker_choice_autonomy: bool,
        horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"] = "medium_3_12m",
        n_simulations: int = 2000,
    ) -> dict:
        rng = np.random.default_rng(self.seed)
        h_mult = self._horizon_factor(horizon)

        # Efeito determinístico base (parametrização explícita de cenário)
        # Redução de carga semanal libera tempo; aumento de carga diária concentra fadiga
        hours_effect = -0.18 * (weekly_hours_delta / 5.0) * h_mult
        commute_penalty = -0.25 * max(daily_commute_hours - 1.5, 0.0) * h_mult
        consecutive_bonus = 0.45 * h_mult if consecutive_days_off else -0.35 * h_mult
        autonomy_bonus = 0.40 * h_mult if worker_choice_autonomy else -0.30 * h_mult

        delta_wellbeing_mean = hours_effect + commute_penalty + consecutive_bonus + autonomy_bonus
        delta_sleep_mean = (0.12 if consecutive_days_off else -0.10) - 0.05 * max(weekly_hours_delta, 0.0)
        delta_sleep_mean *= h_mult

        noise_wb = rng.normal(loc=0.0, scale=0.65, size=n_simulations)
        noise_sl = rng.normal(loc=0.0, scale=0.35, size=n_simulations)

        proj_wellbeing = np.clip(baseline_wellbeing_0_10 + delta_wellbeing_mean + noise_wb, 0.0, 10.0)
        proj_sleep = np.clip(baseline_sleep_hours + delta_sleep_mean + noise_sl, 3.0, 12.0)
        proj_free_time = np.maximum(
            baseline_free_time_hours - (weekly_hours_delta / 5.0) * 0.5 + rng.normal(0, 0.25, n_simulations),
            0.0,
        )

        return {
            "evidence_type": "predictive_simulation_monte_carlo",
            "is_observed_data": False,
            "horizon": horizon,
            "n_simulations": int(n_simulations),
            "wellbeing_0_10": {
                "mean": float(np.mean(proj_wellbeing)),
                "p05": float(np.percentile(proj_wellbeing, 5)),
                "p50": float(np.percentile(proj_wellbeing, 50)),
                "p95": float(np.percentile(proj_wellbeing, 95)),
                "prob_improvement_vs_baseline": float(np.mean(proj_wellbeing > baseline_wellbeing_0_10)),
            },
            "sleep_hours_workday": {
                "mean": float(np.mean(proj_sleep)),
                "p05": float(np.percentile(proj_sleep, 5)),
                "p95": float(np.percentile(proj_sleep, 95)),
            },
            "weekday_free_time_hours": {
                "mean": float(np.mean(proj_free_time)),
                "p05": float(np.percentile(proj_free_time, 5)),
                "p95": float(np.percentile(proj_free_time, 95)),
            },
        }

    def project_firm_outcomes(
        self,
        headcount: int,
        weekly_hours_delta: float,
        continuous_operation: bool,
        baseline_turnover_rate: float,
        baseline_absenteeism_rate: float,
        horizon: Literal["short_0_3m", "medium_3_12m", "long_gt_12m"] = "medium_3_12m",
        n_simulations: int = 2000,
    ) -> dict:
        rng = np.random.default_rng(self.seed + 101)
        h_mult = self._horizon_factor(horizon)

        # Se a carga semanal é reduzida (ex.: -4h), pode haver necessidade de cobertura/contratação
        # Se a carga semanal é mantida (delta = 0) em 5x2, o impacto de contratação é menor, mas há ajuste de turnos
        coverage_pressure = max(-weekly_hours_delta / 44.0, 0.0) * (1.35 if continuous_operation else 0.85)
        hiring_need_pct_mean = coverage_pressure * 12.0 * h_mult

        turnover_delta_mean = (-0.04 * h_mult) + (0.015 if continuous_operation and weekly_hours_delta < 0 else 0.0)
        absenteeism_delta_mean = (-0.012 * h_mult) + (0.008 * max(weekly_hours_delta / 5.0, 0.0))

        hiring_sim = np.clip(hiring_need_pct_mean + rng.normal(0, 2.5, n_simulations), 0.0, 60.0)
        turnover_sim = np.clip(baseline_turnover_rate + turnover_delta_mean + rng.normal(0, 0.03, n_simulations), 0.0, 1.5)
        absenteeism_sim = np.clip(
            baseline_absenteeism_rate + absenteeism_delta_mean + rng.normal(0, 0.01, n_simulations), 0.0, 0.5
        )

        return {
            "evidence_type": "predictive_simulation_monte_carlo",
            "is_observed_data": False,
            "horizon": horizon,
            "headcount": int(headcount),
            "hiring_need_pct": {
                "mean": float(np.mean(hiring_sim)),
                "p05": float(np.percentile(hiring_sim, 5)),
                "p95": float(np.percentile(hiring_sim, 95)),
            },
            "projected_annual_turnover": {
                "mean": float(np.mean(turnover_sim)),
                "p05": float(np.percentile(turnover_sim, 5)),
                "p95": float(np.percentile(turnover_sim, 95)),
            },
            "projected_absenteeism_rate": {
                "mean": float(np.mean(absenteeism_sim)),
                "p05": float(np.percentile(absenteeism_sim, 5)),
                "p95": float(np.percentile(absenteeism_sim, 95)),
            },
        }
