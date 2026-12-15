import unittest
import numpy as np
import pandas as pd

from observatorio_5x2.models.predictive_engine import (
    compute_time_budget,
    compare_6x1_to_5x2_time_impact,
    WorkerScheduleDistribution,
    fmt_hours_minutes,
)
from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, WorkScheduleScenarioSimulator
from observatorio_5x2.processing.local_data_pipeline import classify_schedule_regime
from observatorio_5x2.models.causal_and_stats import CausalAndStatisticalEngine


class TestIntegration5x2vs6x1(unittest.TestCase):
    def test_end_to_end_keeps_epistemic_separation(self):
        # 1. Orçamento de tempo para dois regimes com carga semanal equivalente (44h)
        reg_6x1 = WorkerScheduleDistribution(
            regime_id="r6", regime_name="6x1 44h", regime_classification="6x1",
            workdays_per_week=6, rest_days_per_week=1,
            daily_work_hours=44.0 / 6.0, weekly_work_hours=44.0,
            daily_commute_minutes=90,
        )
        reg_5x2 = WorkerScheduleDistribution(
            regime_id="r5", regime_name="5x2 44h", regime_classification="5x2",
            workdays_per_week=5, rest_days_per_week=2,
            daily_work_hours=8.8, weekly_work_hours=44.0,
            daily_commute_minutes=60,
        )

        comp = compare_6x1_to_5x2_time_impact(
            reg_6x1, reg_5x2, sleep_hours_workday=6.5, sleep_hours_rest_day=8.0,
        )
        self.assertFalse(comp["is_observed_data"])
        self.assertTrue(comp["same_weekly_hours"])
        self.assertIn("epistemic_note", comp)

        # 2. Simulação de cenários (Monte Carlo) — nunca observada
        sim = WorkScheduleScenarioSimulator(seed=42)
        cfg_6x1 = ScenarioConfig(
            scenario_name="6x1 ref", schedule_regime="6x1", weekly_contracted_hours=44.0,
            consecutive_days_off=False, worker_choice_autonomy=False,
            daily_commute_hours=1.5, sector="Comércio varejista", firm_size="Média",
        )
        cfg_5x2 = ScenarioConfig(
            scenario_name="5x2 alt", schedule_regime="5x2", weekly_contracted_hours=40.0,
            consecutive_days_off=True, worker_choice_autonomy=True,
            daily_commute_hours=1.0, sector="Comércio varejista", firm_size="Média",
        )
        df_comp = sim.compare_scenarios([cfg_6x1, cfg_5x2], baseline_weekly_hours=44.0, n_simulations=300)
        self.assertTrue((df_comp["is_observed_data"] == False).all())
        self.assertEqual(len(df_comp), 2)

        # 3. Classificação de regime nunca infere 5x2 por eliminação de 6x1
        undeclared = classify_schedule_regime(workdays_per_week=5, rest_days_per_week=2)
        self.assertEqual(undeclared["regime_classification"], "unknown")
        declared = classify_schedule_regime(
            workdays_per_week=5, rest_days_per_week=2, declared_regime="5x2",
        )
        self.assertEqual(declared["regime_classification"], "5x2")

        # 4. Teste descritivo não é tratado como causal
        a = pd.Series([7.0, 7.2, 6.9])
        b = pd.Series([5.0, 5.2, 4.9])
        mw = CausalAndStatisticalEngine.mann_whitney_u(a, b)
        self.assertEqual(mw["evidence_status"], "descriptive_comparison")

        # 5. Formatação de horas sem decimais ambíguos
        self.assertEqual(fmt_hours_minutes(8.5), "08h30min")


if __name__ == "__main__":
    unittest.main()
