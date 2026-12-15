import unittest
from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, WorkScheduleScenarioSimulator


class TestPhase5ScenarioSimulator(unittest.TestCase):
    def test_compare_6x1_vs_5x2_scenarios_and_explicit_simulation_flag(self):
        sim = WorkScheduleScenarioSimulator(seed=42)
        c1 = ScenarioConfig(
            scenario_name="Base 6x1 (44h)",
            schedule_regime="6x1",
            weekly_contracted_hours=44.0,
            consecutive_days_off=False,
            worker_choice_autonomy=False,
            daily_commute_hours=1.5,
            sector="Supermercados e atacado",
            firm_size="Média",
            continuous_operation=True,
            horizon="medium_3_12m",
        )
        c2 = ScenarioConfig(
            scenario_name="5x2 sem redução de horas (44h)",
            schedule_regime="5x2",
            weekly_contracted_hours=44.0,
            consecutive_days_off=True,
            worker_choice_autonomy=True,
            daily_commute_hours=1.5,
            sector="Supermercados e atacado",
            firm_size="Média",
            continuous_operation=True,
            horizon="medium_3_12m",
        )
        c3 = ScenarioConfig(
            scenario_name="5x2 com redução de horas (36h)",
            schedule_regime="5x2",
            weekly_contracted_hours=36.0,
            consecutive_days_off=True,
            worker_choice_autonomy=True,
            daily_commute_hours=1.5,
            sector="Supermercados e atacado",
            firm_size="Média",
            continuous_operation=True,
            horizon="medium_3_12m",
        )

        df_comp = sim.compare_scenarios([c1, c2, c3], baseline_weekly_hours=44.0, n_simulations=800)
        self.assertEqual(len(df_comp), 3)
        self.assertTrue((df_comp["is_observed_data"] == False).all())
        self.assertGreater(
            df_comp.loc[df_comp["cenario"] == "5x2 com redução de horas (36h)", "bem_estar_medio"].iloc[0],
            df_comp.loc[df_comp["cenario"] == "Base 6x1 (44h)", "bem_estar_medio"].iloc[0],
        )


if __name__ == "__main__":
    unittest.main()
