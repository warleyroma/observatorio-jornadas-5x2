import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, WorkScheduleScenarioSimulator


def main():
    print("=== FASE 5: SIMULADOR INTERATIVO DE CENÁRIOS E ESCALAS ===")
    sim = WorkScheduleScenarioSimulator(seed=42)
    scenarios = [
        ScenarioConfig("Base 6x1 (44h)", "6x1", 44.0, False, False, 1.5, "Supermercados e atacado", "Média", True, "medium_3_12m"),
        ScenarioConfig("5x2 44h folgas seguidas", "5x2", 44.0, True, False, 1.5, "Supermercados e atacado", "Média", True, "medium_3_12m"),
        ScenarioConfig("5x2 36h folgas seguidas + escolha", "5x2", 36.0, True, True, 1.5, "Supermercados e atacado", "Média", True, "medium_3_12m"),
    ]
    df_res = sim.compare_scenarios(scenarios, baseline_weekly_hours=44.0, n_simulations=1200)
    print(df_res[["cenario", "horas_dia_media", "bem_estar_medio", "sono_medio_h", "contratacao_est_pct", "is_observed_data"]].to_string(index=False))

    print("\n=== EXECUTANDO TODOS OS TESTES UNITÁRIOS (FASES 2, 3, 4 E 5) ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
