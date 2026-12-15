import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.config.settings import OFFICIAL_DATA_CATALOG
from observatorio_5x2.survey.instrument import get_questionnaire_by_wave
from observatorio_5x2.survey.sampling import StratifiedSurveySampler
from observatorio_5x2.models.predictive_engine import FutureImpactEngine
from observatorio_5x2.simulation.scenario_simulator import ScenarioConfig, WorkScheduleScenarioSimulator
from observatorio_5x2.api.service import ObservatoryService


def main():
    print("=== PIPELINE COMPLETO — OBSERVATÓRIO 5x2 (FASES 2 A 6) ===")

    # 1. Catálogo oficial
    print(f"[1/5] Catálogo oficial: {len(OFFICIAL_DATA_CATALOG)} fontes | Identificação direta de 5x2: {any(s.has_direct_shift_schedule for s in OFFICIAL_DATA_CATALOG.values())}")

    # 2. Pesquisa longitudinal
    waves_summary = {w: len(get_questionnaire_by_wave(w)) for w in ("T0", "T3", "T6", "T12")}
    sample_plan = StratifiedSurveySampler.compute_sample_size()
    print(f"[2/5] Pesquisa longitudinal: questões por onda={waves_summary} | Amostra={sample_plan}")

    # 3. Motor preditivo
    engine = FutureImpactEngine(seed=42)
    proj = engine.project_worker_outcomes(
        baseline_free_time_hours=2.5,
        baseline_sleep_hours=6.2,
        baseline_wellbeing_0_10=5.2,
        weekly_hours_delta=-4.0,
        daily_commute_hours=1.5,
        consecutive_days_off=True,
        worker_choice_autonomy=True,
        horizon="medium_3_12m",
        n_simulations=1000,
    )
    print(f"[3/5] Projeção Monte Carlo (5x2 -4h, folgas seguidas, escolha): bem-estar={proj['wellbeing_0_10']['mean']:.2f} | Observado={proj['is_observed_data']}")

    # 4. Simulador de cenários
    sim = WorkScheduleScenarioSimulator(seed=42)
    df_comp = sim.compare_scenarios(
        [
            ScenarioConfig("Base 6x1 (44h)", "6x1", 44.0, False, False),
            ScenarioConfig("5x2 (40h)", "5x2", 40.0, True, True),
        ],
        baseline_weekly_hours=44.0,
        n_simulations=1000,
    )
    print(f"[4/5] Simulador de cenários: {len(df_comp)} cenários comparados | Todos simulados={(df_comp['is_observed_data'] == False).all()}")

    # 5. Artefatos executivos
    svc = ObservatoryService(seed=42)
    report = svc.run_executive_report()
    print(f"[5/5] Resumo executivo gerado: {list(report['artifacts'].keys())}")

    print("\n=== EXECUTANDO TODA A SUÍTE DE TESTES UNITÁRIOS ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
