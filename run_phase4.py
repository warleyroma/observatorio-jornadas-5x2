import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.models.predictive_engine import FutureImpactEngine


def main():
    print("=== FASE 4: MOTOR ESTATÍSTICO, INFERÊNCIA CAUSAL E MOTOR PREDITIVO ===")
    engine = FutureImpactEngine(seed=42)
    sample_proj = engine.project_worker_outcomes(
        baseline_free_time_hours=3.0,
        baseline_sleep_hours=6.5,
        baseline_wellbeing_0_10=5.5,
        weekly_hours_delta=0.0,
        daily_commute_hours=1.5,
        consecutive_days_off=True,
        worker_choice_autonomy=False,
        horizon="medium_3_12m",
        n_simulations=1500,
    )
    print(
        f"- Projeção Trabalhador (Médio Prazo, 5x2 sem redução de horas, folgas seguidas, sem escolha): "
        f"Bem-estar médio={sample_proj['wellbeing_0_10']['mean']:.2f} "
        f"[IC90: {sample_proj['wellbeing_0_10']['p05']:.2f} a {sample_proj['wellbeing_0_10']['p95']:.2f}] | "
        f"Observado={sample_proj['is_observed_data']}"
    )

    print("\n=== EXECUTANDO TODOS OS TESTES UNITÁRIOS (FASES 2, 3 E 4) ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
