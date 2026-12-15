import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.survey.instrument import get_questionnaire_by_wave
from observatorio_5x2.survey.sampling import StratifiedSurveySampler


def main():
    print("=== FASE 3: PESQUISA ORIGINAL LONGITUDINAL COM TRABALHADORES ===")
    for wave in ("T0", "T3", "T6", "T12"):
        qs = get_questionnaire_by_wave(wave)
        print(f"- Onda {wave}: {len(qs)} questões estruturadas.")

    sample_plan = StratifiedSurveySampler.compute_sample_size()
    print(f"- Plano Amostral Nacional (95% IC, +-1.5pp, DEFF=1.5): {sample_plan}")

    print("\n=== EXECUTANDO TODOS OS TESTES UNITÁRIOS (FASES 2 E 3) ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
