import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.api.service import ObservatoryService


def main():
    print("=== FASE 6: INDICADORES, SERVIÇO E SUMÁRIO EXECUTIVO ===")
    svc = ObservatoryService(seed=42)
    report = svc.run_executive_report()
    print(f"- Fontes oficiais catalogadas: {report['official_sources_count']}")
    print(f"- Alguma fonte oficial identifica 5x2 diretamente: {report['any_official_source_identifies_5x2_directly']}")
    print(f"- Cenários comparados: {report['scenarios_compared']} | Observado={report['is_observed_data']}")
    print(f"- Artefatos gerados em data/analytical/: {list(report['artifacts'].values())}")

    print("\n=== EXECUTANDO TODOS OS TESTES UNITÁRIOS (FASES 2 A 6) ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
