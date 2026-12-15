import sys
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.ingestion.historical_pipeline import (
    HistoricalIngestionOrchestrator,
    RECOMMENDED_WINDOW,
    DEFAULT_SERIES_SPECS,
)


def main():
    print("=== INGESTÃO HISTÓRICA REPRODUTÍVEL — OBSERVATÓRIO 5x2 ===")
    print(f"Janela recomendada: {RECOMMENDED_WINDOW.label}")
    print(f"Justificativa: {RECOMMENDED_WINDOW.rationale}")
    print(f"Papel epistêmico: {RECOMMENDED_WINDOW.epistemic_role}\n")

    if "--skip-live" not in sys.argv:
        orch = HistoricalIngestionOrchestrator()
        manifest = orch.ingest_series_list(DEFAULT_SERIES_SPECS, RECOMMENDED_WINDOW)
        for item in manifest["series_results"]:
            if item["status"] == "ingested":
                print(
                    f"[OK] {item['dataset_id']} | linhas={item['rows']} | "
                    f"auditoria={item['audit_passed']} | observado={item['is_observed_data']} | "
                    f"sha256={item['sha256'][:12]}..."
                )
            else:
                print(f"[AVISO] {item['dataset_id']} | status={item['status']} | detalhe={item.get('error')}")
        print(f"\nManifesto salvo em: {manifest['manifest_path']}")

    print("\n=== EXECUTANDO TESTES UNITÁRIOS ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
