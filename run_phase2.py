import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from observatorio_5x2.config.settings import OFFICIAL_DATA_CATALOG
from observatorio_5x2.ingestion.ibge_sidra import IBGESidraConnector
from observatorio_5x2.ingestion.ipeadata import IpeadataConnector


def show_catalog():
    print("=== FONTES OFICIAIS CADASTRADAS ===")
    for source_id, spec in OFFICIAL_DATA_CATALOG.items():
        print(
            f"- {source_id} | {spec.institution} | "
            f"Identifica escala 5x2 diretamente: {spec.has_direct_shift_schedule}"
        )


def run_tests():
    print("\n=== EXECUTANDO TESTES UNITÁRIOS ===")
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(ROOT / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


def run_live_apis():
    print("\n=== COLETANDO AMOSTRAS DAS APIS PÚBLICAS ===")
    try:
        sidra = IBGESidraConnector()
        df_s, aud_s = sidra.run_pipeline(
            dataset_id="pnadc_ocupados_brasil",
            table="4093",
            territorial_level="1",
            territories="all",
            variable="4090",
            periods="last%204",
        )
        print(f"IBGE SIDRA: {len(df_s)} registros | Auditoria OK: {aud_s['passed']}")
    except Exception as exc:
        print(f"IBGE SIDRA indisponível/erro na conexão: {exc}")

    try:
        ipea = IpeadataConnector()
        df_i, aud_i = ipea.run_pipeline(
            series_code="PNADC12_TDESOC12",
            dataset_id="ipeadata_desocupacao",
        )
        print(f"Ipeadata: {len(df_i)} registros | Auditoria OK: {aud_i['passed']}")
    except Exception as exc:
        print(f"Ipeadata indisponível/erro na conexão: {exc}")


if __name__ == "__main__":
    show_catalog()
    run_tests()
    if "--live" in sys.argv:
        run_live_apis()
